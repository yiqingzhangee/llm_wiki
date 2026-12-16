"""Strict local JSON supervision loading, with no label or vector synthesis."""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, fields
from datetime import date as calendar_date
from pathlib import Path
from types import MappingProxyType
from typing import TypeVar

from .contracts import DailyLabel
from .labels import LabelMapping, LabelRecord, PolicyRecord, build_daily_label

_MAX_UNIX_SECONDS = 4_102_444_800
_KEY_FIELDS = {"user_id", "business_type", "date"}
_CONFIG_FIELDS = {
    "label_version", "policy_encoder_version", "policies", "mappings", "policy_vectors",
}
_TIME_FIELDS = {
    "available_time", "effective_start", "effective_end",
    "review_available_time", "maturity_time",
}
_Record = TypeVar("_Record", LabelRecord, LabelMapping, PolicyRecord)
_Key = tuple[str, str, str]


def _object(value: object, expected: set[str] | None = None) -> dict:
    if not isinstance(value, dict):
        raise ValueError("expected a JSON object")  # noqa: TRY004 - invalid JSON value
    if expected is not None and set(value) != expected:
        raise ValueError("object has missing or unknown fields")
    return value


def _array(value: object) -> list:
    if not isinstance(value, list):
        raise ValueError("expected a JSON array")  # noqa: TRY004 - invalid JSON value
    return value


def _string(value: object, *, allow_empty: bool = False) -> str:
    if not isinstance(value, str) or (not allow_empty and not value.strip()):
        raise ValueError("expected a nonempty string")
    return value


def _time(value: object) -> int:
    if type(value) is not int or not 0 <= value <= _MAX_UNIX_SECONDS:
        raise ValueError("time must be integer UTC Unix seconds in [0, 4102444800]")
    return value


def _number(value: object) -> float:
    if type(value) not in {int, float}:
        raise ValueError("expected a finite number, not a boolean")
    try:
        result = float(value)
    except OverflowError:
        raise ValueError("expected a finite number") from None
    if not math.isfinite(result):
        raise ValueError("expected a finite number")
    return result


def _key(user_id: object, business_type: object, date: object) -> _Key:
    user_id = _string(user_id)
    business_type = _string(business_type)
    if business_type not in {"COMMENT", "FEED"}:
        raise ValueError("business_type must be COMMENT or FEED")
    date = _string(date)
    if len(date) != 8 or not date.isascii() or not date.isdigit():
        raise ValueError("date must use YYYYMMDD")
    try:
        calendar_date(int(date[:4]), int(date[4:6]), int(date[6:]))
    except ValueError:
        raise ValueError("date must be a valid calendar date") from None
    return user_id, business_type, date


def _record(value: object, cls: type[_Record]) -> _Record:
    raw = _object(value, {field.name for field in fields(cls)})
    validated = {}
    for name, item in raw.items():
        if name == "effective_end" and item is None:
            validated[name] = None
        elif name in _TIME_FIELDS:
            validated[name] = _time(item)
        elif name == "record_version":
            if type(item) is not int or item < 1:
                raise ValueError("record_version must be a positive integer")
            validated[name] = item
        elif name == "censor_flag":
            if type(item) is not bool:
                raise ValueError("censor_flag must be boolean")
            validated[name] = item
        elif name == "risk_target":
            validated[name] = _number(item)
        else:
            validated[name] = _string(item, allow_empty=name in {
                "label_l1", "label_l2", "label_l3",
            })
    return cls(**validated)


def _unique_object(pairs: list[tuple[str, object]]) -> dict:
    result = {}
    for name, value in pairs:
        if name in result:
            raise ValueError("duplicate JSON object key")
        result[name] = value
    return result


def _invalid_constant(_: str) -> None:
    raise ValueError("nonfinite JSON constant")


def _json(text: str) -> object:
    try:
        return json.loads(
            text, object_pairs_hook=_unique_object, parse_constant=_invalid_constant,
        )
    except json.JSONDecodeError:
        raise ValueError("invalid JSON") from None


def _jsonl(path: str | Path | None) -> Iterator[dict]:
    if path is None:
        return
    with Path(path).open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield _object(_json(line))


@dataclass(frozen=True)
class Supervision:
    """Validated immutable registry; vectors are supplied, never encoded here."""

    label_version: str
    policy_encoder_version: str | None
    policy_dim: int
    _policies: tuple[PolicyRecord, ...]
    _available_times: Mapping[str, int]
    _mappings: tuple[LabelMapping, ...]
    _vectors: Mapping[str, tuple[float, ...]]
    _labels: Mapping[_Key, tuple[LabelRecord, ...]]
    _unsupervised: bool

    def resolve(
        self, user_id: str, business_type: str, date: str, cutoff_time: int,
    ) -> tuple[DailyLabel, tuple[float, ...] | None]:
        """Resolve label and available/effective policy vector at one cutoff."""
        key = _key(user_id, business_type, date)
        cutoff_time = _time(cutoff_time)
        visible_policies = tuple(
            policy for policy in self._policies
            if self._available_times[policy.policy_version] <= cutoff_time
        )
        label = build_daily_label(
            records=self._labels.get(key, ()),
            mappings=self._mappings,
            policies=visible_policies,
            cutoff_time=cutoff_time,
        )
        vector = self._vectors.get(label.policy_version) if label.policy_version else None
        return label, vector


def load_supervision(
    config_path: str | Path | None,
    labels_path: str | Path | None,
) -> Supervision:
    """Load only explicitly provided local files; None config is unsupervised."""
    policies: list[PolicyRecord] = []
    available_times: dict[str, int] = {}
    mappings: list[LabelMapping] = []
    vectors: dict[str, tuple[float, ...]] = {}
    label_version = "unsupervised"
    encoder_version = None
    if config_path is not None:
        cfg = _object(_json(Path(config_path).read_text(encoding="utf-8")), _CONFIG_FIELDS)
        label_version = _string(cfg["label_version"])
        encoder_version = _string(cfg["policy_encoder_version"])
        for item in _array(cfg["policies"]):
            raw = _object(item, {field.name for field in fields(PolicyRecord)}
                          | {"available_time"})
            available_time = _time(raw["available_time"])
            policy = _record(
                {name: value for name, value in raw.items() if name != "available_time"},
                PolicyRecord,
            )
            if policy.policy_version in available_times:
                raise ValueError("duplicate policy_version")
            policies.append(policy)
            available_times[policy.policy_version] = available_time
        mapping_keys = set()
        for item in _array(cfg["mappings"]):
            mapping = _record(item, LabelMapping)
            if mapping.policy_version not in available_times:
                raise ValueError("mapping references an unknown policy_version")
            if mapping.key in mapping_keys:
                raise ValueError("duplicate or conflicting mapping key")
            mapping_keys.add(mapping.key)
            mappings.append(mapping)
        for version, values in _object(cfg["policy_vectors"]).items():
            if version not in available_times:
                raise ValueError("vector references an unknown policy_version")
            vector = tuple(_number(value) for value in _array(values))
            if not vector:
                raise ValueError("policy vector cannot be empty")
            vectors[version] = vector
        if len({len(vector) for vector in vectors.values()}) > 1:
            raise ValueError("policy vectors must have the same dimension")

    labels: dict[_Key, tuple[LabelRecord, ...]] = {}
    for raw in _jsonl(labels_path):
        raw = _object(raw, _KEY_FIELDS | {"records"})
        key = _key(raw["user_id"], raw["business_type"], raw["date"])
        if key in labels:
            raise ValueError("duplicate user/business/date label key")
        records = []
        identities = set()
        for item in _array(raw["records"]):
            record = _record(item, LabelRecord)
            if record.policy_version not in available_times:
                raise ValueError("label references an unknown or unconfigured policy_version")
            identity = (record.policy_version, record.label_path_id, record.record_version)
            if identity in identities:
                raise ValueError("duplicate or ambiguous same-version label payload")
            identities.add(identity)
            records.append(record)
        labels[key] = tuple(records)
    return Supervision(
        label_version=label_version,
        policy_encoder_version=encoder_version,
        policy_dim=len(next(iter(vectors.values()))) if vectors else 0,
        _policies=tuple(policies),
        _available_times=MappingProxyType(available_times),
        _mappings=tuple(mappings),
        _vectors=MappingProxyType(vectors),
        _labels=MappingProxyType(labels),
        _unsupervised=config_path is None,
    )


def main(argv: list[str] | None = None) -> int:
    """Validate local inputs and print aggregate counts, never raw payloads."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, help="explicit supervision config JSON")
    parser.add_argument("--labels", type=Path, required=True, help="labels JSONL (may be empty)")
    parser.add_argument("--anchors", type=Path, help="optional decision anchor JSONL")
    args = parser.parse_args(argv)
    try:
        supervision = load_supervision(args.config, args.labels)
        masks = {"true": 0, "false": 0}
        reasons: Counter[str] = Counter()
        anchors = set()
        vectors_present = 0
        for raw in _jsonl(args.anchors):
            raw = _object(raw, _KEY_FIELDS | {"as_of_time"})
            key = _key(raw["user_id"], raw["business_type"], raw["date"])
            cutoff = _time(raw["as_of_time"])
            anchor = (*key, cutoff)
            if anchor in anchors:
                raise ValueError("duplicate anchor")
            anchors.add(anchor)
            label, vector = supervision.resolve(*key, cutoff)
            masks["true" if label.target_mask else "false"] += 1
            if label.missing_reason:
                reasons[label.missing_reason] += 1
            vectors_present += vector is not None
        summary = {
            "unsupervised": supervision._unsupervised,
            "label_rows": len(supervision._labels),
            "label_records": sum(len(records) for records in supervision._labels.values()),
            "policies": len(supervision._policies),
            "mappings": len(supervision._mappings),
            "policy_dim": supervision.policy_dim,
            "anchors": len(anchors),
            "target_masks": masks,
            "missing_reasons": dict(sorted(reasons.items())),
            "policy_vectors_present": vectors_present,
        }
    except (OSError, ValueError):
        print(json.dumps({"error": "invalid_supervision_inputs"}))
        return 1
    print(json.dumps(summary, sort_keys=True))
    return 0


__all__ = ["Supervision", "load_supervision", "main"]


if __name__ == "__main__":
    raise SystemExit(main())
