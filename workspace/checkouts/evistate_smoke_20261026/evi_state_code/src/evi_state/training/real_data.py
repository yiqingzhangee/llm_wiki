"""Load explicit point-in-time evidence exports into the existing batch contract."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import Counter
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import torch

from .batching import SequenceBatch, collate_samples
from .contracts import MODALITIES, DailyLabel, EvidenceRecord, ModalityInput, TrainingSample
from .dataset import build_sequence_bundles

DATA_VERSION = "evistate_timefix_v1"
SAMPLE_VERSION = "thursday-7d-v1"


def _integer(value: object, name: str) -> int:
    if type(value) is not int:
        raise ValueError(f"{name} must be an integer, not a string or boolean")
    return value


def _day(value: object) -> datetime:
    if not isinstance(value, str):
        raise TypeError("date must be YYYYMMDD")
    parsed = datetime.strptime(value, "%Y%m%d").replace(tzinfo=UTC)
    if parsed.strftime("%Y%m%d") != value:
        raise ValueError("date must be YYYYMMDD")
    return parsed


def _key(row: dict[str, Any]) -> tuple[str, str, str]:
    user_id, business_type, date = (
        row.get("user_id"), row.get("business_type"), row.get("date")
    )
    if not isinstance(user_id, str) or not user_id.strip():
        raise ValueError("user_id must be a nonempty string")
    if business_type not in {"COMMENT", "FEED"}:
        raise ValueError("business_type must be COMMENT or FEED")
    _day(date)
    return user_id, business_type, date


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open(encoding="utf-8") as source:
        for line_number, line in enumerate(source, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"invalid JSON at line {line_number}") from error
            if not isinstance(row, dict):
                raise TypeError(f"line {line_number} must contain an object")
            rows.append(row)
    if not rows:
        raise ValueError("input contains no rows")
    return rows


def _evidence(row: dict[str, Any]) -> EvidenceRecord:
    values = row.get("values")
    if not isinstance(values, list) or not values:
        raise ValueError("evidence values must be a nonempty numeric array")
    if any(type(value) not in (int, float) or not math.isfinite(value) for value in values):
        raise ValueError("evidence values must be finite numbers")
    for field in ("evidence_id", "locator", "source_version"):
        if not isinstance(row.get(field), str) or not row[field].strip():
            raise ValueError(f"{field} must be an explicit nonempty string")
    if row["source_version"] != DATA_VERSION:
        raise ValueError("evidence source_version differs from coordinated data version")
    if row.get("modality") in {"content_text", "content_image"} and (
        not row.get("encoder_version") or not row.get("input_digest")
    ):
        raise ValueError("media evidence requires encoder_version and input_digest")
    return EvidenceRecord(
        evidence_id=row["evidence_id"],
        locator=row["locator"],
        values=tuple(float(value) for value in values),
        available_time=_integer(row.get("available_time"), "available_time"),
        source_version=row["source_version"],
        record_version=_integer(row.get("record_version", 1), "record_version"),
        record_status=row.get("record_status", "active"),
        origin=row.get("origin", ""),
    )


def prepare_batch(
    input_path: str | Path,
    supervision: Any = None,
) -> tuple[SequenceBatch, dict[str, Any]]:
    """Require seven explicit anchor days and evidence or missing state per modality.

    Input is normalized JSONL, not a blind zip of independently aggregated arrays.
    Media features must already have been produced by a pinned actual encoder.
    Statistics observation availability must be supplied by the source owner.
    """
    path = Path(input_path)
    rows = read_jsonl(path)
    anchors: dict[tuple[str, str, str], dict[str, Any]] = {}
    inputs: dict[tuple[str, str, str], dict[str, list[EvidenceRecord]]] = {}
    missing: dict[tuple[tuple[str, str, str], str], str] = {}
    media_versions: dict[str, set[str]] = {name: set() for name in MODALITIES}
    evidence_keys: set[tuple[Any, ...]] = set()
    payload_versions: dict[tuple[Any, ...], tuple[Any, ...]] = {}
    for row in rows:
        key = _key(row)
        kind = row.get("kind", "evidence")
        if kind == "anchor":
            if key in anchors:
                raise ValueError("duplicate user/domain/date anchor")
            cutoff = _integer(row.get("as_of_time"), "as_of_time")
            start = int(_day(key[2]).timestamp())
            if not start <= cutoff < start + 86400:
                raise ValueError("anchor cutoff is outside its UTC business day")
            if row.get("data_version") != DATA_VERSION:
                raise ValueError("anchor data_version mismatch")
            anchors[key] = row
            continue
        modality = row.get("modality")
        if modality not in MODALITIES:
            raise ValueError("unsupported modality; Profile is outside this run")
        if kind == "missing":
            reason = row.get("missing_reason")
            if not isinstance(reason, str) or not reason.strip():
                raise ValueError("explicit missing input requires missing_reason")
            if (key, modality) in missing:
                raise ValueError("duplicate missing modality row")
            missing[key, modality] = reason
            continue
        if kind != "evidence":
            raise ValueError(f"unsupported row kind: {kind}")
        record = _evidence(row)
        identity = (key, modality, record.evidence_id, record.record_version)
        if identity in evidence_keys:
            raise ValueError("duplicate evidence version in one daily prefix")
        evidence_keys.add(identity)
        version_key = (key[:2], modality, record.evidence_id, record.record_version)
        payload = (
            record.values, record.available_time, record.record_status, record.origin,
            row.get("encoder_version"), row.get("input_digest"),
        )
        if version_key in payload_versions and payload_versions[version_key] != payload:
            raise ValueError("same evidence version changes payload across daily prefixes")
        payload_versions[version_key] = payload
        inputs.setdefault(key, {}).setdefault(modality, []).append(record)
        if modality in {"content_text", "content_image"}:
            media_versions[modality].add(str(row["encoder_version"]))
    if not anchors:
        raise ValueError("input has no anchors")
    if set(inputs) - set(anchors) or {key for key, _ in missing} - set(anchors):
        raise ValueError("evidence or missing row has no corresponding anchor")
    if any(len(versions) > 1 for versions in media_versions.values()):
        raise ValueError("mixed encoder versions within one modality")

    users: dict[tuple[str, str], list[tuple[str, str, str]]] = {}
    dimensions: dict[str, set[int]] = {name: set() for name in MODALITIES}
    for key, anchor in anchors.items():
        users.setdefault(key[:2], []).append(key)
        for name in MODALITIES:
            records = inputs.get(key, {}).get(name, [])
            if records and (key, name) in missing:
                raise ValueError("modality is both present and missing")
            if not records and (key, name) not in missing:
                raise ValueError(f"{name} needs evidence or an explicit missing reason")
            if any(record.available_time > anchor["as_of_time"] for record in records):
                raise ValueError("evidence is available after the anchor cutoff")
            dimensions[name].update(len(record.values) for record in records)
    if any(len(dims) > 1 for dims in dimensions.values()):
        raise ValueError("feature dimensions differ within a modality")
    if any(not dims for dims in dimensions.values()):
        raise ValueError("each of the four modalities needs at least one real encoded record")

    samples = []
    policy_rows = []
    policy_dim = max(1, supervision.policy_dim) if supervision is not None else 1
    policy_masks = []
    prefix_counts = Counter()
    delta_counts = Counter()
    reasons = Counter()
    windows = set()
    for (user_id, business_type), keys in sorted(users.items()):
        keys.sort(key=lambda key: key[2])
        dates = tuple(key[2] for key in keys)
        if len(keys) != 7 or any(
            _day(dates[index]) != _day(dates[0]) + timedelta(days=index)
            for index in range(7)
        ):
            raise ValueError("each user/domain sample requires seven consecutive days")
        windows.add(dates)
        daily_rows = []
        prior = {name: () for name in MODALITIES}
        for key in keys:
            current = {}
            for name in MODALITIES:
                records = tuple(inputs.get(key, {}).get(name, []))
                # A source outage must not turn old evidence into a new memory update.
                current[name] = (
                    prior[name] if name != "statistics" and (key, name) in missing
                    else records
                )
                prior[name] = current[name]
            daily_rows.append(current)
        daily = tuple(daily_rows)
        bundles = build_sequence_bundles(
            dates=dates,
            cutoff_times=tuple(anchors[key]["as_of_time"] for key in keys),
            daily_modality_records=daily,
        )
        bundles = tuple(
            replace(bundle, modalities={
                name: ModalityInput(records=(), missing_reason=missing[key, name])
                if (key, name) in missing else bundle.modalities[name]
                for name in MODALITIES
            })
            for key, bundle in zip(keys, bundles, strict=True)
        )
        for key, bundle in zip(keys, bundles, strict=True):
            for name in MODALITIES:
                prefix_counts[name] += len(inputs.get(key, {}).get(name, []))
                delta_counts[name] += len(bundle.modalities[name].records)
                if (key, name) in missing:
                    reasons[missing[key, name]] += 1
        labels, vectors, masks = [], [], []
        for key in keys:
            label, vector = (
                supervision.resolve(*key, anchors[key]["as_of_time"])
                if supervision is not None
                else (DailyLabel(0.0, False, missing_reason="no_supervision_supplied"), None)
            )
            labels.append(label)
            vectors.append([list(vector) if vector is not None else [0.0] * policy_dim])
            masks.append([vector is not None])
        samples.append(TrainingSample(
            user_id=user_id,
            business_type=business_type,
            days=bundles,
            labels=tuple(labels),
            burn_in_days=6,
            data_version=DATA_VERSION,
            label_version=supervision.label_version if supervision else "unsupervised-v1",
            sample_version=SAMPLE_VERSION,
        ))
        policy_rows.append(vectors)
        policy_masks.append(masks)
    if len(windows) != 1:
        raise ValueError("all samples must use the same seven-day window")
    batch = collate_samples(
        samples,
        policy_tokens=torch.tensor(policy_rows, dtype=torch.float32),
        policy_mask=torch.tensor(policy_masks, dtype=torch.bool),
    )
    summary = {
        "input_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "sample_count": len(samples),
        "distinct_user_count": len({sample.user_id for sample in samples}),
        "dates": list(next(iter(windows))),
        "business_counts": dict(Counter(sample.business_type for sample in samples)),
        "prefix_record_counts": dict(prefix_counts),
        "model_input_record_counts": dict(delta_counts),
        "source_missing_reasons": dict(reasons),
        "dimensions": {name: next(iter(dims)) for name, dims in dimensions.items()},
        "encoder_versions": {
            name: sorted(versions) for name, versions in media_versions.items() if versions
        },
        "supervised_post_burn_in_count": int((batch.label_mask & ~batch.burn_in_mask).sum()),
        "time_gate": "PASS",
        "data_version": DATA_VERSION,
        "sample_version": SAMPLE_VERSION,
        "known_limitations": ["COMMENT Pic count discrepancy accepted for this engineering run"],
    }
    return batch, summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    arguments = parser.parse_args()
    _, summary = prepare_batch(arguments.input)
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    with arguments.output.open("x", encoding="utf-8") as output:
        json.dump(summary, output, ensure_ascii=False, indent=2)
        output.write("\n")


if __name__ == "__main__":
    main()
