"""Reconcile bounded raw feature exports with explicit source provenance."""

from __future__ import annotations

import argparse
import json
import math
import os
import tempfile
from datetime import timedelta
from pathlib import Path

from .real_data import DATA_VERSION, _day, _evidence, _integer, _key, prepare_batch, read_jsonl

STAT_FIELDS = (
    "vv_1d", "vv_1w", "comment_cnt_1d", "comment_cnt_1w",
    "publish_cnt_1d", "publish_cnt_1w", "like_cnt_click_1d", "like_cnt_click_1w",
)
FEATURES = {"ANCHOR", "BEHAVIOR_SEQUENCE", "STATISTICS", "CONTENT_TEXT", "CONTENT_IMAGE"}


def _payload(row: dict) -> dict:
    payload = json.loads(row["payload_json"])
    if not isinstance(payload, dict):
        raise TypeError("payload_json must encode an object")
    return payload


def convert_rows(
    raw: list[dict], provenance: list[dict], media: list[dict], vocabulary: dict,
) -> list[dict]:
    """Require all five sources and pair media by explicit evidence identity.

    Behavior is an event-name one-hot plus log1p(request_count); no hash embedding.
    Statistics is the eight named behavior counts, in STAT_FIELDS order.
    Media provenance supplies source_content_id, never inferred by array position.
    """
    if not vocabulary or any(
        not isinstance(name, str) or not name or type(index) is not int
        for name, index in vocabulary.items()
    ) or sorted(vocabulary.values()) != list(range(len(vocabulary))):
        raise ValueError("event vocabulary must map explicit names to contiguous unique indices")
    groups = {}
    for row in raw:
        key = _key(row)
        feature = row["feature"]
        if feature not in FEATURES or row["data_version"] != DATA_VERSION:
            raise ValueError("raw feature or data version mismatch")
        group = groups.setdefault(key, {})
        if feature in group:
            raise ValueError("duplicate raw source for one user/domain/day")
        group[feature] = row
    if not groups:
        raise ValueError("empty raw export")
    sidecars = {}
    for row in provenance:
        key = _key(row)
        modality = row["modality"]
        identity = (key, modality, row.get("evidence_id", ""))
        if key not in groups or identity in sidecars:
            raise ValueError("orphan or duplicate provenance")
        if modality not in {"statistics", "content_text", "content_image"}:
            raise ValueError("unsupported provenance modality")
        sidecars[identity] = row
    used = set()
    rows = []
    for key, group in sorted(groups.items()):
        if set(group) != FEATURES:
            raise ValueError("every day requires all five raw sources")
        cutoffs = {_integer(row["as_of_time"], "as_of_time") for row in group.values()}
        if len(cutoffs) != 1:
            raise ValueError("source anchor cutoffs differ")
        cutoff = cutoffs.pop()
        common = {"user_id": key[0], "business_type": key[1], "date": key[2]}
        rows.append(dict(**common, kind="anchor", as_of_time=cutoff, data_version=DATA_VERSION))
        events = _payload(group["BEHAVIOR_SEQUENCE"])
        arrays = [events.get(name) or [] for name in (
            "event_ids", "event_names", "event_times", "available_times", "request_counts",
        )]
        if any(not isinstance(array, list) for array in arrays) or len(
            {len(array) for array in arrays}
        ) != 1:
            raise ValueError("behavior arrays must have equal lengths")
        if not arrays[0]:
            rows.append(dict(**common, kind="missing", modality="behavior",
                             missing_reason="empty_exported_behavior"))
        for evidence_id, name, event_time, available_time, count in zip(*arrays, strict=True):
            event_time = _integer(event_time, "event_time")
            available_time = _integer(available_time, "available_time")
            count = _integer(count, "request_count")
            if name not in vocabulary or count < 1 or not 0 <= event_time <= available_time <= cutoff:
                raise ValueError("unknown event, invalid count or behavior time gate")
            if not isinstance(evidence_id, str) or not evidence_id:
                raise ValueError("event ID is required")
            vector = [0.0] * len(vocabulary)
            vector[vocabulary[name]] = 1.0
            rows.append(dict(
                **common, kind="evidence", modality="behavior", evidence_id=evidence_id,
                locator=f"hive://dws_evistate_mvp_user_sequence_di_v2/{key[1]}/{key[0]}/{evidence_id}",
                available_time=available_time, source_version=DATA_VERSION,
                values=vector + [math.log1p(count)], origin="compressed_behavior_event",
            ))
        stats = _payload(group["STATISTICS"])
        stats_keys = [identity for identity in sidecars if identity[:2] == (key, "statistics")]
        if len(stats_keys) != 1:
            raise ValueError("statistics needs exactly one explicit provenance record")
        identity = stats_keys[0]
        source = sidecars[identity]
        used.add(identity)
        if source.get("kind") == "missing":
            rows.append(dict(**source))
        else:
            if stats.get("behavior_missing_flag") != 0:
                raise ValueError("missing upstream behavior cannot become zero statistics")
            expected_day = (_day(key[2]) - timedelta(days=1)).strftime("%Y%m%d")
            if stats.get("feature_snapshot_date") != expected_day:
                raise ValueError("statistics snapshot must be D-1")
            # Copy only declared metadata: upstream time/locator remain caller-owned.
            metadata = {field: source[field] for field in (
                "evidence_id", "locator", "available_time", "origin",
            )}
            rows.append(dict(**common, **metadata, kind="evidence", modality="statistics",
                             source_version=DATA_VERSION, values=[stats[name] for name in STAT_FIELDS]))
        for modality in ("content_text", "content_image"):
            identities = [identity for identity in sidecars if identity[:2] == (key, modality)]
            missing = [identity for identity in identities
                       if sidecars[identity].get("kind") == "missing"]
            if missing:
                if len(identities) != 1:
                    raise ValueError("missing media conflicts with present provenance")
                rows.append(dict(sidecars[missing[0]]))
                used.add(missing[0])
    media_seen = set()
    for row in media:
        key = _key(row)
        modality = row["modality"]
        identity = (key, modality, row["evidence_id"])
        if identity in media_seen or identity not in sidecars:
            raise ValueError("encoded media requires unique matching provenance")
        media_seen.add(identity)
        source = sidecars[identity]
        if source.get("kind") == "missing":
            raise ValueError("encoded media conflicts with missing provenance")
        feature = "CONTENT_TEXT" if modality == "content_text" else "CONTENT_IMAGE"
        payload = _payload(groups[key][feature])
        id_fields = (
            ("report_content_ids", "post_content_ids") if modality == "content_text"
            else ("report_comment_id_list", "post_comment_id_list", "report_video_id_list",
                  "post_video_id_list", "report_photomode_item_id_list", "post_photomode_item_id_list")
        )
        selected = {item for field in id_fields for item in (payload.get(field) or [])}
        if source.get("source_content_id") not in selected:
            raise ValueError("media provenance refers to content absent from the raw selection")
        rows.append(dict(row, kind="evidence"))
        used.add(identity)
    if used != set(sidecars):
        raise ValueError("provenance has unmatched media; encode every declared record")
    for row in rows:
        if row["kind"] == "evidence":
            record = _evidence(row)
            if record.available_time > groups[_key(row)]["ANCHOR"]["as_of_time"]:
                raise ValueError("evidence is available after the anchor cutoff")
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--provenance", type=Path, required=True)
    parser.add_argument("--media-features", type=Path, required=True)
    parser.add_argument("--event-vocabulary", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = convert_rows(
        read_jsonl(args.raw), read_jsonl(args.provenance), read_jsonl(args.media_features),
        json.loads(args.event_vocabulary.read_text(encoding="utf-8")),
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=args.output.parent, delete=False,
    ) as stream:
        temporary = Path(stream.name)
        for row in rows:
            stream.write(json.dumps(row, allow_nan=False) + "\n")
    try:
        _, summary = prepare_batch(temporary)
        os.link(temporary, args.output)
    finally:
        temporary.unlink()
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
