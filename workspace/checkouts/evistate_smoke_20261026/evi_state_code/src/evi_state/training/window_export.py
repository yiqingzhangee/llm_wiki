"""Convert the authorized COMMENT sample into base evidence and raw media."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from urllib.parse import quote

from .window_run import DATA_VERSION, STATISTICS_FEATURES, _midnight, validate_window_rows

SAMPLE = ("6985468311510647814", "COMMENT", "20261004", 1791141077)
FEATURES = {"ANCHOR", "BEHAVIOR_SEQUENCE", "STATISTICS", "CONTENT_TEXT", "CONTENT_IMAGE"}
TEXT_FIELDS = ("comment_text", "title", "ocr_text", "asr_text")
ENCODED_FIELDS = {
    "values", "encoder_version", "model_digest", "input_digest", "cache_key", "feature_format",
}
MAX_ROWS = 53  # Five supplies + at most 32 text and 16 image representatives.


def _integer(row: dict, field: str) -> int:
    value = row.get(field)
    if type(value) is not int:
        raise ValueError(f"{field} must be an explicit integer")
    return value


def _text(row: dict, field: str) -> str:
    value = row.get(field)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be a nonempty string")
    return value


def _array(row: dict, field: str) -> list:
    value = row.get(field)
    if value is None and field in row:
        return []
    if not isinstance(value, list):
        raise ValueError(f"{field} must be an explicit array or null")  # noqa: TRY004
    return value


def _digest(value: object) -> str:
    return hashlib.sha256(json.dumps(
        value, sort_keys=True, separators=(",", ":"), allow_nan=False,
    ).encode()).hexdigest()


def _payload(row: dict) -> dict:
    value = json.loads(_text(row, "payload_json"))
    if not isinstance(value, dict):
        raise ValueError("payload_json must encode an object")  # noqa: TRY004
    return value


def _sample(row: dict) -> tuple:
    return tuple(_text(row, name) for name in ("user_id", "business_type", "date")) + (
        _integer(row, "as_of_time"),
    )


def _counts(payload: dict, selected: int, maximum: int, unit: str) -> None:
    raw = _integer(payload, f"raw_{unit}_count")
    actual = _integer(payload, f"selected_{unit}_count")
    if actual != selected or not 0 <= actual <= raw or actual != min(raw, maximum):
        raise ValueError(f"{unit} counts do not reconcile")
    if type(payload.get("is_truncated")) is not bool:
        raise ValueError("is_truncated must be boolean")
    if payload["is_truncated"] != (raw > maximum):
        raise ValueError("truncation flag does not reconcile")


def _urls(images: list) -> list[str]:
    urls = []
    for image in images:
        if not isinstance(image, dict):
            raise ValueError("images must contain structs")  # noqa: TRY004
        value = image.get("image_url")
        if value is None:
            continue
        if not isinstance(value, str):
            raise ValueError("image_url must be string")  # noqa: TRY004
        value = value.strip()
        if value.startswith("[") and value.endswith("]"):
            value = value[1:-1].strip()
        if value:
            urls.append(value)
    return sorted(set(urls))


def _local_image(image_id: str, index: dict, root: Path) -> str | None:
    if image_id not in index:
        return None
    value = index[image_id]
    if not isinstance(value, str) or not value.strip() or any(
        token in value for token in ("://", "?", "#")
    ):
        raise ValueError("image index requires plain relative local paths")
    path = Path(value)
    if path.is_absolute() or ".." in path.parts:
        raise ValueError("image index requires relative local paths without traversal")
    resolved = (root / path).resolve()
    if not resolved.is_relative_to(root):
        raise ValueError("local image path escapes image root")
    if not resolved.is_file():
        raise FileNotFoundError(f"local image is missing: {resolved}")
    return str(resolved)


def convert_rows(
    raw: list[dict],
    statistics_provenance: list[dict],
    vocabulary: dict[str, int],
    *,
    image_index: dict[str, str],
    image_root: str | Path,
) -> tuple[list[dict], list[dict]]:
    """Fail closed; no labels, policy, availability imputation, or media vectors.

    DWD representatives are selected by the accompanying exact SQL. Rank and
    duplicate checks bind its latest-visible-version and source-priority result.
    Independent text arrays are reconciled, never zipped to content IDs.
    """
    if not raw:
        raise ValueError("empty export: current authorized sample unavailable")
    if len(raw) > MAX_ROWS or any(
        _integer(row, "export_row_count") != len(raw) for row in raw
    ):
        raise ValueError("export truncated or exceeds proven maximum of 53 rows")
    if not vocabulary or any(
        not isinstance(name, str) or not name.strip() or type(index) is not int
        for name, index in vocabulary.items()
    ) or sorted(vocabulary.values()) != list(range(len(vocabulary))):
        raise ValueError("vocabulary requires known event names and contiguous unique indices")
    if not isinstance(image_index, dict):
        raise ValueError("image index must be an object")  # noqa: TRY004
    root = Path(image_root).resolve()
    group, content = {}, []
    for row in raw:
        if _sample(row) != SAMPLE:
            raise ValueError("exactly one authorized COMMENT anchor is required")
        if row.get("data_version") != DATA_VERSION:
            raise ValueError("current data version required; no old-sample fallback")
        feature = row.get("feature")
        if feature == "RAW_MEDIA":
            content.append(_payload(row))
        elif feature in FEATURES:
            if feature in group:
                raise ValueError("duplicate supply or anchor")
            group[feature] = _payload(row)
        else:
            raise ValueError("unsupported feature")
    if set(group) != FEATURES or group["ANCHOR"] != {"anchor": True}:
        raise ValueError("all five current supply rows including one anchor are required")
    common = dict(zip(("user_id", "business_type", "date"), SAMPLE[:3], strict=True))
    cutoff, midnight = SAMPLE[3], _midnight(SAMPLE[2])
    start = midnight - 6 * 86400
    base = [dict(common, kind="anchor", as_of_time=cutoff, data_version=DATA_VERSION)]
    events = group["BEHAVIOR_SEQUENCE"]
    arrays = [_array(events, field) for field in (
        "event_ids", "event_names", "event_times", "available_times", "request_counts",
    )]
    if len({len(array) for array in arrays}) != 1:
        raise ValueError("behavior arrays must align")
    _counts(events, len(arrays[0]), 512, "event")
    if not arrays[0]:
        raise ValueError("missing behavior: empty selected sequence")
    for evidence_id, name, event_time, available, count in zip(*arrays, strict=True):
        record = {"event_time": event_time, "available_time": available, "request_count": count}
        if name not in vocabulary or _integer(record, "request_count") < 1:
            raise ValueError("unknown event name or invalid request count")
        if not isinstance(evidence_id, str) or not evidence_id.strip():
            raise ValueError("event citation ID is required")
        index = vocabulary[name]
        base.append(dict(
            common, kind="evidence", modality="behavior", evidence_id=evidence_id,
            locator=f"hive://security_dm.dws_evistate_mvp_user_sequence_di_v2/"
                    f"20261004/COMMENT/{quote(evidence_id, safe='')}",
            source_version=DATA_VERSION, record_version=1, record_status="active",
            origin="compressed_behavior_event", event_time=event_time,
            available_time=available, event_type_index=index,
            event_vocabulary=vocabulary,
            values=[float(i == index) for i in range(len(vocabulary))] + [math.log1p(count)],
        ))
    stats = group["STATISTICS"]
    if stats.get("feature_snapshot_date") != "20261003" or (
        type(stats.get("behavior_missing_flag")) is not int
        or stats["behavior_missing_flag"] != 0
    ):
        raise ValueError("statistics require present D-1 source")
    if len(statistics_provenance) != 1:
        raise ValueError("statistics require exactly one explicit availability/provenance sidecar")
    source = statistics_provenance[0]
    if _sample(source) != SAMPLE or source.get("modality") != "statistics":
        raise ValueError("statistics provenance anchor mismatch")
    if source.get("data_version") != DATA_VERSION:
        raise ValueError("statistics provenance version mismatch")
    locator = _text(source, "locator")
    if "?" in locator or "#" in locator or not locator.startswith("hive://"):
        raise ValueError("statistics locator must be a stable Hive citation")
    values = [stats.get(name) for name in STATISTICS_FEATURES]
    if any(type(value) not in (int, float) or not math.isfinite(value) or value < 0
           for value in values):
        raise ValueError("statistics require four finite nonnegative counts")
    base.append(dict(
        common, kind="evidence", modality="statistics",
        evidence_id=_text(source, "evidence_id"), locator=locator,
        origin=_text(source, "origin"), provenance=_text(source, "provenance"),
        available_time=_integer(source, "available_time"), source_version=DATA_VERSION,
        record_status="active", record_version=1, coverage_start_time=midnight - 86400,
        coverage_end_time=midnight, feature_names=list(STATISTICS_FEATURES), values=values,
    ))
    # Validate base contracts without inventing media features in either output.
    validate_window_rows(base + [
        dict(common, kind="missing", modality=modality, missing_reason="awaiting_encoding")
        for modality in ("content_text", "content_image")
    ])
    selected, image_groups = {}, {}
    for modality, feature, maximum in (
        ("content_text", "CONTENT_TEXT", 32), ("content_image", "CONTENT_IMAGE", 16),
    ):
        payload = group[feature]
        ids_by_group = {}
        for source_group in ("REPORT", "POST"):
            prefix = source_group.lower()
            field = f"{prefix}_content_ids" if modality == "content_text" else (
                f"{prefix}_comment_id_list")
            ids = _array(payload, field)
            if any(not isinstance(value, str) or not value.strip() for value in ids):
                raise ValueError("selected content IDs must be nonempty strings")
            ids_by_group[source_group] = ids
            if modality == "content_image":
                urls = _array(payload, f"{prefix}_comment_pic_url_list")
                if len(urls) != len(ids):
                    raise ValueError("image ID and URL group arrays must align")
                for content_id, items in zip(ids, urls, strict=True):
                    if not isinstance(items, list) or not items or any(
                        not isinstance(value, str) or not value.strip() for value in items
                    ) or items != sorted(set(items)):
                        raise ValueError("image groups require sorted unique nonempty URLs")
                    image_groups[content_id] = items
        ids = [value for items in ids_by_group.values() for value in items]
        if len(ids) != len(set(ids)):
            raise ValueError("duplicate selected content ID")
        _counts(payload, len(ids), maximum, "content")
        if not ids:
            raise ValueError(f"missing {modality}: no selected content")
        selected[modality] = ids_by_group
    expected_images = len({url for items in image_groups.values() for url in items})
    if _integer(group["CONTENT_IMAGE"], "selected_image_count") != expected_images:
        raise ValueError("selected image count does not reconcile")
    media, seen = [], set()
    reconstructed = {
        source_group: {field: {} for field in TEXT_FIELDS} for source_group in ("REPORT", "POST")
    }
    for source in content:
        modality = source.get("modality")
        source_group = source.get("source_group")
        content_id = _text(source, "source_content_id")
        if modality not in selected or source_group not in selected[modality] or (
            content_id not in selected[modality][source_group]
        ):
            raise ValueError("raw media is not selected under its source group")
        identity = (modality, content_id)
        if identity in seen:
            raise ValueError("duplicate raw media representative")
        seen.add(identity)
        date = _text(source, "source_date")
        if not start <= _midnight(date) <= midnight or (
            source.get("dwd_data_version") != f"{date}_run_001"
        ):
            raise ValueError("DWD partition/version mismatch")
        if source.get("content_domain") != "COMMENT" or source.get("content_type") != "COMMENT":
            raise ValueError("DWD content domain/type mismatch")
        source_type = source.get("source_type")
        if source_type not in {"HUMAN_REVIEW", "REPORT", "POST"} or source_group != (
            "POST" if source_type == "POST" else "REPORT"
        ):
            raise ValueError("source priority group mismatch")
        if source.get("record_status") != "ACTIVE" or any(
            _integer(source, field) != 1
            for field in ("version_rank", "representative_rank", "version_tie_count")
        ) or _integer(source, "record_version") < 1:
            raise ValueError("latest visible active unambiguous version required")
        content_time, available = (
            _integer(source, "content_time"), _integer(source, "available_time")
        )
        if not start <= content_time <= available <= cutoff:
            raise ValueError("raw content time outside seven-day visible window")
        evidence_id = _text(source, "evidence_id")
        source_record_id = _text(source, "source_record_id")
        citation = (
            f"hive://security_dm.dwd_evistate_content_di/{date}/COMMENT/"
            f"{quote(evidence_id, safe='')}/{source['record_version']}"
        )
        record = dict(
            common, kind="evidence", modality=modality,
            evidence_id=f"{evidence_id}/{'text' if modality == 'content_text' else 'image'}",
            source_evidence_id=evidence_id, locator=citation, origin=source_type,
            source_version=DATA_VERSION, record_version=source["record_version"],
            record_status="active", content_time=content_time, available_time=available,
            source_content_id=content_id, source_record_id=source_record_id,
            source_group=source_group, source_date=date, dwd_data_version=source["dwd_data_version"],
        )
        if modality == "content_text":
            text_fields = {}
            for field in TEXT_FIELDS:
                value = source.get(field)
                if value is not None and not isinstance(value, str):
                    raise ValueError("raw text fields must be string or null")
                if value is not None and value.strip():
                    text_fields[field] = value.strip()
                    reconstructed[source_group][field][content_id] = value.strip()
            if not text_fields:
                raise ValueError("selected raw text is empty")
            record["text_fields"] = text_fields
            record["text"] = "\n".join(f"{field}: {value}" for field, value in text_fields.items())
            raw_payload = text_fields
        else:
            images = _array(source, "images")
            urls = _urls(images)
            if urls != image_groups[content_id]:
                raise ValueError("raw image payload differs from selected URL group")
            references = {}
            for image in images:
                if not _urls([image]):
                    continue
                image_id = _text(image, "image_id")
                if not start <= _integer(image, "content_time") <= (
                    _integer(image, "available_time")
                ) <= available:
                    raise ValueError("raw image time outside visible content prefix")
                url = _urls([image])[0]
                if url in references:
                    if references[url]["image_id"] != image_id:
                        raise ValueError("ambiguous image identity for selected URL")
                    continue
                reference = dict(image, image_url=url)
                path = _local_image(image_id, image_index, root)
                if path is not None:
                    reference["image_path"] = path
                    reference["image_bytes_sha256"] = hashlib.sha256(Path(path).read_bytes()).hexdigest()
                references[url] = reference
            record["images"] = [references[url] for url in urls]
            raw_payload = [{key: value for key, value in image.items()
                            if key not in {"image_path", "image_bytes_sha256"}}
                           for image in record["images"]]
        record["selected_raw_payload_digest"] = _digest(raw_payload)
        media.append(record)
    expected = {(modality, content_id) for modality, groups in selected.items()
                for ids in groups.values() for content_id in ids}
    if seen != expected:
        raise ValueError("selected media missing raw source mapping")
    for source_group, fields in reconstructed.items():
        ids = selected["content_text"][source_group]
        for field, suffix in zip(TEXT_FIELDS, (
            "comment_texts", "title_texts", "video_ocr_texts", "video_asr_texts",
        ), strict=True):
            actual = _array(group["CONTENT_TEXT"], f"{source_group.lower()}_{suffix}")
            wanted = [fields[field][content_id] for content_id in ids if content_id in fields[field]]
            if actual != wanted:
                raise ValueError("independent text array does not match reconstructed raw content")
    return base, sorted(media, key=lambda row: (
        row["modality"] != "content_text", row["evidence_id"],
    ))


def merge_rows(base: list[dict], media_raw: list[dict], encoded: list[dict]) -> list[dict]:
    """Only encoder fields may be added; every raw metadata field is immutable."""
    if len(media_raw) != len(encoded) or not media_raw:
        raise ValueError("encode every raw media row exactly once")
    expected = {}
    for row in media_raw:
        key = (row["modality"], row["evidence_id"])
        if key in expected:
            raise ValueError("duplicate raw media identity")
        expected[key] = row
    merged, seen = list(base), set()
    for row in encoded:
        key = (row.get("modality"), row.get("evidence_id"))
        if key not in expected or key in seen:
            raise ValueError("orphan or duplicate encoded media identity")
        source = expected[key]
        if any(row.get(field) != value for field, value in source.items()) or (
            set(row) - set(source) - ENCODED_FIELDS
        ):
            raise ValueError("encoded media changed IDs, times, payload or metadata")
        for field in ("encoder_version", "model_digest", "input_digest"):
            _text(row, field)
        seen.add(key)
        merged.append(dict(row))
    windows = validate_window_rows(merged)
    if len(windows) != 1 or _sample(windows[0]["anchor"]) != SAMPLE:
        raise ValueError("merge requires exactly the authorized anchor")
    return merged


def _read(path: Path) -> list[dict]:
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    if any(not isinstance(row, dict) for row in rows):
        raise ValueError("JSONL rows must be objects")
    return rows


def _write(path: Path, rows: list[dict]) -> None:
    content = "".join(json.dumps(row, allow_nan=False) + "\n" for row in rows)
    with path.open("x", encoding="utf-8") as stream:
        stream.write(content)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    export = commands.add_parser("export")
    for name in ("raw", "statistics-provenance", "event-vocabulary", "image-index", "image-root"):
        export.add_argument(f"--{name}", type=Path, required=True)
    export.add_argument("--output-dir", type=Path, required=True)
    merge = commands.add_parser("merge")
    for name in ("base", "media-raw", "encoded", "output"):
        merge.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == "export":
        if args.output_dir.exists():
            raise FileExistsError("output directory already exists")
        base, media = convert_rows(
            _read(args.raw), _read(args.statistics_provenance),
            json.loads(args.event_vocabulary.read_text()),
            image_index=json.loads(args.image_index.read_text()), image_root=args.image_root,
        )
        args.output_dir.mkdir(mode=0o700)
        _write(args.output_dir / "evidence_base.jsonl", base)
        _write(args.output_dir / "media_raw.jsonl", media)
        print(json.dumps({"base_rows": len(base), "media_raw_rows": len(media)}))
    else:
        rows = merge_rows(_read(args.base), _read(args.media_raw), _read(args.encoded))
        _write(args.output, rows)
        print(json.dumps({"merged_rows": len(rows)}))


if __name__ == "__main__":
    main()
