"""Raw export gates use small synthetic records, never platform data."""

import json
from datetime import UTC, datetime

import pytest

from evi_state.training.real_export import STAT_FIELDS, convert_rows, main


def inputs():
    raw, provenance, media = [], [], []
    for day in range(1, 8):
        key = {"user_id": "test-user", "business_type": "COMMENT", "date": f"202610{day:02d}"}
        cutoff = int(datetime(2026, 10, day, tzinfo=UTC).timestamp()) + 100
        for feature in ("ANCHOR", "BEHAVIOR_SEQUENCE", "STATISTICS",
                        "CONTENT_TEXT", "CONTENT_IMAGE"):
            payload = {}
            if feature == "BEHAVIOR_SEQUENCE":
                payload = {"event_ids": [f"event-{day}"], "event_names": ["comment"],
                           "event_times": [cutoff - 20], "available_times": [cutoff - 10],
                           "request_counts": [2]}
            elif feature == "STATISTICS":
                payload = dict.fromkeys(STAT_FIELDS, 1)
                payload.update(feature_snapshot_date=f"202609{30:02d}" if day == 1
                               else f"202610{day - 1:02d}", behavior_missing_flag=0)
            elif feature == "CONTENT_TEXT":
                payload = {"report_content_ids": [f"content-{day}"]}
            elif feature == "CONTENT_IMAGE":
                payload = {"post_comment_id_list": [f"content-{day}"]}
            raw.append(dict(**key, feature=feature, as_of_time=cutoff,
                            data_version="evistate_timefix_v1",
                            payload_json=json.dumps(payload)))
        provenance.append(dict(**key, modality="statistics", available_time=cutoff - 5,
                               evidence_id=f"stats-{day}", locator=f"test://stats/{day}",
                               origin="verified_behavior_snapshot"))
        for modality in ("content_text", "content_image"):
            media.append(dict(**key, modality=modality, available_time=cutoff - 5,
                              evidence_id=f"{modality}-{day}", locator=f"test://{modality}/{day}",
                              origin="test", values=[1, 2], encoder_version="test-clip",
                              input_digest="test-digest", source_version="evistate_timefix_v1"))
            provenance.append(dict(**key, modality=modality,
                                   evidence_id=f"{modality}-{day}",
                                   source_content_id=f"content-{day}"))
    return raw, provenance, media


def test_conversion_preserves_raw_times_and_explicit_media_pairs():
    raw, provenance, media = inputs()
    rows = convert_rows(raw, provenance, media, {"comment": 0})
    assert len(rows) == 35
    behavior = next(row for row in rows if row.get("modality") == "behavior")
    assert behavior["evidence_id"] == "event-1"
    assert behavior["values"][0] == 1
    assert behavior["available_time"] == raw[0]["as_of_time"] - 10


@pytest.mark.parametrize("case", ["duplicates", "arrays", "future", "unpaired", "missing"])
def test_bad_export_cannot_be_published(case):
    raw, provenance, media = inputs()
    if case == "duplicates":
        raw.append(raw[0].copy())
    elif case == "arrays":
        raw[1]["payload_json"] = json.dumps({"event_ids": ["a"], "event_names": []})
    elif case == "future":
        provenance[0]["available_time"] = raw[0]["as_of_time"] + 1
    elif case == "unpaired":
        provenance[1]["source_content_id"] = "not-selected"
    else:
        provenance.pop(0)
    with pytest.raises(ValueError):
        convert_rows(raw, provenance, media, {"comment": 0})


def test_raw_cli_publishes_validated_batch_and_rejects_overwrite(tmp_path, monkeypatch):
    from evi_state.training.real_data import prepare_batch
    from evi_state.training.real_run import run_batch

    raw, provenance, media = inputs()
    argv = ["real_export"]
    for name, records in (("raw", raw), ("provenance", provenance), ("media-features", media)):
        path = tmp_path / f"{name}.jsonl"
        path.write_text("\n".join(json.dumps(record) for record in records))
        argv.extend((f"--{name}", str(path)))
    vocabulary = tmp_path / "vocabulary.json"
    vocabulary.write_text('{"comment": 0}')
    destination = tmp_path / "evidence.jsonl"
    argv.extend(("--event-vocabulary", str(vocabulary), "--output", str(destination)))
    monkeypatch.setattr("sys.argv", argv)
    main()
    batch, summary = prepare_batch(destination)
    result = run_batch(batch, input_summary=summary, output_dir=tmp_path / "report")
    assert result["status"] == "not-trained"
    assert (tmp_path / "report" / "manifest.json").is_file()
    previous = destination.read_bytes()
    with pytest.raises(FileExistsError):
        main()
    assert destination.read_bytes() == previous
