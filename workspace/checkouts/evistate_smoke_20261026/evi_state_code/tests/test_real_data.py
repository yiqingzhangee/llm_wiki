"""Integration gates for normalized seven-day evidence exports."""

import json
from datetime import UTC, datetime

import pytest

from evi_state.training.contracts import MODALITIES
from evi_state.training.real_data import prepare_batch


def export_rows():
    rows = []
    for day in range(1, 8):
        date = f"202610{day:02d}"
        start = int(datetime(2026, 10, day, tzinfo=UTC).timestamp())
        rows.append({
            "kind": "anchor", "date": date, "user_id": "test-user",
            "business_type": "COMMENT", "as_of_time": start + 100,
            "data_version": "evistate_timefix_v1",
        })
        for modality in MODALITIES:
            rows.append({
                "kind": "evidence", "date": date, "user_id": "test-user",
                "business_type": "COMMENT", "modality": modality,
                "evidence_id": f"{modality}-{day}", "locator": f"test://{modality}/{day}",
                "values": [1.0, float(day)], "available_time": start + 10,
                "source_version": "evistate_timefix_v1",
                "encoder_version": "test-encoder-v1", "input_digest": f"test-{day}",
            })
    return rows


def write_rows(tmp_path, rows):
    path = tmp_path / "evidence.jsonl"
    path.write_text("\n".join(json.dumps(row) for row in rows))
    return path


def test_batch_preserves_time_and_evidence_without_labels(tmp_path):
    batch, summary = prepare_batch(write_rows(tmp_path, export_rows()))
    assert batch.targets.shape == (1, 7)
    assert batch.burn_in_mask.tolist() == [[True] * 6 + [False]]
    assert not batch.label_mask.any()
    assert batch.evidence_ids["content_text"][0][0][0] == "content_text-1"
    assert summary["model_input_record_counts"]["statistics"] == 7


def test_repeated_prefix_only_updates_event_memory_once(tmp_path):
    rows = export_rows()
    behavior = next(row for row in rows if row.get("modality") == "behavior").copy()
    for row in rows:
        if row.get("modality") == "behavior":
            day = row["date"]
            row.update(behavior)
            row["date"] = day
    batch, summary = prepare_batch(write_rows(tmp_path, rows))
    assert summary["prefix_record_counts"]["behavior"] == 7
    assert summary["model_input_record_counts"]["behavior"] == 1
    assert batch.modality_masks["statistics"].sum() == 7


@pytest.mark.parametrize("change,message", [
    (lambda rows: rows.append(rows[0].copy()), "duplicate"),
    (lambda rows: rows[1].update(available_time=rows[0]["as_of_time"] + 1), "after"),
    (lambda rows: rows[1].update(values=[float("nan")]), "finite"),
    (lambda rows: rows.pop(0), "no corresponding"),
    (lambda rows: rows[0].update(as_of_time=True), "integer"),
    (lambda rows: rows[3].pop("encoder_version"), "encoder_version"),
])
def test_bad_exports_fail_before_training(tmp_path, change, message):
    rows = export_rows()
    change(rows)
    with pytest.raises(ValueError, match=message):
        prepare_batch(write_rows(tmp_path, rows))


def test_missing_source_is_explicit_and_not_a_zero_record(tmp_path):
    rows = export_rows()
    row = next(row for row in rows if row.get("modality") == "content_image")
    row.clear()
    row.update(kind="missing", date="20261001", user_id="test-user",
               business_type="COMMENT", modality="content_image",
               missing_reason="image_encoding_failed")
    batch, summary = prepare_batch(write_rows(tmp_path, rows))
    assert not batch.modality_masks["content_image"][0, 0].any()
    assert batch.missing_reasons["content_image"][0][0] == "image_encoding_failed"
    assert summary["source_missing_reasons"] == {"image_encoding_failed": 1}


def test_same_version_cannot_change_across_rolling_prefixes(tmp_path):
    rows = export_rows()
    behavior = [row for row in rows if row.get("modality") == "behavior"]
    behavior[1].update(evidence_id=behavior[0]["evidence_id"],
                       available_time=behavior[0]["available_time"])
    with pytest.raises(ValueError, match="changes payload"):
        prepare_batch(write_rows(tmp_path, rows))


def test_source_outage_does_not_reapply_seen_events(tmp_path):
    rows = export_rows()
    behavior = next(row for row in rows if row.get("modality") == "behavior").copy()
    for row in rows:
        if row.get("modality") == "behavior":
            day = row["date"]
            row.update(behavior, date=day)
            if day == "20261002":
                row.clear()
                row.update(kind="missing", user_id="test-user", business_type="COMMENT",
                           date=day, modality="behavior", missing_reason="source_outage")
    _, summary = prepare_batch(write_rows(tmp_path, rows))
    assert summary["model_input_record_counts"]["behavior"] == 1
