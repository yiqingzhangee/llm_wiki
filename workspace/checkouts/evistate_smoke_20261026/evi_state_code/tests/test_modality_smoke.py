"""Independent modality smoke gates, using explicitly synthetic evidence."""

import hashlib
import json
from datetime import UTC, datetime

import pytest


def _row(modality="behavior", *, user="synthetic-a", day=4):
    cutoff = int(datetime(2026, 10, day, 12, tzinfo=UTC).timestamp())
    return {
        "user_id": user, "business_type": "COMMENT", "date": f"202610{day:02d}",
        "modality": modality, "as_of_time": cutoff,
        "evidence_id": f"{modality}-{user}-{day}", "locator": f"test://{modality}/{user}/{day}",
        "values": [1.0, 2.0], "available_time": cutoff - 20,
        "source_version": "evistate_timefix_v1", "record_version": 1,
        "record_status": "active", "origin": "synthetic-test",
    }


def _write(tmp_path, rows):
    path = tmp_path / "input.jsonl"
    path.write_text("\n".join(json.dumps(row) for row in rows), encoding="utf-8")
    return path


def test_single_day_smoke_encodes_distinct_users_and_preserves_provenance(tmp_path):
    from evi_state.training.modality_smoke import run_smoke

    rows = [_row(), _row(user="synthetic-b", day=1)]
    summary = run_smoke(_write(tmp_path, rows), tmp_path / "run",
                        modality="behavior", max_records=5)
    assert summary["record_count"] == 2
    assert summary["group_count"] == 2
    assert summary["training_steps"] == 0
    assert summary["encoder_initialization"] == "seed-initialized; not pretrained"
    features = [json.loads(line) for line in (tmp_path / "run/features.jsonl").read_text().splitlines()]
    assert features[0]["evidence_id"] == rows[0]["evidence_id"]
    assert features[1]["as_of_time"] == rows[1]["as_of_time"]
    assert len(features[0]["values"]) == 16
    assert features[0]["values"] == features[1]["values"]
    manifest = json.loads((tmp_path / "run/manifest.json").read_text())
    for name, digest in manifest["artifact_sha256"].items():
        assert hashlib.sha256((tmp_path / "run" / name).read_bytes()).hexdigest() == digest


def test_smoke_is_bounded_and_does_not_overwrite(tmp_path):
    from evi_state.training.modality_smoke import run_smoke

    path = _write(tmp_path, [_row("statistics"), _row("statistics", user="synthetic-b")])
    summary = run_smoke(path, tmp_path / "run", modality="statistics")
    assert summary["record_count"] == 1
    assert summary["remaining_records"] is True
    with pytest.raises(FileExistsError):
        run_smoke(path, tmp_path / "run", modality="statistics")


@pytest.mark.parametrize("change", [
    lambda row: row.update(available_time=row["as_of_time"] + 1),
    lambda row: row.update(as_of_time=True),
    lambda row: row.update(values=[float("nan"), 1]),
    lambda row: row.update(record_status="retracted"),
    lambda row: row.update(modality="content_text"),
])
def test_invalid_inputs_fail_before_publishing(tmp_path, change):
    from evi_state.training.modality_smoke import run_smoke

    row = _row()
    change(row)
    with pytest.raises((ValueError, TypeError)):
        run_smoke(_write(tmp_path, [row]), tmp_path / "run", modality="behavior")
    assert not (tmp_path / "run").exists()


def test_identical_seed_reproduces_embeddings_within_same_groups(tmp_path):
    from evi_state.training.modality_smoke import run_smoke

    path = _write(tmp_path, [_row(), dict(_row(), evidence_id="second", values=[3, 4])])
    for name in ("a", "b"):
        run_smoke(path, tmp_path / name, modality="behavior", max_records=2, seed=7)
    assert (tmp_path / "a/features.jsonl").read_bytes() == (tmp_path / "b/features.jsonl").read_bytes()


def test_duplicate_evidence_is_not_counted_twice(tmp_path):
    from evi_state.training.modality_smoke import run_smoke

    with pytest.raises(ValueError, match="duplicate"):
        run_smoke(_write(tmp_path, [_row(), _row()]), tmp_path / "run",
                  modality="behavior", max_records=2)


@pytest.mark.parametrize("modality", ["content_text", "content_image"])
def test_media_smoke_keeps_cutoff_digest_and_marks_injected_backend(tmp_path, modality):
    from evi_state.training.modality_smoke import run_smoke

    class TestBackend:
        dimension = 2

        def encode_text(self, text):
            assert text == "synthetic text"
            return [1.0, 2.0]

        def encode_image(self, image_bytes):
            assert image_bytes == b"synthetic image"
            return [3.0, 4.0]

    model = tmp_path / "test-model"
    model.mkdir()
    (model / "config.json").write_text('{"model_type":"clip"}')
    (model / "model.safetensors").write_bytes(b"test-only weights")
    row = _row(modality)
    row.pop("values")
    if modality == "content_text":
        row["text"] = "synthetic text"
    else:
        image = tmp_path / "test-image"
        image.write_bytes(b"synthetic image")
        row["image_path"] = str(image)
    summary = run_smoke(
        _write(tmp_path, [row]), tmp_path / "run", modality=modality,
        model_path=model, encoder_version="test-only-v1",
        backend_factory=lambda path, device: TestBackend(),
    )
    output = json.loads((tmp_path / "run/features.jsonl").read_text())
    assert output["as_of_time"] == row["as_of_time"]
    assert output["input_digest"]
    assert output["evidence_id"] == row["evidence_id"]
    assert summary["backend"] == "injected-test-backend"
    assert summary["training_steps"] == 0
