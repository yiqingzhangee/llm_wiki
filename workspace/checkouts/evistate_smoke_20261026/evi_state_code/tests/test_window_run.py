"""Synthetic fixtures test mechanics only, not real media or GPU training."""

import hashlib
import importlib
import json
from copy import deepcopy
from datetime import UTC, datetime

import pytest
import torch


def runner():
    return importlib.import_module("evi_state.training.window_run")


def synthetic_rows(date="20261019"):
    midnight = int(datetime.strptime(date, "%Y%m%d").replace(tzinfo=UTC).timestamp())
    key = {"user_id": "synthetic-user", "business_type": "COMMENT", "date": date}
    rows = [
        dict(key, kind="anchor", as_of_time=midnight + 3600, data_version="evistate_timefix_v1")
    ]
    for modality, values in (
        ("behavior", [1.0, 0.0, 0.693147]),
        ("statistics", [1.0, 2.0, 3.0, 4.0]),
        ("content_text", [0.1, 0.2, 0.3]),
        ("content_image", [0.4, 0.5]),
    ):
        row = dict(
            key,
            kind="evidence",
            modality=modality,
            evidence_id=f"synthetic-{modality}",
            locator=f"synthetic://{modality}",
            available_time=midnight,
            source_version="evistate_timefix_v1",
            values=values,
            record_status="active",
            origin="synthetic",
        )
        if modality == "behavior":
            row.update(event_time=midnight, event_type_index=0)
        elif modality == "statistics":
            row.update(
                coverage_start_time=midnight - 86400,
                coverage_end_time=midnight,
                feature_names=["vv_1d", "comment_cnt_1d", "publish_cnt_1d", "like_cnt_click_1d"],
            )
        else:
            row.update(
                content_time=midnight,
                encoder_version="synthetic-media-fixture",
                model_digest="synthetic-model",
                input_digest=f"synthetic-input-{modality}",
            )
        rows.append(row)
    return rows


def test_module_and_public_api_exist():
    module = runner()
    assert callable(module.validate_window_rows)
    assert callable(module.run_window)


@pytest.mark.parametrize(
    "modality,time_field",
    [
        ("behavior", "event_time"),
        ("content_text", "content_time"),
        ("content_image", "content_time"),
    ],
)
@pytest.mark.parametrize("offset", [-7 * 86400, 3601])
def test_rejects_d7_and_after_cutoff(modality, time_field, offset):
    rows = synthetic_rows()
    evidence = next(row for row in rows if row.get("modality") == modality)
    evidence[time_field] = rows[0]["as_of_time"] - 3600 + offset
    with pytest.raises(ValueError):
        runner().validate_window_rows(rows)


@pytest.mark.parametrize(
    "field,value",
    [
        ("available_time", 9999999999),
        ("values", [float("nan"), 0.0, 1.0]),
        ("values", [1.0, float("inf"), 1.0]),
        ("evidence_id", ""),
        ("locator", ""),
        ("record_version", True),
        ("record_status", "retracted"),
        ("source_version", "old"),
        ("event_type_index", 1),
        ("event_type_index", True),
        ("values", [0.5, 0.5, 0.7]),
    ],
)
def test_rejects_invalid_behavior(field, value):
    rows = synthetic_rows()
    rows[1][field] = value
    with pytest.raises(ValueError):
        runner().validate_window_rows(rows)


@pytest.mark.parametrize(
    "field,offset",
    [
        ("coverage_start_time", -7 * 86400),
        ("coverage_end_time", 3601),
        ("coverage_start_time", -86400 + 1),
        ("coverage_end_time", -1),
    ],
)
def test_rejects_statistics_overrun_or_partial_day(field, offset):
    rows = synthetic_rows()
    rows[2][field] = rows[0]["as_of_time"] - 3600 + offset
    with pytest.raises(ValueError):
        runner().validate_window_rows(rows)


def test_rejects_wrong_statistics_names_and_implicit_availability():
    rows = synthetic_rows()
    rows[2]["feature_names"].reverse()
    with pytest.raises(ValueError):
        runner().validate_window_rows(rows)
    rows = synthetic_rows()
    del rows[2]["available_time"]
    with pytest.raises(ValueError):
        runner().validate_window_rows(rows)


@pytest.mark.parametrize("count", [-1, -0.01, float("nan"), float("inf"), -float("inf")])
def test_rejects_negative_or_nonfinite_statistics_counts(count, tmp_path):
    rows = synthetic_rows()
    rows[2]["values"][1] = count
    destination = tmp_path / "invalid-count"
    with pytest.raises(ValueError):
        runner().run_window(rows, stage="pretrain", output_dir=destination)
    assert not destination.exists()


def test_zero_statistics_counts_are_valid():
    rows = synthetic_rows()
    rows[2]["values"] = [0.0] * 4
    result = runner().run_window(rows, stage="pretrain")
    assert result["changed_parameters_by_modality"]["statistics"] > 0


def test_rejects_duplicate_anchor_id_version_or_orphan():
    rows = synthetic_rows()
    for extra in (deepcopy(rows[0]), deepcopy(rows[1]), dict(rows[1], user_id="orphan")):
        with pytest.raises(ValueError):
            runner().validate_window_rows(rows + [extra])


def test_rejects_dimension_drift():
    rows = synthetic_rows()
    rows.append(dict(rows[3], evidence_id="new", values=[1.0]))
    with pytest.raises(ValueError):
        runner().validate_window_rows(rows)


def test_missing_representation_and_conflicts():
    rows = synthetic_rows()
    evidence = rows.pop()
    missing = {key: evidence[key] for key in ("user_id", "business_type", "date", "modality")}
    missing.update(kind="missing", missing_reason="synthetic absent image")
    with pytest.raises(ValueError):
        runner().validate_window_rows(rows)
    assert len(runner().validate_window_rows(rows + [missing])) == 1
    with pytest.raises(ValueError, match="incomplete"):
        runner().run_window(rows + [missing])
    with pytest.raises(ValueError):
        runner().validate_window_rows(rows + [missing, evidence])


def test_single_anchor_and_boundary_are_valid_without_seven_anchors():
    rows = synthetic_rows()
    rows[1]["event_time"] -= 6 * 86400
    rows[3]["content_time"] = rows[0]["as_of_time"]
    rows[3]["available_time"] = rows[0]["as_of_time"]
    assert len(runner().validate_window_rows(reversed(rows))) == 1
    result = runner().run_window(rows)
    assert result["sample_count"] == 1
    assert result["optimizer_steps"] == 0
    assert result["status"] == "forward-only"
    assert all(len(row["token"]) == 16 for row in result["representation_tokens"])
    assert {row["evidence_id"] for row in result["representation_tokens"]} == {
        row["evidence_id"] for row in rows[1:]
    }


def test_daily_grouping_is_independent_and_extra_samples_are_not_truncated():
    first, second = synthetic_rows(), synthetic_rows("20261020")
    assert len(runner().validate_window_rows(first + second)) == 2
    with pytest.raises(ValueError, match="max_samples"):
        runner().run_window(first + second)
    combined = runner().run_window(first + second, max_samples=2)
    alone = runner().run_window(second)
    combined_tokens = [
        r["token"] for r in combined["representation_tokens"] if r["date"] == "20261020"
    ]
    assert combined_tokens == [r["token"] for r in alone["representation_tokens"]]
    assert combined["windows"][1]["window_start_time"] == second[0]["as_of_time"] - 3600 - 6 * 86400


@pytest.mark.parametrize("max_samples", [0, 11, True])
def test_sample_limit_is_bounded(max_samples):
    with pytest.raises(ValueError):
        runner().run_window(synthetic_rows(), max_samples=max_samples)


def test_real_torch_masked_training_changes_only_target_branches(tmp_path):
    rows = synthetic_rows()
    rows.append(
        dict(
            rows[1],
            evidence_id="synthetic-behavior-2",
            event_time=rows[1]["event_time"] + 1,
            available_time=rows[1]["available_time"] + 1,
            event_type_index=1,
            values=[0.0, 1.0, 0.693147],
        )
    )
    result = runner().run_window(rows, stage="pretrain", steps=2, output_dir=tmp_path / "run")
    assert result["optimizer_steps"] == 2
    assert result["changed_parameter_count"] > 0
    assert result["finite_gradients"]
    assert all(
        step["loss"] == pytest.approx(step["behavior_loss"] + step["statistics_loss"])
        and step["behavior_loss"] > 0
        and step["statistics_loss"] >= 0
        and step["changed_behavior_parameter_count"] > 0
        and step["changed_statistics_parameter_count"] > 0
        and all(value > 0 for value in step["gradient_nonzero_parameter_counts"].values())
        and all(value > 0 for value in step["changed_head_parameters"].values())
        for step in result["training_steps"]
    )
    assert result["changed_parameters_by_modality"]["behavior"] > 0
    assert result["changed_parameters_by_modality"]["statistics"] > 0
    assert all(
        result["changed_parameters_by_modality"][name] == 0
        for name in ("content_text", "content_image")
    )
    assert result["pretrained_modalities"] == ["behavior", "statistics"]
    assert result["frozen_modalities"] == ["content_text", "content_image"]
    assert result["objective"] == (
        "masked_behavior_event_classification+masked_statistics_log1p_count_smooth_l1"
    )
    assert all(value > 0 for value in result["changed_head_parameters"].values())
    assert result["changed_head_parameter_count"] == sum(
        result["changed_head_parameters"].values()
    )
    assert all(record["masked_positions"] for record in result["training_steps"])
    checkpoint = torch.load(tmp_path / "run" / "checkpoint.pt", weights_only=True)
    assert checkpoint["input_digest"] == result["input_digest"]
    assert checkpoint["model_hash"] == result["model_hash"]
    assert checkpoint["objective"] == result["objective"]
    assert "statistics_head.weight" in checkpoint["state_dict"]
    assert all(
        "locator" in row and "record_version" in row and "token" in row
        for row in result["representation_tokens"]
    )
    repeat = runner().run_window(rows, stage="pretrain", steps=2)
    assert repeat["model_hash"] == result["model_hash"]


def test_mask_removes_target_onehot_but_keeps_count(monkeypatch):
    module = runner()
    rows = synthetic_rows()
    seen = []
    original = module.BehaviorEncoder.forward

    def capture(self, values, valid_mask):
        if torch.is_grad_enabled():
            seen.append(values.detach().clone())
        return original(self, values, valid_mask)

    monkeypatch.setattr(module.BehaviorEncoder, "forward", capture)
    module.run_window(rows, stage="pretrain")
    assert len(seen) == 1
    assert seen[0][0, 0, :2].tolist() == [0.0, 0.0]
    assert seen[0][0, 0, 2].item() == pytest.approx(rows[1]["values"][2])


def test_statistics_mask_removes_target_before_encoder_and_reconstructs_log1p(monkeypatch):
    module = runner()
    rows = synthetic_rows()
    rows.append(dict(rows[2], evidence_id="synthetic-statistics-2", values=[5.0, 6.0, 7.0, 8.0]))
    seen, losses = [], []
    original = module.StatisticsEncoder.forward
    original_loss = module.F.smooth_l1_loss

    def capture(self, values, valid_mask):
        seen.append((torch.is_grad_enabled(), values.detach().clone()))
        return original(self, values, valid_mask)

    def capture_loss(prediction, target, *args, **kwargs):
        losses.append((prediction.detach().clone(), target.detach().clone()))
        return original_loss(prediction, target, *args, **kwargs)

    monkeypatch.setattr(module.StatisticsEncoder, "forward", capture)
    monkeypatch.setattr(module.F, "smooth_l1_loss", capture_loss)
    result = module.run_window(rows, stage="pretrain")
    masked = result["training_steps"][0]["masked_statistics"][0]
    cells = list(zip(masked["positions"], masked["feature_indices"], strict=True))
    assert len(cells) == 2
    assert len(set(cells)) == 2
    assert masked["feature_names"] == [rows[2]["feature_names"][feature] for _, feature in cells]
    assert masked["target_values_removed"] is True
    expected = torch.tensor([[rows[2]["values"], rows[-1]["values"]]]).log1p()
    assert [enabled for enabled, _ in seen] == [True, False]
    assert torch.equal(seen[1][1], expected)
    encoder_input = expected.clone()
    for position, feature in cells:
        encoder_input[0, position, feature] = 0
    assert torch.equal(seen[0][1], encoder_input)
    assert len(losses) == 1
    prediction, targets = losses[0]
    assert torch.equal(targets, torch.stack([expected[0, p, f] for p, f in cells]))
    assert result["training_steps"][0]["statistics_loss"] == pytest.approx(
        original_loss(prediction, targets).item()
    )
    assert next(
        row for row in result["representation_tokens"] if row["evidence_id"] == rows[2]["evidence_id"]
    )["values"] == rows[2]["values"]


def test_one_class_pretraining_is_rejected():
    rows = synthetic_rows()
    rows[1]["values"] = [1.0, 0.693147]
    with pytest.raises(ValueError, match="vocabulary"):
        runner().run_window(rows, stage="pretrain")


def test_artifact_hashes_citations_and_overwrite_refusal(tmp_path):
    destination = tmp_path / "run"
    result = runner().run_window(synthetic_rows(), output_dir=destination)
    manifest = json.loads((destination / "manifest.json").read_text())
    for filename, digest in manifest["artifact_sha256"].items():
        assert hashlib.sha256((destination / filename).read_bytes()).hexdigest() == digest
    tokens = [
        json.loads(line)
        for line in (destination / "representation_tokens.jsonl").read_text().splitlines()
    ]
    assert tokens == result["representation_tokens"]
    assert tokens[0]["input_digest"] == result["input_digest"]
    before = (destination / "manifest.json").read_bytes()
    with pytest.raises(FileExistsError):
        runner().run_window(synthetic_rows(), output_dir=destination)
    assert (destination / "manifest.json").read_bytes() == before


def test_cli_forward_binds_exact_input_bytes(tmp_path):
    path = tmp_path / "synthetic.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in synthetic_rows()))
    result = runner().main(["--input", str(path), "--output-dir", str(tmp_path / "cli")])
    assert result["input_digest"] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert result["resources"]["device"] == "cpu"


def test_preserves_media_item_digests_and_every_evidence_field():
    rows = synthetic_rows()
    result = runner().run_window(rows)
    original = {row["evidence_id"]: row for row in rows[1:]}
    for output in result["representation_tokens"]:
        for field, value in original[output["evidence_id"]].items():
            assert output[field] == value
        assert output["window_input_digest"] == result["input_digest"]


@pytest.mark.parametrize(
    "field,value",
    [
        ("as_of_time", True),
        ("as_of_time", 0),
        ("data_version", "old"),
        ("date", "2026-1-01"),
    ],
)
def test_rejects_invalid_anchor(field, value):
    rows = synthetic_rows()
    rows[0][field] = value
    with pytest.raises(ValueError):
        runner().validate_window_rows(rows)


@pytest.mark.parametrize(
    "modality,field",
    [
        ("content_text", "encoder_version"),
        ("content_image", "model_digest"),
        ("content_text", "input_digest"),
        ("behavior", "origin"),
    ],
)
def test_requires_explicit_provenance(modality, field):
    rows = synthetic_rows()
    del next(row for row in rows if row.get("modality") == modality)[field]
    with pytest.raises(ValueError):
        runner().validate_window_rows(rows)


def test_different_versions_are_preserved_per_independent_prefix():
    rows = synthetic_rows()
    rows.append(dict(rows[1], record_version=2))
    result = runner().run_window(rows)
    tokens = [row for row in result["representation_tokens"] if row["modality"] == "behavior"]
    assert [row["record_version"] for row in tokens] == [1, 2]


@pytest.mark.parametrize("encoder", ["BehaviorEncoder", "StatisticsEncoder"])
@pytest.mark.parametrize("multiplier", [float("nan"), 0.0])
def test_invalid_branch_gradient_fails_without_publishing(monkeypatch, tmp_path, encoder, multiplier):
    module = runner()
    cls = getattr(module, encoder)
    original = cls.forward

    def poisoned(self, values, valid_mask):
        output = original(self, values, valid_mask)
        if output.tokens.requires_grad:
            output.tokens.register_hook(lambda gradient: gradient * multiplier)
        return output

    monkeypatch.setattr(cls, "forward", poisoned)
    destination = tmp_path / "bad"
    with pytest.raises(FloatingPointError, match="gradients"):
        module.run_window(synthetic_rows(), stage="pretrain", output_dir=destination)
    assert not destination.exists()


def test_failed_publication_does_not_write_manifest(monkeypatch, tmp_path):
    module = runner()

    def fail_save(*args, **kwargs):
        raise OSError("synthetic disk failure")

    monkeypatch.setattr(module.torch, "save", fail_save)
    destination = tmp_path / "partial"
    with pytest.raises(OSError, match="synthetic disk failure"):
        module.run_window(synthetic_rows(), output_dir=destination)
    assert destination.exists()
    assert not (destination / "manifest.json").exists()
    with pytest.raises(FileExistsError):
        module.run_window(synthetic_rows(), output_dir=destination)


def test_invalid_cli_line_is_not_silently_dropped(tmp_path):
    path = tmp_path / "invalid.jsonl"
    path.write_text(json.dumps(synthetic_rows()[0]) + "\n\n")
    with pytest.raises(ValueError, match="line 2"):
        runner().main(["--input", str(path), "--output-dir", str(tmp_path / "invalid")])


def test_extreme_numeric_input_is_rejected_cleanly():
    rows = synthetic_rows()
    rows[3]["values"][0] = 10**1000
    with pytest.raises(ValueError, match="float32"):
        runner().validate_window_rows(rows)


def test_invalid_statistics_names_type_is_rejected_cleanly():
    rows = synthetic_rows()
    rows[2]["feature_names"] = None
    with pytest.raises(ValueError, match="feature_names"):
        runner().validate_window_rows(rows)


def test_forward_summary_marks_every_branch_frozen():
    result = runner().run_window(synthetic_rows())
    assert set(result["frozen_modalities"]) == set(runner().MODALITIES)
