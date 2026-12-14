"""Contracts for bounded local runs, independent of the JSONL loader."""

import hashlib
import json
import subprocess
import sys
from dataclasses import replace

import pytest
import torch

from evi_state.training.fixtures import make_fixture_batch


def _batch(users=2):
    return make_fixture_batch(sequence_length=7, batch_size=users, burn_in_days=6, seed=13)


def _run(batch, **kwargs):
    from evi_state.training.real_run import run_batch

    return run_batch(batch, **kwargs)


def test_consecutive_business_days_allow_different_anchor_clock_times():
    batch = _batch(1)
    shift = torch.arange(7)[None, :] * 60
    cutoffs = batch.cutoff_times - shift
    availability = {name: times - shift[..., None] for name, times in batch.available_times.items()}
    result = _run(replace(batch, cutoff_times=cutoffs, available_times=availability))
    assert result["status"] == "not-trained"


@pytest.mark.parametrize("mode", ["p", "c2"])
def test_forward_builds_trace_without_training_or_risk_claims(tmp_path, mode):
    batch = _batch()
    result = _run(batch, output_dir=tmp_path / "run", mode=mode)
    assert result["status"] == "not-trained"
    assert result["risk_metrics"] is None
    assert result["stages"] == {}
    assert result["split"]["holdout_users"] == 0
    assert result["split"]["scope"] == "engineering-only"
    assert result["resources"]["wall_seconds"] > 0
    assert result["resources"]["peak_gpu_memory_bytes"] is None
    trace = json.loads((tmp_path / "run" / "trace.json").read_text())
    assert trace["sequences"][0]["days"][0]["evidence"][0]["evidence_id"]
    assert trace["sequences"][0]["days"][0]["state_hash"]
    assert trace["model_hash"] == result["model_hash"]
    assert batch.locators["behavior"][0][0][0] in (tmp_path / "run" / "trace.json").read_text()
    for name in ("results.json", "report.md", "manifest.json"):
        text = (tmp_path / "run" / name).read_text()
        assert batch.user_ids[0] not in text
        assert "fixture://" not in text
    manifest = json.loads((tmp_path / "run" / "manifest.json").read_text())
    for name, digest in manifest["artifact_sha256"].items():
        assert hashlib.sha256((tmp_path / "run" / name).read_bytes()).hexdigest() == digest


@pytest.mark.parametrize("stage", ["policy", "pretrain"])
def test_noop_is_acknowledged_with_no_optimizer_steps(stage):
    batch = _batch()
    if stage == "policy":
        batch = replace(batch, label_mask=torch.zeros_like(batch.label_mask))
    else:
        batch = replace(
            batch,
            modality_masks={
                name: torch.zeros_like(mask) for name, mask in batch.modality_masks.items()
            },
        )
    result = _run(batch, stage=stage, future_target_version="test-pinned-v1")
    record = result["stages"][stage]
    assert record["status"] == "not-trained"
    assert record["optimizer_steps"] == 0
    assert record["changed_parameters"] == 0
    assert result["status"] == "not-trained"


def test_seven_day_single_user_does_not_silently_relax_negatives():
    result = _run(_batch(1), stage="pretrain", future_target_version="test-v1")
    assert result["negative_min_gap_days"] == 7
    assert result["stages"]["pretrain"]["status"] == "not-trained"
    assert result["stages"]["pretrain"]["steps"][0]["total_loss"] == 0


@pytest.mark.parametrize("mode", ["p", "c2"])
def test_two_stage_records_actual_updates_freeze_and_policy_isolation(mode):
    result = _run(_batch(), stage="two-stage", future_target_version="test-v1", mode=mode)
    assert result["status"] == "updated"
    for stage in ("pretrain", "policy"):
        assert result["stages"][stage]["optimizer_steps"] == 1
        assert result["stages"][stage]["changed_parameters"] > 0
        assert result["stages"][stage]["finite_gradients"]
    checks = result["two_stage_checks"]
    assert checks["representation_hash_before"] == checks["representation_hash_after"]
    assert checks["frozen_representation"]
    assert checks["policy_isolation"]["state_equal"]
    assert checks["policy_isolation"]["valid_tokens_perturbed"] > 0
    assert checks["generalization_evaluated"] is False


def test_user_disjoint_split_keeps_holdout_out_of_all_train_masks():
    result = _run(_batch(10), stage="two-stage", future_target_version="test-v1", seed=9)
    split = result["split"]
    assert split["train_users"] == 9 and split["holdout_users"] == 1
    assert set(split["train_user_hashes"]).isdisjoint(split["holdout_user_hashes"])
    assert split["train_masks"]["supervised_days"] == 9
    assert split["holdout_masks"]["supervised_days"] == 1
    for stage in result["stages"].values():
        assert stage["gradient_users"] == 9
        assert stage["holdout_users_in_gradients"] == 0
    other = _run(_batch(10), seed=9)
    assert split["train_user_hashes"] == other["split"]["train_user_hashes"]
    assert result["risk_metrics"]["holdout"]["count"] == 1


def test_outputs_refuse_existing_directory_before_running(tmp_path):
    out = tmp_path / "existing"
    out.mkdir()
    marker = out / "keep"
    marker.write_text("unchanged")
    with pytest.raises(FileExistsError):
        _run(_batch(), output_dir=out)
    assert marker.read_text() == "unchanged"
    assert sorted(path.name for path in out.iterdir()) == ["keep"]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"steps": 0},
        {"steps": 101},
        {"negative_min_gap_days": 0},
        {"stage": "pretrain"},
        {"stage": "two-stage"},
    ],
)
def test_invalid_run_configuration_is_rejected(kwargs):
    with pytest.raises(ValueError):
        _run(_batch(), **kwargs)


def test_policy_labels_require_present_valid_policy_tokens():
    batch = _batch()
    batch = replace(batch, policy_mask=torch.zeros_like(batch.policy_mask))
    with pytest.raises(ValueError, match="policy"):
        _run(batch, stage="policy")


def test_future_evidence_is_rejected_even_for_direct_batch_api():
    batch = _batch()
    times = {name: value.clone() for name, value in batch.available_times.items()}
    times["behavior"][0, 0, 0] = batch.cutoff_times[0, 0] + 1
    with pytest.raises(ValueError, match="cutoff"):
        _run(replace(batch, available_times=times))


def test_training_calls_never_receive_holdout_users(monkeypatch):
    from evi_state.training.trainer import Trainer

    seen = []
    original = Trainer.train_step

    def observe(self, batch, **kwargs):
        seen.append((self.stage, set(batch.user_ids), torch.is_grad_enabled()))
        return original(self, batch, **kwargs)

    monkeypatch.setattr(Trainer, "train_step", observe)
    result = _run(_batch(10), stage="two-stage", future_target_version="test-v1")
    holdout = set(result["split"]["holdout_user_hashes"])
    assert [stage for stage, _, _ in seen] == ["pretrain", "policy"]
    for _, users, enabled in seen:
        assert enabled
        assert len(users) == 9
        assert not {hashlib.sha256(user.encode()).hexdigest() for user in users} & holdout


def _export_path(tmp_path):
    from evi_state.training.contracts import MODALITIES

    batch = _batch(1)
    rows = []
    for day in range(7):
        cutoff = int(batch.cutoff_times[0, day])
        common = {
            "date": f"202609{22 + day:02d}",
            "user_id": "private-cli-user",
            "business_type": "COMMENT",
        }
        rows.append(
            {
                **common,
                "kind": "anchor",
                "as_of_time": cutoff,
                "data_version": "evistate_timefix_v1",
            }
        )
        for name in MODALITIES:
            rows.append(
                {
                    **common,
                    "kind": "evidence",
                    "modality": name,
                    "evidence_id": f"private-{name}-{day}",
                    "locator": f"private://{name}/{day}",
                    "values": [1.0, float(day)],
                    "available_time": cutoff - 30,
                    "source_version": "evistate_timefix_v1",
                    "origin": "daily_observation" if name == "statistics" else "event_delta",
                    "encoder_version": "test-v1",
                    "input_digest": f"digest-{day}",
                }
            )
    path = tmp_path / "input.jsonl"
    path.write_text("\n".join(json.dumps(row) for row in rows))
    return path


def test_cli_uses_parent_adapters_and_hashes_inputs(tmp_path):
    from evi_state.training.real_run import main

    path = _export_path(tmp_path)
    out = tmp_path / "cli-run"
    result = main(["--input", str(path), "--output-dir", str(out)])
    assert result["status"] == "not-trained"
    assert result["input_summary"]["sample_count"] == 1
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["input_sha256"]["input"] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert "private-cli-user" not in (out / "results.json").read_text()
    assert result["input_summary"]["encoder_versions"]["content_image"] == ["test-v1"]
    assert "Pic count discrepancy" in result["input_summary"]["known_limitations"][0]
    assert manifest["input_summary"] == result["input_summary"]


def test_actual_cli_policy_run_with_real_supervision_files(tmp_path):
    from evi_state.training.real_data import prepare_batch
    from evi_state.training.supervision_io import load_supervision

    path = _export_path(tmp_path)
    cutoff = int(_batch(1).cutoff_times[0, 6])
    config = {
        "label_version": "test-review-v1",
        "policy_encoder_version": "test-policy-encoder-v1",
        "policies": [
            {
                "policy_id": "comment-risk",
                "policy_version": "test-policy-v1",
                "effective_start": cutoff - 7 * 86400,
                "effective_end": cutoff + 86400,
                "available_time": cutoff - 7 * 86400,
                "policy_text": "PRIVATE_POLICY_TEXT",
            }
        ],
        "mappings": [
            {
                "policy_version": "test-policy-v1",
                "label_l1": "Risk",
                "label_l2": "Abuse",
                "label_l3": "Harassment",
                "risk_target": 1.0,
                "risk_type": "harassment",
                "mapping_version": "test-map-v1",
            }
        ],
        "policy_vectors": {"test-policy-v1": [0.25, -0.5]},
    }
    labels = {
        "user_id": "private-cli-user",
        "business_type": "COMMENT",
        "date": "20260928",
        "records": [
            {
                "label_path_id": "PRIVATE_LABEL_ID",
                "label_source": "HUMAN_REVIEW",
                "label_strength": "strong",
                "label_l1": "Risk",
                "label_l2": "Abuse",
                "label_l3": "Harassment",
                "review_available_time": cutoff - 200,
                "maturity_time": cutoff - 100,
                "appeal_status": "none",
                "censor_flag": False,
                "policy_version": "test-policy-v1",
                "record_version": 1,
                "record_status": "active",
            }
        ],
    }
    config_path, labels_path = tmp_path / "config.json", tmp_path / "labels.jsonl"
    config_path.write_text(json.dumps(config))
    labels_path.write_text(json.dumps(labels) + "\n")
    batch, summary = prepare_batch(path, load_supervision(config_path, labels_path))
    assert int((batch.label_mask & ~batch.burn_in_mask).sum()) == 1
    out = tmp_path / "policy-run"
    command = subprocess.run(
        [
            sys.executable,
            "-m",
            "evi_state.training.real_run",
            "--input",
            str(path),
            "--output-dir",
            str(out),
            "--supervision-config",
            str(config_path),
            "--labels",
            str(labels_path),
            "--stage",
            "policy",
            "--device",
            "cpu",
        ],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert command.returncode == 0, command.stderr
    result = json.loads((out / "results.json").read_text())
    assert result["stages"]["policy"]["optimizer_steps"] == 1
    assert result["stages"]["policy"]["changed_parameters"] > 0
    assert result["risk_metrics"]["train"]["count"] == 1
    assert result["risk_metrics"]["holdout"] is None
    assert (
        result["input_summary"]["model_input_record_counts"]
        == (summary["model_input_record_counts"])
    )
    assert result["input_summary"]["encoder_versions"] == summary["encoder_versions"]
    assert result["input_summary"]["known_limitations"] == summary["known_limitations"]
    manifest = json.loads((out / "manifest.json").read_text())
    assert set(manifest["input_sha256"]) == {"input", "labels", "supervision_config"}
    for name in ("results.json", "report.md", "manifest.json"):
        text = (out / name).read_text()
        for private in (
            "PRIVATE_POLICY_TEXT",
            "PRIVATE_LABEL_ID",
            "private-cli-user",
            "private://",
        ):
            assert private not in text


def test_cli_supervision_import_is_lazy_and_matches_export(tmp_path, monkeypatch):
    from evi_state.training import real_data, supervision_io
    from evi_state.training.real_run import main

    batch = _batch()
    sentinel = object()
    calls = []

    def load(config_path, labels_path):
        calls.append((config_path, labels_path))
        return sentinel

    def prepare(input_path, supervision=None):
        assert supervision is sentinel
        return batch, {"sample_count": 2, "private_url": "https://private.invalid"}

    monkeypatch.setattr(supervision_io, "load_supervision", load)
    monkeypatch.setattr(real_data, "prepare_batch", prepare)
    input_path, config_path, labels_path = (
        tmp_path / name for name in ("input.jsonl", "config.json", "labels.jsonl")
    )
    for path in (input_path, config_path, labels_path):
        path.write_text("{}")
    result = main(
        [
            "--input",
            str(input_path),
            "--output-dir",
            str(tmp_path / "run"),
            "--supervision-config",
            str(config_path),
            "--labels",
            str(labels_path),
            "--stage",
            "policy",
        ]
    )
    assert calls == [(config_path, labels_path)]
    assert result["stages"]["policy"]["status"] == "updated"
    assert "private_url" not in result["input_summary"]


def test_forward_allows_same_user_in_multiple_domains_with_grouped_split():
    batch = _batch(10)
    batch = replace(batch, user_ids=("shared", "shared", *batch.user_ids[2:]))
    result = _run(batch)
    assert result["split"]["train_users"] == 9
    assert result["split"]["holdout_users"] == 0
    assert result["split"]["train_sequences"] == 10


def test_nonfinite_gradient_aborts_without_publishing(tmp_path, monkeypatch):
    from evi_state.training.trainer import Trainer

    original = Trainer.__init__

    def poison(self, *args, **kwargs):
        original(self, *args, **kwargs)
        self.model.detector.risk_head.weight.register_hook(
            lambda grad: torch.full_like(grad, float("inf"))
        )

    monkeypatch.setattr(Trainer, "__init__", poison)
    destination = tmp_path / "failed"
    with pytest.raises(RuntimeError, match="non-finite"):
        _run(_batch(), stage="policy", output_dir=destination)
    assert not destination.exists()


def test_private_summary_text_is_not_copied_into_results_or_manifest(tmp_path):
    private = "https://sensitive.invalid/private-user"
    result = _run(
        _batch(),
        output_dir=tmp_path / "run",
        input_summary={
            "private_user": "private-user",
            "known_limitations": [private],
            "encoder_versions": {"content_text": [private]},
            "source_missing_reasons": {private: 1},
        },
    )
    assert "sha256:" in result["input_summary"]["known_limitations"][0]
    for name in ("report.md", "manifest.json", "results.json"):
        assert private not in (tmp_path / "run" / name).read_text()
