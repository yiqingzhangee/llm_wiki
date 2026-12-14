"""End-to-end deterministic training smoke tests."""

from __future__ import annotations

import subprocess
import sys

import pytest
import torch

from evi_state.training.fixtures import make_fixture_batch
from evi_state.training.model import EviStateModel
from evi_state.training.smoke import load_smoke_config, run_smoke
from evi_state.training.trainer import Trainer


@pytest.mark.parametrize("sequence_length", [7, 30])
def test_fixture_is_deterministic_and_configurable(sequence_length: int) -> None:
    burn_in_days = 6 if sequence_length == 7 else 7
    first = make_fixture_batch(
        sequence_length=sequence_length,
        burn_in_days=burn_in_days,
        seed=11,
    )
    second = make_fixture_batch(
        sequence_length=sequence_length,
        burn_in_days=burn_in_days,
        seed=11,
    )

    assert first.sequence_length == sequence_length
    assert torch.equal(first.policy_tokens, second.policy_tokens)
    assert torch.equal(
        first.modality_tokens["behavior"],
        second.modality_tokens["behavior"],
    )
    assert (first.label_mask & first.burn_in_mask).sum().item() == 0


def test_trainer_rejects_online_snapshot_state() -> None:
    batch = make_fixture_batch(sequence_length=7, burn_in_days=6)
    model = _model(batch, "p")
    trainer = Trainer(model, learning_rate=1e-3)

    with pytest.raises(ValueError, match="online snapshot"):
        trainer.train_step(batch, online_snapshot_state=torch.zeros(1))


@pytest.mark.parametrize("mode", ["p", "c2"])
def test_p_and_c2_complete_forward_backward(mode: str) -> None:
    result = run_smoke(
        mode=mode,
        sequence_length=7,
        burn_in_days=6,
        seed=7,
    )

    assert result["mode"] == mode
    assert result["sequence_length"] == 7
    assert result["total_loss"] > 0.0
    assert result["gradient_norm"] > 0.0
    assert result["finite"]


def test_smoke_config_controls_loss_weights_and_future_policy() -> None:
    config = load_smoke_config()
    result = run_smoke(
        mode="p",
        sequence_length=7,
        burn_in_days=6,
        seed=7,
        risk_weight=0.0,
        future_weight=0.0,
        temperature=config["temperature"],
        negative_min_gap_days=config["negative_min_gap_days"],
        target_version=config["target_version"],
    )

    assert config["online_snapshot"] == "forbidden"
    assert result["total_loss"] == 0.0


def test_training_smoke_module_is_importable_outside_pytest_pythonpath() -> None:
    result = subprocess.run(
        [
            sys.executable,
            "-I",
            "-c",
            "import evi_state.training.smoke",
        ],
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stderr


def _model(batch, mode: str) -> EviStateModel:
    return EviStateModel(
        modality_dims={
            name: tokens.shape[-1] for name, tokens in batch.modality_tokens.items()
        },
        policy_dim=batch.policy_tokens.shape[-1],
        hidden_dim=8,
        heads=2,
        mode=mode,
    )
