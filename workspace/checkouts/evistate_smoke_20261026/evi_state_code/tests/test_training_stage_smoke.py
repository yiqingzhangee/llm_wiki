"""Exercise staged fixture training through the public smoke entry point."""

from __future__ import annotations

import json
import subprocess
import sys

import pytest
from omegaconf import OmegaConf

from evi_state.training.smoke import load_smoke_config, run_smoke


@pytest.mark.parametrize("mode", ["p", "c2"])
def test_two_stage_smoke_runs_future_then_policy_loss(mode: str) -> None:
    result = run_smoke(
        mode=mode, sequence_length=7, burn_in_days=6, seed=7, stage="two-stage"
    )

    pretrain = result["stages"]["pretrain"]
    policy = result["stages"]["policy"]
    assert pretrain["risk_loss"] == 0.0 and pretrain["future_loss"] > 0.0
    assert policy["future_loss"] == 0.0 and policy["risk_loss"] > 0.0
    assert pretrain["gradient_norm"] > 0.0 and policy["gradient_norm"] > 0.0
    assert pretrain["finite"] and policy["finite"]


def test_cli_uses_stage_from_config(tmp_path) -> None:
    config = load_smoke_config()
    config["stage"] = "two-stage"
    path = tmp_path / "stages.yaml"
    OmegaConf.save(OmegaConf.create(config), path)
    process = subprocess.run(
        [sys.executable, "-m", "evi_state.training.smoke", "--config", str(path)],
        check=False,
        capture_output=True,
        text=True,
    )

    assert process.returncode == 0, process.stderr
    result = json.loads(process.stdout)
    assert result["stages"]["pretrain"]["risk_loss"] == 0.0
    assert result["stages"]["policy"]["future_loss"] == 0.0
    assert result["stages"]["policy"]["risk_loss"] > 0.0


def test_default_smoke_pretrains_without_review_supervision() -> None:
    result = run_smoke(mode="p", sequence_length=7, burn_in_days=6, seed=7)

    assert result["risk_loss"] == 0.0
    assert result["future_loss"] > 0.0


def test_smoke_rejects_invalid_stage_config(tmp_path) -> None:
    config = load_smoke_config()
    config["stage"] = "invalid"
    path = tmp_path / "invalid.yaml"
    OmegaConf.save(OmegaConf.create(config), path)

    with pytest.raises(ValueError, match="stage"):
        load_smoke_config(path)
