"""Run one deterministic EviState training step on CPU fixture data."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from omegaconf import OmegaConf

from .fixtures import make_fixture_batch
from .model import EviStateModel
from .trainer import Trainer


def run_smoke(
    *,
    mode: str,
    sequence_length: int,
    seed: int,
    stage: str = "pretrain",
    burn_in_days: int = 7,
    learning_rate: float = 1e-3,
    risk_weight: float = 1.0,
    future_weight: float = 1.0,
    gradient_clip: float = 1.0,
    temperature: float = 0.1,
    negative_min_gap_days: int = 7,
    target_version: str = "fixture-target-v1",
) -> dict[str, object]:
    """Run one stage, or sequential A/B steps on the same fixture model."""
    if stage not in {"pretrain", "policy", "joint", "two-stage"}:
        raise ValueError("stage must be pretrain, policy, joint, or two-stage")
    torch.manual_seed(seed)
    batch = make_fixture_batch(
        sequence_length=sequence_length,
        burn_in_days=burn_in_days,
        seed=seed,
    )
    model = EviStateModel(
        modality_dims={
            name: tokens.shape[-1]
            for name, tokens in batch.modality_tokens.items()
        },
        policy_dim=batch.policy_tokens.shape[-1],
        hidden_dim=16,
        heads=2,
        mode=mode,
        future_target_version=target_version,
    )
    stages = ("pretrain", "policy") if stage == "two-stage" else (stage,)
    results = {}
    for current_stage in stages:
        results[current_stage] = Trainer(
            model,
            stage=current_stage,
            learning_rate=learning_rate,
            risk_weight=risk_weight,
            future_weight=future_weight,
            gradient_clip=gradient_clip,
            temperature=temperature,
            negative_min_gap_days=negative_min_gap_days,
        ).train_step(batch)
    return {
        "mode": mode,
        "stage": stage,
        "sequence_length": sequence_length,
        "burn_in_days": burn_in_days,
        "future_target_version": target_version,
        **({"stages": results} if stage == "two-stage" else results[stage]),
    }


def load_smoke_config(path: str | Path | None = None) -> dict[str, object]:
    """Load and validate the versioned CPU smoke parameters."""
    config_path = (
        Path(path)
        if path is not None
        else Path(__file__).parents[3] / "conf" / "trainer" / "smoke_cpu.yaml"
    )
    raw = OmegaConf.to_container(OmegaConf.load(config_path), resolve=True)
    if not isinstance(raw, dict):
        raise TypeError("smoke config must be a mapping")
    required = {
        "learning_rate",
        "gradient_clip",
        "lambda_risk",
        "lambda_future",
        "temperature",
        "negative_min_gap_days",
        "target_version",
        "online_snapshot",
        "stage",
    }
    missing = required - set(raw)
    if missing:
        raise ValueError(f"smoke config is missing {sorted(missing)}")
    if raw["online_snapshot"] != "forbidden":
        raise ValueError("smoke config must forbid online snapshots")
    if raw["stage"] not in {"pretrain", "policy", "joint", "two-stage"}:
        raise ValueError("smoke config stage must be pretrain, policy, joint, or two-stage")
    return raw


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("p", "c2"), default="p")
    parser.add_argument("--stage", choices=("pretrain", "policy", "joint", "two-stage"))
    parser.add_argument("--sequence-length", type=int, choices=(7, 24, 30), default=7)
    parser.add_argument("--burn-in-days", type=int, default=6)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--config", type=Path)
    arguments = parser.parse_args()
    config = load_smoke_config(arguments.config)
    print(
        json.dumps(
            run_smoke(
                mode=arguments.mode,
                stage=arguments.stage or str(config["stage"]),
                sequence_length=arguments.sequence_length,
                burn_in_days=arguments.burn_in_days,
                seed=arguments.seed,
                learning_rate=float(config["learning_rate"]),
                risk_weight=float(config["lambda_risk"]),
                future_weight=float(config["lambda_future"]),
                gradient_clip=float(config["gradient_clip"]),
                temperature=float(config["temperature"]),
                negative_min_gap_days=int(config["negative_min_gap_days"]),
                target_version=str(config["target_version"]),
            ),
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
