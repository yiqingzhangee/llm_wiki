from __future__ import annotations

from dataclasses import dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass
class DataConfig:
    window_days: int = 30
    burn_in_days: int = 7
    max_history_days: int = 60
    timezone: str = "UTC"
    lateness_minutes: int = 0

    session_gap_minutes: float = 5.0
    max_requests_per_event: int = 32
    request_head: int = 8
    request_tail: int = 16
    request_mid: int = 8
    max_events_per_day: int = 64
    max_events_per_window: int = 512

    max_texts_per_day: int = 8
    max_texts_per_window: int = 64
    max_text_tokens: int = 256
    text_token_budget: int = 8192
    max_images_per_day: int = 4
    max_images_per_window: int = 16
    image_token_budget: int = 4096

    text_near_dup_cos: float = 0.95
    image_phash_max_hamming: int = 6
    image_near_dup_cos: float = 0.97


@dataclass
class ModelConfig:
    hidden: int = 256
    slots_per_group: int = 4
    heads: int = 4
    detector_layers: int = 2
    dropout: float = 0.1
    # "recurrent" = P (daily recurrent state); "snapshot" = C2 (recompute from visible prefix each day);
    # "single" = C1 (C2 pooled into one vector, structural diagnostic only)
    state_mode: str = "recurrent"
    # report §7.2.4: no_prev_state, obs_recurrent, no_time_gap, no_delta_input, no_policy_input, drop:<modality>
    ablations: list[str] = field(default_factory=list)
    n_risk_types: int = 0  # >0 only after the strong-label audit passes
    n_severity: int = 0
    # content/image/profile/policy come from the frozen Qwen3-VL-4B (hidden 2560)
    modality_dims: dict[str, int] = field(
        default_factory=lambda: {
            "behavior": 128,
            "statistics": 128,
            "content": 2560,
            "image": 2560,
            "relation": 128,
            "profile": 2560,
            "policy": 2560,
        }
    )
    evidence_pool_size: int = 16
    max_citations: int = 16
    citation_quota_per_modality: int = 4
    max_stale_days: int = 7
    min_evidence: int = 1
    abstain_threshold: float = 0.5
    model_version: str = "p-v1"
    state_version: str = "state-v1"


@dataclass
class TrainConfig:
    device: str = "cuda"  # no silent CPU fallback; set "cpu" explicitly for unit tests
    amp_dtype: str = "bfloat16"  # "bfloat16" | "float16" | "none"
    stage: str = "joint"  # "future" (unlabeled pretrain) | "joint"
    lr: float = 1e-4
    weight_decay: float = 0.01
    batch_size: int = 32
    epochs: int = 1
    grad_clip: float = 1.0
    seed: int = 0
    lambda_risk: float = 1.0
    lambda_future: float = 1.0
    lambda_stable: float = 0.1
    lambda_abstain: float = 0.1
    lambda_pu: float = 0.0  # nnPU auxiliary loss on report positives vs unlabeled days
    pu_prior: float = 0.05
    lambda_type: float = 0.0
    lambda_severity: float = 0.0
    tau: float = 0.07
    future_neg_min_gap_days: int = 7
    tbptt_days: int | None = None
    future_epochs: int = 1  # stage 1 on unlabeled sequences
    joint_epochs: int = 3  # stage 2 with matured labels
    max_samples_per_user: int = 2  # per batch, so long-horizon risky users cannot dominate the gradient
    calibration: str = "temperature"  # "temperature" | "isotonic"
    max_memory_gb: float | None = None  # resource gate
    max_hours: float | None = None


@dataclass
class Config:
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)


def _build(cls: type, raw: dict[str, Any]) -> Any:
    known = {f.name: f for f in fields(cls)}
    unknown = set(raw) - set(known)
    if unknown:
        raise KeyError(f"unknown {cls.__name__} keys: {sorted(unknown)}")
    kwargs = {}
    for name, value in raw.items():
        default = getattr(cls(), name)
        kwargs[name] = _build(type(default), value) if is_dataclass(default) else value
    return cls(**kwargs)


def load_config(path: str | Path) -> Config:
    raw = yaml.safe_load(Path(path).read_text()) or {}
    return _build(Config, raw)
