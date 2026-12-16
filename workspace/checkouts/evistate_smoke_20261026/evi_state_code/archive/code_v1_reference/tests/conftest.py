import torch

from omnirisk.batching import MODALITIES, SequenceBatch
from omnirisk.config import Config, ModelConfig

DIM = 8


def small_cfg(mode: str = "recurrent") -> Config:
    cfg = Config()
    cfg.model = ModelConfig(
        hidden=16,
        slots_per_group=2,
        heads=2,
        detector_layers=1,
        dropout=0.0,
        state_mode=mode,
        modality_dims={m: DIM for m in [*MODALITIES, "policy"]},
    )
    cfg.data.window_days = 10
    cfg.data.burn_in_days = 3
    cfg.train.device = "cuda" if torch.cuda.is_available() else "cpu"
    return cfg


def make_batch(B: int = 3, T: int = 10, L: int = 4, seed: int = 0, empty_days=()) -> SequenceBatch:
    g = torch.Generator().manual_seed(seed)
    tokens = {m: torch.randn(B, T, L, DIM, generator=g) for m in MODALITIES}
    masks = {m: torch.rand(B, T, L, generator=g) > 0.3 for m in MODALITIES}
    for t in empty_days:
        for m in MODALITIES:
            masks[m][:, t] = False
    ids = {
        m: [[[f"{m}-{b}-{t}-{l}" if masks[m][b, t, l] else None for l in range(L)] for t in range(T)] for b in range(B)]
        for m in MODALITIES
    }
    return SequenceBatch(
        user_ids=[f"u{b}" for b in range(B)],
        tokens=tokens,
        masks=masks,
        evidence_ids=ids,
        day_gap=torch.ones(B, T),
        policy_ids=torch.zeros(B, T, dtype=torch.long),
        policy_tokens=torch.randn(2, 3, DIM, generator=g),
        policy_mask=torch.ones(2, 3, dtype=torch.bool),
        targets=(torch.rand(B, T, generator=g) > 0.5).float(),
        weights=torch.ones(B, T),
        no_change=torch.zeros(B, T, dtype=torch.bool),
    )
