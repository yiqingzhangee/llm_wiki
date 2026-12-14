from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from .batching import MODALITIES, RECURRENT_MODALITIES, SequenceBatch
from .config import ModelConfig
from .detector import Detector
from .state_updater import STATE_ABLATIONS, SlotState

MODEL_ABLATIONS = frozenset({"no_delta_input", "no_policy_input"})


def parse_ablations(names: list[str]) -> tuple[frozenset[str], frozenset[str], frozenset[str]]:
    """Split §7.2.4 ablations into (state flags, detector flags, dropped modalities)."""
    state, model, dropped = set(), set(), set()
    for n in names:
        if n.startswith("drop:"):
            m = n.split(":", 1)[1]
            if m not in MODALITIES:
                raise ValueError(f"unknown modality in ablation {n!r}")
            dropped.add(m)
        elif n in STATE_ABLATIONS:
            state.add(n)
        elif n in MODEL_ABLATIONS:
            model.add(n)
        else:
            raise ValueError(f"unknown ablation {n!r}")
    return frozenset(state), frozenset(model), frozenset(dropped)


class Projector(nn.Module):
    def __init__(self, in_dim: int, hidden: int) -> None:
        super().__init__()
        self.proj = nn.Linear(in_dim, hidden)
        self.norm = nn.LayerNorm(hidden)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.norm(self.proj(x))


@dataclass
class ModelOutput:
    risk_logit: torch.Tensor  # [B, T]
    abstain_logit: torch.Tensor  # [B, T]
    slot_weights: torch.Tensor  # [B, T, K]
    state: torch.Tensor  # [B, T, K, H]
    stable_ref: torch.Tensor  # [B, T, K, H]
    stale: torch.Tensor  # [B, T, G]
    gates: torch.Tensor  # [B, T, Gm] mean update gate (zeros for C2/C1)
    type_logits: torch.Tensor | None = None  # [B, T, n_risk_types]
    severity_logits: torch.Tensor | None = None  # [B, T, n_severity]


class RiskModel(nn.Module):
    """Trainable part only: projectors, slot state, detector, heads. Encoders are frozen upstream."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        dims, H = cfg.modality_dims, cfg.hidden
        self.cfg = cfg
        state_abl, self.model_ablations, self.dropped = parse_ablations(cfg.ablations)
        self.projectors = nn.ModuleDict({m: Projector(dims[m], H) for m in MODALITIES})
        self.policy_projector = Projector(dims["policy"], H)
        self.state = SlotState(H, cfg.slots_per_group, cfg.heads, cfg.dropout, cfg.state_mode, state_abl)
        # C1 pools C2's slots into one vector; the extra MLP keeps total parameters close to C2/P.
        self.single_proj = (
            nn.Sequential(nn.Linear(H, H), nn.GELU(), nn.Linear(H, H), nn.LayerNorm(H))
            if cfg.state_mode == "single"
            else None
        )
        self.detector = Detector(H, cfg.heads, cfg.detector_layers, cfg.dropout)
        self.future_heads = nn.ModuleDict({m: nn.Linear(H, dims[m]) for m in RECURRENT_MODALITIES})
        self.type_head = nn.Linear(H, cfg.n_risk_types) if cfg.n_risk_types else None
        self.severity_head = nn.Linear(H, cfg.n_severity) if cfg.n_severity else None

    def project(self, batch: SequenceBatch):
        tok = {m: self.projectors[m](batch.tokens[m]) for m in MODALITIES}
        mask = {m: torch.zeros_like(v) if m in self.dropped else v for m, v in batch.masks.items()}
        return tok, mask

    def policy(self, batch: SequenceBatch):
        pol_mask = batch.policy_mask[batch.policy_ids]
        if "no_policy_input" in self.model_ablations:
            pol_mask = torch.zeros_like(pol_mask)
        return self.policy_projector(batch.policy_tokens)[batch.policy_ids], pol_mask

    def detect(self, state, prev_state, policy, policy_mask):
        delta = state - prev_state
        if "no_delta_input" in self.model_ablations:
            delta = torch.zeros_like(delta)
        return self.detector(state, delta, policy, policy_mask)

    def _single(self, s: torch.Tensor) -> torch.Tensor:
        return self.single_proj(s.mean(-2))[..., None, :]

    def forward(self, batch: SequenceBatch, tbptt_days: int | None = None) -> ModelOutput:
        tok, mask = self.project(batch)
        state, stable_ref, stale, gates = self.state(tok, mask, batch.day_gap, tbptt_days)
        if self.single_proj is not None:
            state, stable_ref = self._single(state), self._single(stable_ref)
        B, T, K, _ = state.shape
        prev = torch.cat([state[:, :1], state[:, :-1]], dim=1)
        pol, pol_mask = self.policy(batch)
        risk, abstain, slot_w, cls = self.detect(
            state.flatten(0, 1), prev.flatten(0, 1), pol.flatten(0, 1), pol_mask.flatten(0, 1)
        )
        head = lambda h: None if h is None else h(cls).view(B, T, -1)  # noqa: E731
        return ModelOutput(
            risk.view(B, T),
            abstain.view(B, T),
            slot_w.view(B, T, K),
            state,
            stable_ref,
            stale,
            gates,
            head(self.type_head),
            head(self.severity_head),
        )
