"""Policy-conditioned Detector (report §4.6): [CLS; S; ΔS; policy] -> risk, abstain, slot weights b_k."""

from __future__ import annotations

import torch
from torch import nn


class Detector(nn.Module):
    def __init__(self, hidden: int, heads: int, layers: int, dropout: float) -> None:
        super().__init__()
        self.cls = nn.Parameter(torch.zeros(1, 1, hidden))
        self.part_emb = nn.Parameter(torch.zeros(3, hidden))  # state, delta, policy
        layer = nn.TransformerEncoderLayer(hidden, heads, 4 * hidden, dropout, batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.risk_head = nn.Linear(hidden, 1)
        self.abstain_head = nn.Linear(hidden, 1)
        self.slot_score = nn.Linear(hidden, 1)

    def forward(self, state: torch.Tensor, delta: torch.Tensor, policy: torch.Tensor, policy_mask: torch.Tensor):
        """state/delta [N,K,H], policy [N,Lp,H], policy_mask [N,Lp] True = valid."""
        N, K, _ = state.shape
        x = torch.cat(
            [
                self.cls.expand(N, -1, -1),
                state + self.part_emb[0],
                delta + self.part_emb[1],
                policy + self.part_emb[2],
            ],
            dim=1,
        )
        valid = torch.cat([torch.ones(N, 1 + 2 * K, dtype=torch.bool, device=state.device), policy_mask], dim=1)
        h = self.encoder(x, src_key_padding_mask=~valid)
        cls = h[:, 0]
        slot_weights = torch.softmax(self.slot_score(h[:, 1 : 1 + K]).squeeze(-1), dim=-1)
        return self.risk_head(cls).squeeze(-1), self.abstain_head(cls).squeeze(-1), slot_weights, cls
