"""Behavior-statistics encoder: FT-Transformer-style field tokens + [CLS] (candidate in E1, report §4.4).

The internal alternative is the TIBMLLM Behavior Encoder [I1]; both must expose this interface.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import torch
from torch import nn

from .base import EncoderOutput


class StatsEncoder(nn.Module):
    def __init__(
        self, field_names: Sequence[str], dim: int = 128, layers: int = 2, heads: int = 4, version: str = "stats-ft-v0"
    ) -> None:
        super().__init__()
        self.field_names = list(field_names)
        self.dim = dim
        self.version = version
        self.weight = nn.Parameter(torch.randn(len(self.field_names), dim) * 0.02)
        self.bias = nn.Parameter(torch.zeros(len(self.field_names), dim))
        self.cls = nn.Parameter(torch.zeros(1, 1, dim))
        layer = nn.TransformerEncoderLayer(dim, heads, 4 * dim, batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)

    def forward(self, values: torch.Tensor, present: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = values.nan_to_num(0.0)[..., None] * self.weight + self.bias
        x = torch.cat([self.cls.expand(x.shape[0], -1, -1), x], dim=1)
        valid = torch.cat([torch.ones_like(present[:, :1]), present], dim=1)
        return self.encoder(x, src_key_padding_mask=~valid), valid

    @torch.no_grad()
    def encode(self, stats: Mapping[str, float | None], evidence_id: str) -> EncoderOutput:
        raw = [stats.get(f) for f in self.field_names]
        present = torch.tensor([[v is not None for v in raw]])
        if not present.any():
            return EncoderOutput.empty(self.dim, self.version)
        values = torch.tensor([[float("nan") if v is None else float(v) for v in raw]])
        h, valid = self(values, present)
        tokens = h[0][valid[0]]
        return EncoderOutput(tokens, [evidence_id] * tokens.shape[0], self.version)
