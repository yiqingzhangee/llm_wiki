"""Trainable structured encoders and deterministic frozen-feature pooling."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn


@dataclass(frozen=True)
class StructuredEncoderOutput:
    """Token and pooled outputs with the input validity mask preserved."""

    tokens: torch.Tensor
    pooled: torch.Tensor
    valid_mask: torch.Tensor


class _StructuredEncoder(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        heads: int,
        *,
        ordered: bool,
    ) -> None:
        super().__init__()
        self.input_projection = nn.Linear(input_dim, hidden_dim)
        self.position_projection = nn.Linear(1, hidden_dim) if ordered else None
        layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=heads,
            dim_feedforward=2 * hidden_dim,
            dropout=0.0,
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            layer,
            num_layers=1,
            enable_nested_tensor=False,
        )

    def forward(
        self,
        values: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> StructuredEncoderOutput:
        if values.ndim != 3 or valid_mask.shape != values.shape[:2]:
            raise ValueError("values and valid_mask must have shapes [N,L,F] and [N,L]")
        safe_mask = valid_mask.clone()
        safe_mask[:, 0] |= ~safe_mask.any(dim=1)
        projected = self.input_projection(values)
        if self.position_projection is not None:
            positions = torch.linspace(
                0.0,
                1.0,
                values.shape[1],
                device=values.device,
                dtype=values.dtype,
            )
            projected = projected + self.position_projection(
                positions[None, :, None]
            )
        encoded = self.encoder(
            projected,
            src_key_padding_mask=~safe_mask,
        )
        encoded = encoded * valid_mask.unsqueeze(-1)
        denominator = valid_mask.sum(dim=1, keepdim=True).clamp_min(1)
        pooled = encoded.sum(dim=1) / denominator
        return StructuredEncoderOutput(encoded, pooled, valid_mask)


class BehaviorEncoder(_StructuredEncoder):
    """Encode compressed event-run features while preserving run order."""

    def __init__(self, input_dim: int, hidden_dim: int, heads: int) -> None:
        super().__init__(input_dim, hidden_dim, heads, ordered=True)


class StatisticsEncoder(_StructuredEncoder):
    """Encode versioned statistics field features with explicit masks."""

    def __init__(self, input_dim: int, hidden_dim: int, heads: int) -> None:
        super().__init__(input_dim, hidden_dim, heads, ordered=False)


class ImageFrameSetPool(nn.Module):
    """Mean-pool each visual item's unordered set of valid frame images."""

    def forward(
        self,
        frame_features: torch.Tensor,
        frame_mask: torch.Tensor,
    ) -> torch.Tensor:
        if frame_features.ndim != 4 or frame_mask.shape != frame_features.shape[:3]:
            raise ValueError(
                "frame_features and frame_mask must have shapes [N,V,F,D] and [N,V,F]"
            )
        if frame_features.shape[2] != 3:
            raise ValueError("visual items must contain exactly three frame images")
        mask = frame_mask.unsqueeze(-1).to(frame_features.dtype)
        return (frame_features * mask).sum(dim=2) / mask.sum(dim=2).clamp_min(1.0)


__all__ = [
    "BehaviorEncoder",
    "ImageFrameSetPool",
    "StatisticsEncoder",
    "StructuredEncoderOutput",
]
