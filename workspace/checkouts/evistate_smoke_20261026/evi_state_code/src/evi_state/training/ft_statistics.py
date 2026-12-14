"""Official FT-Transformer adapter; preprocessing remains a source contract."""

from __future__ import annotations

import torch
from rtdl_revisiting_models import FTTransformer
from torch import nn

from .encoders import StructuredEncoderOutput


class StatisticsEncoder(nn.Module):
    """Encode each statistics observation with field embeddings and CLS.

    Six blocks follow the TIBMLLM reference. Width and head count are supplied
    by the caller; the small independent-window runner is an engineering check.
    This adapter performs no normalization or missing-value imputation.
    """

    def __init__(self, input_dim: int, hidden_dim: int, heads: int) -> None:
        super().__init__()
        self.model = FTTransformer(
            n_cont_features=input_dim,
            cat_cardinalities=[],
            n_blocks=6,
            d_block=hidden_dim,
            attention_n_heads=heads,
            attention_dropout=0.0,
            ffn_d_hidden=None,
            ffn_d_hidden_multiplier=4 / 3,
            ffn_dropout=0.0,
            residual_dropout=0.0,
            d_out=None,
        )

    def forward(
        self, values: torch.Tensor, valid_mask: torch.Tensor,
    ) -> StructuredEncoderOutput:
        if values.ndim != 3 or valid_mask.shape != values.shape[:2]:
            raise ValueError("values and valid_mask must have shapes [N,L,F] and [N,L]")
        if valid_mask.dtype != torch.bool:
            raise ValueError("valid_mask must be boolean")
        tokens = values.new_zeros(*values.shape[:2], self.model.cls_embedding.weight.numel())
        if bool(valid_mask.any()):
            tokens[valid_mask] = self.model(values[valid_mask], None)
        denominator = valid_mask.sum(dim=1, keepdim=True).clamp_min(1)
        return StructuredEncoderOutput(tokens, tokens.sum(dim=1) / denominator, valid_mask)
