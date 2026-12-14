"""BERT4Rec-style event Cloze encoding using the maintained BERT implementation."""

from __future__ import annotations

import torch
from torch import nn
from transformers import BertConfig, BertModel

from .encoders import StructuredEncoderOutput


class BehaviorEncoder(nn.Module):
    """Embed event IDs and positions, then apply bidirectional BERT blocks.

    The existing export adapter supplies event onehot followed by count.
    Counts remain in cited input rows; this reference adapter embeds event IDs
    only. Zeroed onehot is MASK (1); padding is 0; event IDs start at 2.
    Internal context-field encoding awaits an authoritative source mapping.
    """

    def __init__(self, input_dim: int, hidden_dim: int, heads: int) -> None:
        super().__init__()
        self.vocabulary = input_dim - 1
        self.model = BertModel(
            BertConfig(
                vocab_size=self.vocabulary + 2,
                hidden_size=hidden_dim,
                num_hidden_layers=2,
                num_attention_heads=heads,
                intermediate_size=4 * hidden_dim,
                max_position_embeddings=512,
                hidden_dropout_prob=0.0,
                attention_probs_dropout_prob=0.0,
                pad_token_id=0,
            ),
            add_pooling_layer=False,
        )

    def forward(
        self, values: torch.Tensor, valid_mask: torch.Tensor,
    ) -> StructuredEncoderOutput:
        if values.ndim != 3 or valid_mask.shape != values.shape[:2]:
            raise ValueError("values and valid_mask must have shapes [N,L,F] and [N,L]")
        if values.shape[1] > 512:
            raise ValueError("BERT sequence exceeds the 512 event-run bound")
        onehot = values[..., :self.vocabulary]
        ids = onehot.argmax(dim=-1) + 2
        ids = ids.masked_fill(onehot.sum(dim=-1) == 0, 1)
        ids = ids.masked_fill(~valid_mask, 0)
        # Expose one padding position to avoid fully masked attention.
        safe_mask = valid_mask.clone()
        safe_mask[:, 0] |= ~safe_mask.any(dim=1)
        output = self.model(
            input_ids=ids, attention_mask=safe_mask, return_dict=True,
        ).last_hidden_state
        tokens = output * valid_mask.unsqueeze(-1)
        denominator = valid_mask.sum(dim=1, keepdim=True).clamp_min(1)
        return StructuredEncoderOutput(tokens, tokens.sum(dim=1) / denominator, valid_mask)
