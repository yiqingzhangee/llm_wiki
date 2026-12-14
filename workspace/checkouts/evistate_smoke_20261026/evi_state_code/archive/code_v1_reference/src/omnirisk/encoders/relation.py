"""Daily relation observation -> RELATION tokens.

Input vectors are precomputed subgraph embeddings (internal GraphSAGE [I4] or HGT [6]);
this module only maps them into the encoder contract.
"""

from __future__ import annotations

import torch
from torch import nn

from ..schema import EvidenceEnvelope
from .base import EncoderOutput


class RelationEncoder(nn.Module):
    def __init__(self, in_dim: int, dim: int = 128, version: str = "relation-linear-v0") -> None:
        super().__init__()
        self.dim = dim
        self.version = version
        self.proj = nn.Linear(in_dim, dim)

    @torch.no_grad()
    def encode(self, env: EvidenceEnvelope | None) -> EncoderOutput:
        if env is None or not env.payload:
            return EncoderOutput.empty(self.dim, self.version)
        tokens = self.proj(torch.tensor(env.payload, dtype=torch.float32))
        return EncoderOutput(tokens, [env.evidence_id] * tokens.shape[0], self.version)
