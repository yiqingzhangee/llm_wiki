from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class EncoderOutput:
    """Unified encoder contract: bounded tokens, one evidence_id per token, and a version."""

    tokens: torch.Tensor  # [L, d]
    evidence_ids: list[str]
    version: str

    def __post_init__(self) -> None:
        if self.tokens.dim() != 2 or self.tokens.shape[0] != len(self.evidence_ids):
            raise ValueError("tokens must be [L, d] with one evidence_id per token")

    @classmethod
    def empty(cls, dim: int, version: str) -> EncoderOutput:
        return cls(torch.zeros(0, dim), [], version)
