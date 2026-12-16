"""E1 relation-observation encoder over precomputed subgraph embeddings (GraphSAGE [I4] / HGT [6])."""

from __future__ import annotations

from collections.abc import Sequence

import torch

from ...encoders.relation import RelationEncoder
from ...schema import DayPacket, SemanticType
from ..probe import ProbeSample, run_cli


def extract(packets: Sequence[DayPacket]) -> list[list[float]] | None:
    env = packets[-1].observations.get(SemanticType.RELATION)
    return env.payload if env is not None and env.payload else None


def pool(encoder: RelationEncoder, vectors: list[list[float]]) -> torch.Tensor:
    x = torch.tensor(vectors, dtype=torch.float32, device=encoder.proj.weight.device)
    return encoder.proj(x).mean(0)


def build_encoder(samples: list[ProbeSample]) -> RelationEncoder:
    return RelationEncoder(in_dim=len(samples[0].input[0]))


if __name__ == "__main__":
    run_cli(__doc__, build_encoder, pool)
