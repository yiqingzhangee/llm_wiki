"""E1 behavior-statistics encoder: FT-Transformer field tokens, [CLS] as the user-day representation."""

from __future__ import annotations

from collections.abc import Sequence

import torch

from ...encoders.stats import StatsEncoder
from ...schema import DayPacket, SemanticType
from ..probe import ProbeSample, run_cli


def extract(packets: Sequence[DayPacket]) -> dict[str, float | None] | None:
    env = packets[-1].observations.get(SemanticType.STATISTICS)
    if env is None or all(v is None for v in env.payload.values()):
        return None
    return env.payload


def pool(encoder: StatsEncoder, stats: dict[str, float | None]) -> torch.Tensor:
    dev = encoder.weight.device
    raw = [stats.get(f) for f in encoder.field_names]
    values = torch.tensor([[float("nan") if v is None else float(v) for v in raw]], device=dev)
    present = torch.tensor([[v is not None for v in raw]], device=dev)
    h, _ = encoder(values, present)
    return h[0, 0]


def build_encoder(samples: list[ProbeSample]) -> StatsEncoder:
    return StatsEncoder(sorted({k for s in samples for k in s.input}))


if __name__ == "__main__":
    run_cli(__doc__, build_encoder, pool)
