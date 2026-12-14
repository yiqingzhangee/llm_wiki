"""Request sub-sequence -> one top-level event token (report §4.2).

Semantic inputs are stable codes (scene, result, error, event type) and time gaps;
random event_ids are never embedded.
"""

from __future__ import annotations

import math
import zlib
from collections.abc import Sequence

import torch
from torch import nn

from ..schema import Event, EvidenceEnvelope
from .base import EncoderOutput

_STAT_KEYS = ("request_count", "duration_seconds", "error_rate", "result_transitions", "fail_to_success")


def bucket(value: object, n: int) -> int:
    return zlib.crc32(str(value).encode()) % n


class EventEncoder(nn.Module):
    def __init__(self, dim: int = 128, buckets: int = 4096, version: str = "event-gru-v0") -> None:
        super().__init__()
        self.dim = dim
        self.buckets = buckets
        self.version = version
        self.scene = nn.Embedding(buckets, dim)
        self.result = nn.Embedding(buckets, dim)
        self.error = nn.Embedding(buckets, dim)
        self.event_type = nn.Embedding(buckets, dim)
        self.gap = nn.Linear(1, dim)
        self.gru = nn.GRU(dim, dim, batch_first=True)
        self.out = nn.Linear(2 * dim + len(_STAT_KEYS), dim)

    def forward_event(self, event: Event) -> torch.Tensor:
        reqs = event.requests
        dev = self.gap.weight.device
        b = lambda xs: torch.tensor([bucket(x, self.buckets) for x in xs], device=dev)  # noqa: E731
        gaps = [0.0] + [(y.request_time - x.request_time).total_seconds() for x, y in zip(reqs, reqs[1:])]
        x = (
            self.scene(b(r.scene for r in reqs))
            + self.result(b(r.result for r in reqs))
            + self.error(b(r.error_code for r in reqs))
            + self.gap(torch.tensor(gaps, device=dev).log1p()[:, None])
        )
        _, h = self.gru(x[None])
        stats = torch.tensor([_stat_feature(k, event.stats.get(k, 0.0)) for k in _STAT_KEYS], device=dev)
        etype = self.event_type(torch.tensor(bucket(event.event_type_code, self.buckets), device=dev))
        return self.out(torch.cat([h[0, 0], etype, stats]))

    @torch.no_grad()
    def encode(self, envs: Sequence[EvidenceEnvelope]) -> EncoderOutput:
        if not envs:
            return EncoderOutput.empty(self.dim, self.version)
        tokens = torch.stack([self.forward_event(e.payload) for e in envs])
        return EncoderOutput(tokens, [e.evidence_id for e in envs], self.version)


def _stat_feature(key: str, value: float) -> float:
    return value if key == "error_rate" else math.log1p(value)
