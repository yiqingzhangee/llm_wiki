"""E1 behavior-sequence encoder: request sub-sequences -> event tokens, mean-pooled per user-day."""

from __future__ import annotations

from collections.abc import Sequence

import torch

from ...encoders.event_seq import EventEncoder
from ...schema import DayPacket, Event
from ..probe import ProbeSample, run_cli


def extract(packets: Sequence[DayPacket]) -> list[Event] | None:
    events = [e.payload for p in packets for e in p.events]
    return events or None


def pool(encoder: EventEncoder, events: list[Event]) -> torch.Tensor:
    return torch.stack([encoder.forward_event(e) for e in events]).mean(0)


def build_encoder(samples: list[ProbeSample]) -> EventEncoder:
    return EventEncoder()


if __name__ == "__main__":
    run_cli(__doc__, build_encoder, pool)
