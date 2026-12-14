"""DayPacket -> cached encoder outputs -> padded SequenceBatch."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field, replace
from datetime import date
from typing import Any

import torch

from .encoders.base import EncoderOutput
from .encoders.event_seq import EventEncoder
from .encoders.qwen3vl import Qwen3VLEncoder
from .encoders.relation import RelationEncoder
from .encoders.stats import StatsEncoder
from .schema import OBSERVATION_TYPES, RECURRENT_TYPES, DayPacket, SemanticType

MODALITIES: tuple[str, ...] = tuple(m.value for m in RECURRENT_TYPES + OBSERVATION_TYPES)
RECURRENT_MODALITIES: tuple[str, ...] = tuple(m.value for m in RECURRENT_TYPES)

# label_kind values: which label source supervises a user-day (0 = unlabeled).
UNLABELED, WEAK, MEDIUM, STRONG = 0, 1, 2, 3


@dataclass
class PacketEncoders:
    event: EventEncoder
    stats: StatsEncoder
    relation: RelationEncoder
    vl: Qwen3VLEncoder
    load_image: Callable[[str], object]


def encode_packet(packet: DayPacket, enc: PacketEncoders) -> dict[str, EncoderOutput]:
    out = {
        "behavior": enc.event.encode(packet.events),
        "content": enc.vl.encode_texts(
            [e.payload.raw_text for e in packet.texts], [e.evidence_id for e in packet.texts]
        ),
        "image": enc.vl.encode_images(
            [enc.load_image(e.payload.asset_uri) for e in packet.images], [e.evidence_id for e in packet.images]
        ),
        "relation": enc.relation.encode(packet.observations.get(SemanticType.RELATION)),
    }
    stats_env = packet.observations.get(SemanticType.STATISTICS)
    out["statistics"] = (
        enc.stats.encode(stats_env.payload, stats_env.evidence_id)
        if stats_env
        else EncoderOutput.empty(enc.stats.dim, enc.stats.version)
    )
    profile_env = packet.observations.get(SemanticType.PROFILE)
    parts = []
    if profile_env and profile_env.payload.get("bio"):
        parts.append(enc.vl.encode_texts([profile_env.payload["bio"]], [profile_env.evidence_id]))
    if profile_env and profile_env.payload.get("avatar_uri"):
        img = enc.load_image(profile_env.payload["avatar_uri"])
        parts.append(enc.vl.encode_images([img], [profile_env.evidence_id]))
    out["profile"] = (
        EncoderOutput(torch.cat([p.tokens for p in parts]), [i for p in parts for i in p.evidence_ids], enc.vl.version)
        if parts
        else EncoderOutput.empty(enc.vl.dim, enc.vl.version)
    )
    return out


@dataclass
class SequenceSample:
    user_id: str
    days: list[dict[str, EncoderOutput]]
    day_gap: list[float]
    policy_ids: list[int]
    targets: list[float]
    weights: list[float]  # m_{u,d} * w_s; 0 = unsupervised
    no_change: list[bool]
    label_kind: list[int] | None = None
    type_targets: list[int] | None = None  # -1 = no label
    severity_targets: list[int] | None = None  # -1 = no label
    day_dates: list[date] | None = None
    meta: dict[str, Any] = field(default_factory=dict)  # slice keys: language, region, activity, ...


@dataclass
class SequenceBatch:
    user_ids: list[str]
    tokens: dict[str, torch.Tensor]  # [B, T, L, d_m], frozen encoder outputs
    masks: dict[str, torch.Tensor]  # [B, T, L] True = valid
    evidence_ids: dict[str, list[list[list[str | None]]]]  # [B][T][L]
    day_gap: torch.Tensor  # [B, T]
    policy_ids: torch.Tensor  # [B, T] index into policy bank
    policy_tokens: torch.Tensor  # [P, Lp, d_policy]
    policy_mask: torch.Tensor  # [P, Lp]
    targets: torch.Tensor  # [B, T]
    weights: torch.Tensor  # [B, T]
    no_change: torch.Tensor  # [B, T] bool
    label_kind: torch.Tensor | None = None  # [B, T] long
    type_targets: torch.Tensor | None = None  # [B, T] long, -1 ignored
    severity_targets: torch.Tensor | None = None  # [B, T] long, -1 ignored
    day_dates: list[list[date]] | None = None
    metas: list[dict[str, Any]] | None = None

    def with_masks(self, masks: dict[str, torch.Tensor]) -> SequenceBatch:
        return replace(self, masks=masks)

    def to(self, device: torch.device | str) -> SequenceBatch:
        mv = lambda t: None if t is None else t.to(device, non_blocking=True)  # noqa: E731
        return replace(
            self,
            tokens={k: mv(v) for k, v in self.tokens.items()},
            masks={k: mv(v) for k, v in self.masks.items()},
            day_gap=mv(self.day_gap),
            policy_ids=mv(self.policy_ids),
            policy_tokens=mv(self.policy_tokens),
            policy_mask=mv(self.policy_mask),
            targets=mv(self.targets),
            weights=mv(self.weights),
            no_change=mv(self.no_change),
            label_kind=mv(self.label_kind),
            type_targets=mv(self.type_targets),
            severity_targets=mv(self.severity_targets),
        )


def collate(
    samples: list[SequenceSample],
    modality_dims: dict[str, int],
    policy_tokens: torch.Tensor,
    policy_mask: torch.Tensor,
) -> SequenceBatch:
    B, T = len(samples), len(samples[0].days)
    tokens, masks, ids = {}, {}, {}
    for m in MODALITIES:
        L = max(1, max((len(day[m].evidence_ids) for s in samples for day in s.days if m in day), default=0))
        tok = torch.zeros(B, T, L, modality_dims[m])
        mask = torch.zeros(B, T, L, dtype=torch.bool)
        eid: list[list[list[str | None]]] = [[[None] * L for _ in range(T)] for _ in range(B)]
        for b, s in enumerate(samples):
            for t, day in enumerate(s.days):
                if m not in day or not day[m].evidence_ids:
                    continue
                n = len(day[m].evidence_ids)
                tok[b, t, :n] = day[m].tokens
                mask[b, t, :n] = True
                eid[b][t][:n] = day[m].evidence_ids
        tokens[m], masks[m], ids[m] = tok, mask, eid

    def f(key, dtype=torch.float32, fill=None):
        if fill is not None and any(getattr(s, key) is None for s in samples):
            if all(getattr(s, key) is None for s in samples):
                return None
            return torch.tensor([getattr(s, key) or [fill] * T for s in samples], dtype=dtype)
        return torch.tensor([getattr(s, key) for s in samples], dtype=dtype)

    return SequenceBatch(
        user_ids=[s.user_id for s in samples],
        tokens=tokens,
        masks=masks,
        evidence_ids=ids,
        day_gap=f("day_gap"),
        policy_ids=f("policy_ids", torch.long),
        policy_tokens=policy_tokens,
        policy_mask=policy_mask,
        targets=f("targets"),
        weights=f("weights"),
        no_change=f("no_change", torch.bool),
        label_kind=f("label_kind", torch.long, UNLABELED),
        type_targets=f("type_targets", torch.long, -1),
        severity_targets=f("severity_targets", torch.long, -1),
        day_dates=None if any(s.day_dates is None for s in samples) else [s.day_dates for s in samples],
        metas=[s.meta for s in samples],
    )
