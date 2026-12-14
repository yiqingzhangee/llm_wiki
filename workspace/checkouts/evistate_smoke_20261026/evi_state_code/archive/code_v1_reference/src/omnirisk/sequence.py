"""Point-in-time 30-day sequence construction from the ledger (report §6.1, §6.5)."""

from __future__ import annotations

import hashlib
from collections.abc import Callable
from datetime import date, datetime, timedelta

from .config import DataConfig
from .event_builder import cap_items
from .ledger import EvidenceLedger, cutoff_for, day_of
from .schema import OBSERVATION_TYPES, DayPacket, EvidenceEnvelope, SemanticType


def _time(env: EvidenceEnvelope):
    return (env.event_time, env.evidence_id)


def _event_stratum(env: EvidenceEnvelope):
    return (env.payload.event_type_code, env.event_time.hour // 6)


def _content_stratum(env: EvidenceEnvelope):
    return env.event_id is not None


def build_day_packets(
    ledger: EvidenceLedger,
    user_id: str,
    target_day: date,
    cfg: DataConfig,
    *,
    knowledge_cutoff: datetime | None = None,
    window_days: int | None = None,
    text_cost: Callable[[EvidenceEnvelope], int] | None = None,
    image_cost: Callable[[EvidenceEnvelope], int] | None = None,
) -> list[DayPacket]:
    """One DayPacket per day ending at `target_day`.

    Each item is assigned to the day its first version became available. By default day d
    sees the ledger as of cutoff(d); a replay after a correction passes `knowledge_cutoff`
    so every day sees the corrected versions.
    """
    n = window_days or cfg.window_days
    days = [target_day - timedelta(days=n - 1 - i) for i in range(n)]
    packets = []
    for d in days:
        kc = knowledge_cutoff or cutoff_for(d, cfg)
        p = DayPacket(user_id=user_id, day=d, cutoff=cutoff_for(d, cfg))
        for env in ledger.visible(user_id, kc):
            if day_of(ledger.first_available(env.evidence_id), cfg) != d:
                continue
            st = env.semantic_type
            if st is SemanticType.BEHAVIOR:
                p.events.append(env)
            elif st is SemanticType.CONTENT:
                p.texts.append(env)
            elif st is SemanticType.IMAGE:
                p.images.append(env)
            elif st in OBSERVATION_TYPES:
                cur = p.observations.get(st)
                if cur is None or env.available_time >= cur.available_time:
                    p.observations[st] = env
        p.events = cap_items(p.events, cfg.max_events_per_day, _time, _event_stratum)
        p.texts = cap_items(p.texts, cfg.max_texts_per_day, _time, _content_stratum)
        p.images = cap_items(p.images, cfg.max_images_per_day, _time, _content_stratum)
        packets.append(p)

    _cap_window(packets, "events", cfg.max_events_per_window, _event_stratum)
    _cap_window(packets, "texts", cfg.max_texts_per_window, _content_stratum)
    _cap_window(packets, "images", cfg.max_images_per_window, _content_stratum)
    if text_cost:
        _apply_budget(packets, "texts", text_cost, cfg.text_token_budget)
    if image_cost:
        _apply_budget(packets, "images", image_cost, cfg.image_token_budget)
    return packets


def _cap_window(packets: list[DayPacket], attr: str, max_n: int, stratum) -> None:
    all_items = [e for p in packets for e in getattr(p, attr)]
    keep = {e.evidence_id for e in cap_items(all_items, max_n, _time, stratum)}
    for p in packets:
        setattr(p, attr, [e for e in getattr(p, attr) if e.evidence_id in keep])


def _apply_budget(packets: list[DayPacket], attr: str, cost, budget: int) -> None:
    """Keep the most recent items whose cumulative cost fits the window budget."""
    items = sorted((e for p in packets for e in getattr(p, attr)), key=_time, reverse=True)
    keep, used = set(), 0
    for e in items:
        c = cost(e)
        if used + c > budget:
            continue
        keep.add(e.evidence_id)
        used += c
    for p in packets:
        setattr(p, attr, [e for e in getattr(p, attr) if e.evidence_id in keep])


def is_no_change(prev: DayPacket | None, cur: DayPacket) -> bool:
    """No event delta and no observation change: the only days L_stable applies to (report §5.3)."""
    if cur.events or cur.texts or cur.images:
        return False
    if not cur.observations:
        return True
    if prev is None:
        return False
    payload = lambda p: {t: e.payload for t, e in p.observations.items()}  # noqa: E731
    return payload(prev) == payload(cur)


def evidence_prefix_hash(
    ledger: EvidenceLedger, user_id: str, knowledge_cutoff: datetime, through_day: date, cfg: DataConfig
) -> str:
    """Fingerprint of evidence assigned to days <= through_day, as known at knowledge_cutoff.

    A late correction to old evidence changes this hash and invalidates snapshots.
    """
    h = hashlib.sha1()
    for env in ledger.visible(user_id, knowledge_cutoff):
        if day_of(ledger.first_available(env.evidence_id), cfg) <= through_day:
            h.update(f"{env.evidence_id}|{env.available_time.isoformat()}\n".encode())
    return h.hexdigest()
