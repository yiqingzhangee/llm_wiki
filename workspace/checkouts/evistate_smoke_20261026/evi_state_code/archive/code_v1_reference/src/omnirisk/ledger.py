"""EvidenceLedger: versioned, point-in-time evidence store (report §4.1).

Corrections and retractions never overwrite; they append a new version whose
available_time is when the change became known.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import replace
from datetime import date, datetime, time, timedelta
from zoneinfo import ZoneInfo

from .config import DataConfig
from .schema import EvidenceEnvelope, EvidenceKind


def cutoff_for(day: date, cfg: DataConfig) -> datetime:
    tz = ZoneInfo(cfg.timezone)
    midnight = datetime.combine(day + timedelta(days=1), time(0), tzinfo=tz)
    return midnight + timedelta(minutes=cfg.lateness_minutes)


def day_of(t: datetime, cfg: DataConfig) -> date:
    """The business day d with cutoff(d-1) < t <= cutoff(d)."""
    shifted = (t - timedelta(minutes=cfg.lateness_minutes)).astimezone(ZoneInfo(cfg.timezone))
    d = shifted.date()
    if shifted.time() == time(0):
        d -= timedelta(days=1)
    return d


class EvidenceLedger:
    def __init__(self) -> None:
        self._versions: dict[str, list[EvidenceEnvelope]] = defaultdict(list)
        self._by_user: dict[str, set[str]] = defaultdict(set)

    def append(self, env: EvidenceEnvelope) -> None:
        versions = self._versions[env.evidence_id]
        if versions:
            if env.user_id != versions[0].user_id:
                raise ValueError(f"{env.evidence_id}: user_id cannot change across versions")
            if env.available_time < versions[-1].available_time:
                raise ValueError(f"{env.evidence_id}: versions must be appended in available_time order")
        versions.append(env)
        self._by_user[env.user_id].add(env.evidence_id)

    def correct(self, evidence_id: str, available_time: datetime, **changes) -> EvidenceEnvelope:
        new = replace(
            self._versions[evidence_id][-1],
            kind=EvidenceKind.CORRECTION,
            available_time=available_time,
            **changes,
        )
        self.append(new)
        return new

    def retract(self, evidence_id: str, available_time: datetime) -> EvidenceEnvelope:
        return self.correct(evidence_id, available_time, retracted=True)

    def as_of(self, evidence_id: str, cutoff: datetime) -> EvidenceEnvelope | None:
        current = None
        for env in self._versions.get(evidence_id, ()):
            if env.available_time > cutoff:
                break
            current = env
        if current is None or current.retracted:
            return None
        return current

    def first_available(self, evidence_id: str) -> datetime:
        return self._versions[evidence_id][0].available_time

    def visible(self, user_id: str, cutoff: datetime) -> list[EvidenceEnvelope]:
        out = [env for eid in self._by_user.get(user_id, ()) if (env := self.as_of(eid, cutoff))]
        return sorted(out, key=lambda e: (e.event_time, e.evidence_id))
