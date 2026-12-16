"""Immutable EviState evidence and trace contracts."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime
from enum import StrEnum


class EvidenceKind(StrEnum):
    """Evidence routing categories."""

    BEHAVIOR = "behavior"
    STATISTICS = "statistics"
    TEXT = "text"
    IMAGE = "image"
    RELATION = "relation"

    @property
    def is_observation(self) -> bool:
        """Return whether the kind is a daily overwrite observation."""
        return self in {EvidenceKind.STATISTICS, EvidenceKind.RELATION}


@dataclass(frozen=True)
class EvidenceEnvelope:
    """Versioned, time-bounded evidence that can be traced to its source."""

    evidence_id: str
    user_id: str
    kind: EvidenceKind
    event_time: datetime
    available_time: datetime
    source_version: str
    locator: str
    value: float = 0.0
    retracted: bool = False
    corrects_evidence_id: str | None = None
    missing_reason: str | None = None

    def __post_init__(self) -> None:
        """Validate stable references and timezone-aware timestamps."""
        if not all((self.evidence_id, self.user_id, self.source_version, self.locator)):
            raise ValueError("Evidence IDs, user ID, source version, and locator are required.")
        if self.event_time.tzinfo is None or self.available_time.tzinfo is None:
            raise ValueError("Evidence timestamps must be timezone-aware.")

    def is_available_at(self, cutoff: datetime) -> bool:
        """Return whether this evidence was available by a decision cutoff."""
        if cutoff.tzinfo is None:
            raise ValueError("Cutoff must be timezone-aware.")
        return self.available_time <= cutoff


@dataclass(frozen=True)
class UserDayBundle:
    """Time-valid event deltas and daily overwrite observations for one user/day."""

    user_id: str
    day: date
    events: tuple[EvidenceEnvelope, ...]
    observations: tuple[EvidenceEnvelope, ...]


@dataclass(frozen=True)
class RiskLabel:
    """A mature, versioned daily risk label."""

    user_id: str
    day: date
    value: float
    maturity_time: datetime
    policy_version: str


@dataclass(frozen=True)
class ModelVersion:
    """Versions required to reproduce an inference result."""

    model: str
    encoder: str
    data: str


@dataclass(frozen=True)
class DecisionTrace:
    """Replayable risk decision summary containing only ledger references."""

    user_id: str
    day: date
    model_version: ModelVersion
    policy_version: str
    risk_score: float
    abstain_score: float
    evidence_ids: tuple[str, ...]
    stale_days: int
    missing_reason: str | None


__all__ = [
    "DecisionTrace",
    "EvidenceEnvelope",
    "EvidenceKind",
    "ModelVersion",
    "RiskLabel",
    "UserDayBundle",
]
