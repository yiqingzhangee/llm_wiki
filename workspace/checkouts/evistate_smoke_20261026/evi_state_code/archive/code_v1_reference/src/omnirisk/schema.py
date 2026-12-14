"""Data contracts: requests, events, content, observations, labels and the EvidenceEnvelope (report §6.2, §6.4)."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime
from enum import Enum, IntEnum
from typing import Any


class SemanticType(str, Enum):
    BEHAVIOR = "behavior"
    CONTENT = "content"
    IMAGE = "image"
    STATISTICS = "statistics"
    RELATION = "relation"
    PROFILE = "profile"


# Event deltas feed the recurrent memory; observations are recomputed daily and overwrite their slots.
RECURRENT_TYPES = (SemanticType.BEHAVIOR, SemanticType.CONTENT, SemanticType.IMAGE)
OBSERVATION_TYPES = (SemanticType.STATISTICS, SemanticType.RELATION, SemanticType.PROFILE)


class EvidenceKind(str, Enum):
    EVENT_DELTA = "event_delta"
    OBSERVATION = "observation"
    CORRECTION = "correction"


class IdSource(str, Enum):
    UPSTREAM = "upstream"
    SESSIONIZED = "sessionized"


class LabelSource(str, Enum):
    REPORT = "report"
    INTERCEPT = "intercept"
    REVIEW = "review"


class LabelStrength(IntEnum):
    WEAK = 1
    MEDIUM = 2
    STRONG = 3


LABEL_STRENGTH = {
    LabelSource.REPORT: LabelStrength.WEAK,
    LabelSource.INTERCEPT: LabelStrength.MEDIUM,
    LabelSource.REVIEW: LabelStrength.STRONG,
}


@dataclass(frozen=True)
class EvidenceEnvelope:
    evidence_id: str
    user_id: str
    semantic_type: SemanticType
    kind: EvidenceKind
    event_time: datetime
    available_time: datetime
    source_version: str
    locator: str
    request_id: str | None = None
    event_id: str | None = None
    id_source: IdSource = IdSource.UPSTREAM
    encoder_version: str | None = None
    dedup_group: str | None = None
    repeat_features: dict[str, Any] | None = None
    quality_flags: tuple[str, ...] = ()
    missing_reason: str | None = None
    retracted: bool = False
    # Event for BEHAVIOR, TextItem for CONTENT, ImageItem for IMAGE,
    # dict[str, float | None] for STATISTICS, list[list[float]] for RELATION, dict for PROFILE.
    payload: Any = None

    def __post_init__(self) -> None:
        for name in ("event_time", "available_time"):
            if getattr(self, name).tzinfo is None:
                raise ValueError(f"{name} must be timezone-aware")


@dataclass(frozen=True)
class Request:
    request_id: str
    user_id: str
    request_time: datetime
    available_time: datetime
    scene: str
    object_id: str
    result: str
    error_code: str | None = None
    event_id: str | None = None
    event_type_code: str | None = None
    event_name: str | None = None
    text_ids: tuple[str, ...] = ()
    image_ids: tuple[str, ...] = ()


@dataclass(frozen=True)
class Event:
    event_id: str  # event_day_id: an upstream/synthetic event cut at the business day
    user_id: str
    event_type_code: str
    event_name: str
    start_time: datetime
    end_time: datetime
    available_time: datetime
    id_source: IdSource
    requests: tuple[Request, ...]  # kept (truncated) ordered sub-sequence
    stats: dict[str, float] = field(default_factory=dict)  # computed on all requests before truncation


@dataclass(frozen=True)
class TextItem:
    text_id: str
    user_id: str
    raw_text: str
    language: str
    event_time: datetime
    available_time: datetime
    request_id: str | None = None
    event_id: str | None = None
    context: str | None = None
    result: str | None = None


@dataclass(frozen=True)
class ImageItem:
    image_id: str
    user_id: str
    asset_uri: str
    event_time: datetime
    available_time: datetime
    content_hash: str
    phash: int | None = None
    ocr_text: str = ""
    has_qr: bool = False
    has_person: bool = False
    request_id: str | None = None
    event_id: str | None = None
    context: str | None = None
    result: str | None = None


@dataclass(frozen=True)
class Label:
    user_id: str
    day: date
    policy_version: str
    source: LabelSource
    value: int
    label_time: datetime
    maturity_time: datetime
    review_case_id: str | None = None
    intervention_model_version: str | None = None
    appeal_status: str | None = None
    censor_flag: bool = False
    risk_type: str | None = None  # auxiliary heads only after the strong-label audit passes
    severity: int | None = None

    @property
    def strength(self) -> LabelStrength:
        return LABEL_STRENGTH[self.source]


@dataclass
class DayPacket:
    user_id: str
    day: date
    cutoff: datetime
    events: list[EvidenceEnvelope] = field(default_factory=list)
    texts: list[EvidenceEnvelope] = field(default_factory=list)
    images: list[EvidenceEnvelope] = field(default_factory=list)
    observations: dict[SemanticType, EvidenceEnvelope] = field(default_factory=dict)
