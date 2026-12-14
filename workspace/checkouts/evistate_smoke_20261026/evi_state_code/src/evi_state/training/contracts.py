"""Immutable contracts between point-in-time data building and training."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

MODALITIES = (
    "behavior",
    "statistics",
    "content_text",
    "content_image",
)

_MAX_UNIX_SECONDS = 4_102_444_800  # 2100-01-01T00:00:00Z


@dataclass(frozen=True)
class EvidenceRecord:
    """One stable, traceable feature record visible at a Unix-second cutoff."""

    evidence_id: str
    locator: str
    values: tuple[float, ...]
    available_time: int
    source_version: str
    record_version: int = 1
    record_status: str = "active"
    origin: str = ""

    def __post_init__(self) -> None:
        if not self.evidence_id or not self.locator or not self.source_version:
            raise ValueError("evidence_id, locator, and source_version are required")
        if not 0 <= self.available_time <= _MAX_UNIX_SECONDS:
            raise ValueError("available_time must be UTC Unix seconds")
        if self.record_version < 1:
            raise ValueError("record_version must be positive")
        if self.record_status not in {"active", "retracted"}:
            raise ValueError("record_status must be active or retracted")
        if not self.values:
            raise ValueError("evidence values cannot be empty")


@dataclass(frozen=True)
class ModalityInput:
    """Records for one modality and day, or an explicit missing state."""

    records: tuple[EvidenceRecord, ...]
    missing_reason: str | None = None

    def __post_init__(self) -> None:
        if not self.records and not self.missing_reason:
            raise ValueError("empty modality input requires missing_reason")
        if self.records and self.missing_reason:
            raise ValueError("present records cannot also have missing_reason")


@dataclass(frozen=True)
class UserDayBundle:
    """All model inputs visible at one daily cutoff."""

    date: str
    cutoff_time: int
    modalities: Mapping[str, ModalityInput]

    def __post_init__(self) -> None:
        if len(self.date) != 8 or not self.date.isdigit():
            raise ValueError("date must use YYYYMMDD")
        if not 0 <= self.cutoff_time <= _MAX_UNIX_SECONDS:
            raise ValueError("cutoff_time must be UTC Unix seconds")
        if set(self.modalities) != set(MODALITIES):
            raise ValueError(f"modalities must be exactly {MODALITIES}")
        if any(
            record.available_time > self.cutoff_time
            for modality in self.modalities.values()
            for record in modality.records
        ):
            raise ValueError("day bundle contains evidence after its cutoff")


@dataclass(frozen=True)
class DailyLabel:
    """Daily supervision after time, maturity, appeal, and mapping gates."""

    risk_target: float
    target_mask: bool
    label_strength: str | None = None
    label_sources: tuple[str, ...] = ()
    label_path_ids: tuple[str, ...] = ()
    label_available_times: tuple[int, ...] = ()
    policy_version: str | None = None
    mapping_version: str | None = None
    conflict_flag: bool = False
    missing_reason: str | None = None

    def __post_init__(self) -> None:
        if not 0.0 <= self.risk_target <= 1.0:
            raise ValueError("risk_target must be in [0, 1]")
        if self.target_mask and self.missing_reason:
            raise ValueError("supervised label cannot have missing_reason")
        if self.conflict_flag and self.target_mask:
            raise ValueError("conflicting label cannot be supervised")


@dataclass(frozen=True)
class TrainingSample:
    """A configurable-length user sequence that always starts before burn-in."""

    user_id: str
    business_type: str
    days: tuple[UserDayBundle, ...]
    labels: tuple[DailyLabel, ...]
    burn_in_days: int
    data_version: str
    label_version: str
    sample_version: str

    def __post_init__(self) -> None:
        if not self.user_id:
            raise ValueError("user_id is required")
        if self.business_type not in {"COMMENT", "FEED"}:
            raise ValueError("business_type must be COMMENT or FEED")
        if not self.days or len(self.days) != len(self.labels):
            raise ValueError("days and labels must have the same sequence length")
        if not 0 <= self.burn_in_days < len(self.days):
            raise ValueError("burn_in_days must be shorter than the sequence")
        if not all((self.data_version, self.label_version, self.sample_version)):
            raise ValueError("data, label, and sample versions are required")

    @property
    def sequence_length(self) -> int:
        """Return T without imposing a 24- or 30-day model constant."""
        return len(self.days)

    @property
    def supervision_mask(self) -> tuple[bool, ...]:
        """Return the structural post-burn-in mask, before label availability."""
        return tuple(index >= self.burn_in_days for index in range(self.sequence_length))


__all__ = [
    "MODALITIES",
    "DailyLabel",
    "EvidenceRecord",
    "ModalityInput",
    "TrainingSample",
    "UserDayBundle",
]
