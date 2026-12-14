"""Point-in-time filtering and daily modality routing."""

from __future__ import annotations

from collections.abc import Iterable, Mapping

from .contracts import MODALITIES, EvidenceRecord, ModalityInput, UserDayBundle

_RECURRENT_MODALITIES = frozenset(
    {"behavior", "content_text", "content_image"}
)


def latest_records(
    records: Iterable[EvidenceRecord],
    cutoff_time: int,
) -> tuple[EvidenceRecord, ...]:
    """Select each stable evidence ID's latest version, including tombstones."""
    latest: dict[str, EvidenceRecord] = {}
    for record in records:
        if record.available_time > cutoff_time:
            continue
        previous = latest.get(record.evidence_id)
        order = (record.record_version, record.available_time, record.locator)
        if previous is None or order > (
            previous.record_version,
            previous.available_time,
            previous.locator,
        ):
            latest[record.evidence_id] = record
    return tuple(record for _, record in sorted(latest.items()))


def visible_records(
    records: Iterable[EvidenceRecord],
    cutoff_time: int,
) -> tuple[EvidenceRecord, ...]:
    """Select each stable evidence ID's latest visible active version."""
    return tuple(
        record
        for record in latest_records(records, cutoff_time)
        if record.record_status == "active"
    )


def prefix_delta(
    previous: Iterable[EvidenceRecord],
    current: Iterable[EvidenceRecord],
) -> tuple[EvidenceRecord, ...]:
    """Return newly visible IDs and appended correction/retraction versions."""
    previous_versions = {
        record.evidence_id: record.record_version for record in previous
    }
    return tuple(
        sorted(
            (
                record
                for record in current
                if previous_versions.get(record.evidence_id) != record.record_version
            ),
            key=lambda record: (
                record.available_time,
                record.evidence_id,
                record.record_version,
            ),
        )
    )


def _validate_current_modalities(
    modality_records: Mapping[str, Iterable[EvidenceRecord]],
) -> None:
    for records in modality_records.values():
        if any(record.origin.startswith("profile") for record in records):
            raise ValueError(
                "Profile evidence is outside the current four-modality contract"
            )


def _assemble_day(
    *,
    date: str,
    cutoff_time: int,
    selected_records: Mapping[str, tuple[EvidenceRecord, ...]],
) -> UserDayBundle:
    modalities = {
        name: (
            ModalityInput(records=selected_records[name])
            if selected_records[name]
            else ModalityInput(records=(), missing_reason="no_visible_evidence")
        )
        for name in MODALITIES
    }
    return UserDayBundle(date=date, cutoff_time=cutoff_time, modalities=modalities)


def build_day_bundle(
    *,
    date: str,
    cutoff_time: int,
    modality_records: Mapping[str, Iterable[EvidenceRecord]],
    profile_records: Iterable[EvidenceRecord] = (),
) -> UserDayBundle:
    """Filter one day under the current four-modality contract."""
    unknown = set(modality_records) - set(MODALITIES)
    if unknown:
        raise ValueError(f"unknown modalities: {sorted(unknown)}")
    _validate_current_modalities(modality_records)
    profile_records = tuple(profile_records)
    if profile_records:
        raise ValueError(
            "Profile evidence is outside the current four-modality contract"
        )

    routed = {name: tuple(modality_records.get(name, ())) for name in MODALITIES}
    selected = {
        name: visible_records(routed[name], cutoff_time) for name in MODALITIES
    }
    return _assemble_day(
        date=date,
        cutoff_time=cutoff_time,
        selected_records=selected,
    )


def build_sequence_bundles(
    *,
    dates: tuple[str, ...],
    cutoff_times: tuple[int, ...],
    daily_modality_records: tuple[
        Mapping[str, Iterable[EvidenceRecord]], ...
    ],
    daily_profile_records: tuple[Iterable[EvidenceRecord], ...] | None = None,
) -> tuple[UserDayBundle, ...]:
    """Convert rolling daily prefixes into event deltas and observations."""
    sequence_length = len(dates)
    if len(cutoff_times) != sequence_length or len(daily_modality_records) != sequence_length:
        raise ValueError("dates, cutoffs, and daily records must have equal lengths")
    if daily_profile_records is None:
        daily_profile_records = tuple(() for _ in range(sequence_length))
    if len(daily_profile_records) != sequence_length:
        raise ValueError("daily profile records must match sequence length")
    if any(tuple(records) for records in daily_profile_records):
        raise ValueError(
            "Profile evidence is outside the current four-modality contract"
        )

    previous_prefixes: dict[str, tuple[EvidenceRecord, ...]] = {
        name: () for name in _RECURRENT_MODALITIES
    }
    bundles = []
    for date, cutoff_time, raw_modalities, profile_records in zip(
        dates,
        cutoff_times,
        daily_modality_records,
        daily_profile_records,
        strict=True,
    ):
        unknown = set(raw_modalities) - set(MODALITIES)
        if unknown:
            raise ValueError(f"unknown modalities: {sorted(unknown)}")
        _validate_current_modalities(raw_modalities)
        selected: dict[str, tuple[EvidenceRecord, ...]] = {}
        for modality_name in MODALITIES:
            records = tuple(raw_modalities.get(modality_name, ()))
            if modality_name in _RECURRENT_MODALITIES:
                current_prefix = latest_records(records, cutoff_time)
                selected[modality_name] = prefix_delta(
                    previous_prefixes[modality_name],
                    current_prefix,
                )
                previous_prefixes[modality_name] = current_prefix
            else:
                selected[modality_name] = visible_records(records, cutoff_time)
        bundles.append(
            _assemble_day(
                date=date,
                cutoff_time=cutoff_time,
                selected_records=selected,
            )
        )
    return tuple(bundles)


__all__ = [
    "build_day_bundle",
    "build_sequence_bundles",
    "latest_records",
    "prefix_delta",
    "visible_records",
]
