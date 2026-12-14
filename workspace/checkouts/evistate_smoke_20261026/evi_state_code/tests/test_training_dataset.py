"""Training-sample contracts and point-in-time dataset construction."""

from __future__ import annotations

from dataclasses import replace

import pytest

from evi_state.training.contracts import (
    DailyLabel,
    EvidenceRecord,
    ModalityInput,
    TrainingSample,
    UserDayBundle,
)
from evi_state.training.dataset import (
    build_day_bundle,
    build_sequence_bundles,
    prefix_delta,
    visible_records,
)

BASE_TIME = 1_798_761_600  # 2027-01-01T00:00:00Z


def _record(
    evidence_id: str,
    *,
    available_time: int = BASE_TIME,
    record_version: int = 1,
    origin: str = "behavior",
) -> EvidenceRecord:
    return EvidenceRecord(
        evidence_id=evidence_id,
        locator=f"hive://table/date=20270101/{evidence_id}",
        values=(1.0, 2.0),
        available_time=available_time,
        source_version="fixture-v1",
        record_version=record_version,
        origin=origin,
    )


def _day(day_index: int) -> UserDayBundle:
    cutoff = BASE_TIME + day_index * 86_400
    return build_day_bundle(
        date=f"202701{day_index + 1:02d}",
        cutoff_time=cutoff,
        modality_records={"behavior": (_record(f"b-{day_index}", available_time=cutoff),)},
    )


@pytest.mark.parametrize("sequence_length", [7, 30])
def test_training_sample_accepts_current_and_formal_windows(
    sequence_length: int,
) -> None:
    days = tuple(_day(index) for index in range(sequence_length))
    labels = tuple(DailyLabel(0.0, False) for _ in days)

    sample = TrainingSample(
        user_id="user-1",
        business_type="COMMENT",
        days=days,
        labels=labels,
        burn_in_days=6 if sequence_length == 7 else 7,
        data_version="data-v1",
        label_version="label-v1",
        sample_version="sample-v1",
    )

    assert sample.sequence_length == sequence_length
    assert sum(sample.supervision_mask) == (1 if sequence_length == 7 else 23)


def test_training_sample_rejects_inconsistent_lengths() -> None:
    with pytest.raises(ValueError, match="same sequence length"):
        TrainingSample(
            user_id="user-1",
            business_type="FEED",
            days=tuple(_day(index) for index in range(24)),
            labels=tuple(DailyLabel(0.0, False) for _ in range(23)),
            burn_in_days=7,
            data_version="data-v1",
            label_version="label-v1",
            sample_version="sample-v1",
        )


def test_visible_records_respect_cutoff_and_versions() -> None:
    original = _record("event-1", available_time=BASE_TIME, record_version=1)
    correction = replace(original, available_time=BASE_TIME + 20, record_version=2)
    future = _record("event-2", available_time=BASE_TIME + 60)

    visible = visible_records((future, correction, original), cutoff_time=BASE_TIME + 30)

    assert visible == (correction,)


def test_prefix_delta_emits_new_versions_without_overwriting_history() -> None:
    original = _record("event-1", record_version=1)
    correction = replace(original, record_version=2)
    new_event = _record("event-2")

    delta = prefix_delta(previous=(original,), current=(correction, new_event))

    assert [(record.evidence_id, record.record_version) for record in delta] == [
        ("event-1", 2),
        ("event-2", 1),
    ]
    assert original.record_version == 1


def test_sequence_builder_converts_rolling_prefixes_to_deltas_with_retractions() -> None:
    first = _record("event-1", available_time=BASE_TIME, record_version=1)
    second = _record("event-2", available_time=BASE_TIME + 86_400)
    retraction = replace(
        first,
        available_time=BASE_TIME + 2 * 86_400,
        record_version=2,
        record_status="retracted",
    )

    days = build_sequence_bundles(
        dates=("20270101", "20270102", "20270103"),
        cutoff_times=(
            BASE_TIME,
            BASE_TIME + 86_400,
            BASE_TIME + 2 * 86_400,
        ),
        daily_modality_records=(
            {"behavior": (first,)},
            {"behavior": (first, second)},
            {"behavior": (retraction, second)},
        ),
    )

    assert [record.evidence_id for record in days[0].modalities["behavior"].records] == [
        "event-1"
    ]
    assert [record.evidence_id for record in days[1].modalities["behavior"].records] == [
        "event-2"
    ]
    assert days[2].modalities["behavior"].records == (retraction,)


def test_profile_evidence_is_outside_current_four_modality_contract() -> None:
    profile = _record("profile-1", origin="profile_text")

    with pytest.raises(ValueError, match="outside the current four-modality contract"):
        build_day_bundle(
            date="20270101",
            cutoff_time=BASE_TIME,
            modality_records={},
            profile_records=(profile,),
        )


def test_identity_is_not_a_current_training_modality() -> None:
    with pytest.raises(ValueError, match=r"unknown modalities: \['identity'\]"):
        build_day_bundle(
            date="20270101",
            cutoff_time=BASE_TIME,
            modality_records={"identity": (_record("identity-1"),)},
        )


def test_video_is_not_a_standalone_training_modality() -> None:
    with pytest.raises(ValueError, match=r"unknown modalities: \['video'\]"):
        build_day_bundle(
            date="20270101",
            cutoff_time=BASE_TIME,
            modality_records={
                "video": (_record("video-1", available_time=BASE_TIME),),
            },
        )


def test_profile_provenance_cannot_bypass_current_contract() -> None:
    profile = _record("profile-1", origin="profile_text")

    with pytest.raises(ValueError, match="outside the current four-modality contract"):
        build_day_bundle(
            date="20270101",
            cutoff_time=BASE_TIME,
            modality_records={"behavior": (profile,)},
        )


def test_empty_modality_requires_an_explicit_missing_reason() -> None:
    with pytest.raises(ValueError, match="missing_reason"):
        ModalityInput(records=())


def test_timestamp_contract_rejects_milliseconds() -> None:
    with pytest.raises(ValueError, match="Unix seconds"):
        _record("event-1", available_time=BASE_TIME * 1_000)
