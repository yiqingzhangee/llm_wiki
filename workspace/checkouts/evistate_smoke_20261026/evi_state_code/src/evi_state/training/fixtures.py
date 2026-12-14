"""Deterministic fixture data for contract and resource smoke tests."""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta

import torch

from .batching import SequenceBatch, collate_samples
from .contracts import DailyLabel, EvidenceRecord, TrainingSample
from .dataset import build_day_bundle


def _record(
    user_id: str,
    modality: str,
    day_index: int,
    available_time: int,
    values: tuple[float, ...],
) -> EvidenceRecord:
    evidence_id = f"{user_id}-{modality}-{day_index}"
    return EvidenceRecord(
        evidence_id=evidence_id,
        locator=f"fixture://{modality}/{user_id}/{day_index}",
        values=values,
        available_time=available_time,
        source_version="fixture-v1",
        origin=modality,
    )


def _sample(user_index: int, sequence_length: int, burn_in_days: int) -> TrainingSample:
    user_id = f"fixture-user-{user_index}"
    first_day = date(2026, 9, 22)
    first_cutoff = int(
        datetime(2026, 9, 22, 23, 59, 59, tzinfo=UTC).timestamp()
    )
    days = []
    labels = []
    for day_index in range(sequence_length):
        day = first_day + timedelta(days=day_index)
        cutoff = first_cutoff + day_index * 86_400
        scale = float(user_index + day_index + 1)
        modality_records = {
            "behavior": (
                _record(
                    user_id,
                    "behavior",
                    day_index,
                    cutoff - 60,
                    (scale, scale % 3, 1.0),
                ),
                _record(
                    user_id,
                    "behavior-extra",
                    day_index,
                    cutoff - 30,
                    (scale + 1.0, scale % 2, 2.0),
                ),
            ),
            "statistics": (
                _record(
                    user_id,
                    "statistics",
                    day_index,
                    cutoff - 20,
                    (scale, scale / 2.0, float(user_index), 1.0),
                ),
            ),
            "content_text": (
                _record(
                    user_id,
                    "content-text",
                    day_index,
                    cutoff - 15,
                    tuple(scale + offset for offset in range(8)),
                ),
            ),
            "content_image": (
                _record(
                    user_id,
                    "content-image",
                    day_index,
                    cutoff - 10,
                    tuple(scale - offset / 10.0 for offset in range(8)),
                ),
            ),
        }
        days.append(
            build_day_bundle(
                date=day.strftime("%Y%m%d"),
                cutoff_time=cutoff,
                modality_records=modality_records,
            )
        )
        labels.append(
            DailyLabel(
                risk_target=float((user_index + day_index) % 2),
                target_mask=day_index >= burn_in_days,
            )
        )
    return TrainingSample(
        user_id=user_id,
        business_type="COMMENT" if user_index % 2 == 0 else "FEED",
        days=tuple(days),
        labels=tuple(labels),
        burn_in_days=burn_in_days,
        data_version=f"fixture-{sequence_length}d-v1",
        label_version="fixture-label-v1",
        sample_version="fixture-sample-v1",
    )


def make_fixture_batch(
    *,
    sequence_length: int,
    batch_size: int = 2,
    burn_in_days: int = 7,
    seed: int = 42,
) -> SequenceBatch:
    """Build a deterministic batch for the 7-, 24-, or 30-day contract."""
    if sequence_length not in {7, 24, 30}:
        raise ValueError("fixture sequence_length must be 7, 24, or 30")
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    samples = [
        _sample(user_index, sequence_length, burn_in_days)
        for user_index in range(batch_size)
    ]
    generator = torch.Generator().manual_seed(seed)
    policy_tokens = torch.randn(
        batch_size, sequence_length, 3, 8, generator=generator
    )
    policy_mask = torch.ones(
        batch_size, sequence_length, 3, dtype=torch.bool
    )
    return collate_samples(
        samples,
        policy_tokens=policy_tokens,
        policy_mask=policy_mask,
    )


__all__ = ["make_fixture_batch"]
