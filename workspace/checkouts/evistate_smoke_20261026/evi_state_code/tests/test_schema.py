"""Tests for immutable evidence contracts."""

from dataclasses import FrozenInstanceError
from datetime import UTC, datetime

import pytest

from evi_state.schema import EvidenceEnvelope, EvidenceKind


def test_evidence_is_immutable_and_time_bounded() -> None:
    """Evidence must remain stable and respect availability time."""
    evidence = EvidenceEnvelope(
        evidence_id="e-1",
        user_id="u-1",
        kind=EvidenceKind.TEXT,
        event_time=datetime(2026, 1, 1, tzinfo=UTC),
        available_time=datetime(2026, 1, 2, tzinfo=UTC),
        source_version="v1",
        locator="text://e-1",
    )

    assert not evidence.is_available_at(datetime(2026, 1, 1, tzinfo=UTC))
    assert evidence.is_available_at(datetime(2026, 1, 2, tzinfo=UTC))
    with pytest.raises(FrozenInstanceError):
        evidence.user_id = "u-2"  # type: ignore[misc]


def test_evidence_rejects_naive_timestamps() -> None:
    """Naive time values would make cutoff filtering ambiguous."""
    with pytest.raises(ValueError, match="timezone-aware"):
        EvidenceEnvelope(
            evidence_id="e-1",
            user_id="u-1",
            kind=EvidenceKind.TEXT,
            event_time=datetime(2026, 1, 1),
            available_time=datetime(2026, 1, 1),
            source_version="v1",
            locator="text://e-1",
        )
