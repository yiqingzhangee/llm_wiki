"""Batching and modality-component contracts."""

from __future__ import annotations

import pytest
import torch

from evi_state.training.batching import collate_samples
from evi_state.training.contracts import (
    DailyLabel,
    EvidenceRecord,
    TrainingSample,
)
from evi_state.training.dataset import build_day_bundle
from evi_state.training.encoders import (
    BehaviorEncoder,
    ImageFrameSetPool,
    StatisticsEncoder,
)

BASE_TIME = 1_798_761_600


def _record(evidence_id: str, values: tuple[float, ...]) -> EvidenceRecord:
    return EvidenceRecord(
        evidence_id=evidence_id,
        locator=f"hive://fixture/{evidence_id}",
        values=values,
        available_time=BASE_TIME,
        source_version="fixture-v1",
    )


def _sample(user_id: str, behavior_count: int) -> TrainingSample:
    behavior = tuple(
        _record(f"{user_id}-b-{index}", (float(index), 1.0, 0.5))
        for index in range(behavior_count)
    )
    day = build_day_bundle(
        date="20270101",
        cutoff_time=BASE_TIME,
        modality_records={"behavior": behavior},
    )
    return TrainingSample(
        user_id=user_id,
        business_type="COMMENT",
        days=(day,),
        labels=(DailyLabel(1.0, True),),
        burn_in_days=0,
        data_version="data-v1",
        label_version="label-v1",
        sample_version="sample-v1",
    )


def test_collate_preserves_masks_and_trace_metadata() -> None:
    policy_tokens = torch.ones(2, 1, 3, 4)
    policy_mask = torch.ones(2, 1, 3, dtype=torch.bool)

    batch = collate_samples(
        [_sample("u1", 2), _sample("u2", 1)],
        policy_tokens=policy_tokens,
        policy_mask=policy_mask,
    )

    assert batch.modality_tokens["behavior"].shape == (2, 1, 2, 3)
    assert batch.modality_masks["behavior"].tolist() == [[[True, True]], [[True, False]]]
    assert batch.evidence_ids["behavior"][1][0] == ("u2-b-0", None)
    assert batch.locators["behavior"][0][0][0] == "hive://fixture/u1-b-0"
    assert batch.available_times["behavior"][0, 0].tolist() == [
        BASE_TIME,
        BASE_TIME,
    ]


def test_collate_uses_image_for_visual_evidence_without_video_modality() -> None:
    batch = collate_samples(
        [_sample("u1", 1)],
        policy_tokens=torch.ones(1, 1, 1, 4),
        policy_mask=torch.ones(1, 1, 1, dtype=torch.bool),
    )

    assert set(batch.modality_tokens) == {
        "behavior",
        "statistics",
        "content_text",
        "content_image",
    }
    assert "video" not in batch.modality_masks
    assert batch.missing_reasons["content_image"] == (("no_visible_evidence",),)


def test_behavior_encoder_shape_and_mask() -> None:
    encoder = BehaviorEncoder(input_dim=3, hidden_dim=8, heads=2)
    values = torch.tensor([[[1.0, 0.0, 2.0], [9.0, 9.0, 9.0]]])
    mask = torch.tensor([[True, False]])

    output = encoder(values, mask)

    assert output.tokens.shape == (1, 2, 8)
    assert output.pooled.shape == (1, 8)
    assert torch.equal(output.valid_mask, mask)
    assert torch.count_nonzero(output.tokens[:, 1]) == 0


def test_behavior_encoder_pooled_output_depends_on_event_order() -> None:
    torch.manual_seed(3)
    encoder = BehaviorEncoder(input_dim=3, hidden_dim=8, heads=2).eval()
    values = torch.tensor([[[1.0, 0.0, 2.0], [9.0, 3.0, 4.0]]])
    mask = torch.tensor([[True, True]])

    forward = encoder(values, mask).pooled
    reversed_order = encoder(values.flip(1), mask).pooled

    assert not torch.allclose(forward, reversed_order)


def test_statistics_encoder_shape_and_missing_fields() -> None:
    encoder = StatisticsEncoder(input_dim=2, hidden_dim=8, heads=2)
    values = torch.tensor([[[3.0, 1.0], [0.0, 0.0]]])
    mask = torch.tensor([[True, False]])

    output = encoder(values, mask)

    assert output.tokens.shape == (1, 2, 8)
    assert torch.isfinite(output.pooled).all()
    assert torch.count_nonzero(output.tokens[:, 1]) == 0


def test_image_frame_pool_is_frame_order_invariant() -> None:
    pool = ImageFrameSetPool()
    frames = torch.tensor(
        [[[[1.0, 0.0], [0.0, 2.0], [3.0, 3.0]]]]
    )
    mask = torch.tensor([[[True, True, False]]])

    forward = pool(frames, mask)
    reversed_order = pool(frames.flip(2), mask.flip(2))

    assert torch.equal(forward, torch.tensor([[[0.5, 1.0]]]))
    assert torch.equal(forward, reversed_order)


def test_image_frame_pool_requires_exactly_three_frames() -> None:
    pool = ImageFrameSetPool()

    with pytest.raises(ValueError, match="exactly three frame images"):
        pool(
            torch.ones(1, 1, 2, 4),
            torch.ones(1, 1, 2, dtype=torch.bool),
        )
