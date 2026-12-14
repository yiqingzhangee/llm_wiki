"""Four-slot state model and loss contracts."""

from __future__ import annotations

from dataclasses import replace

import pytest
import torch

from evi_state.training.batching import SequenceBatch, collate_samples
from evi_state.training.contracts import DailyLabel, EvidenceRecord, TrainingSample
from evi_state.training.dataset import build_day_bundle
from evi_state.training.losses import risk_loss
from evi_state.training.model import SLOT_NAMES, EviStateModel

BASE_TIME = 1_798_761_600


def _record(modality: str, day: int, values: tuple[float, ...]) -> EvidenceRecord:
    return EvidenceRecord(
        evidence_id=f"{modality}-{day}",
        locator=f"hive://fixture/{modality}/{day}",
        values=values,
        available_time=BASE_TIME + day * 86_400,
        source_version="fixture-v1",
    )


def _batch(days: int = 5) -> SequenceBatch:
    bundles = []
    for day in range(days):
        cutoff = BASE_TIME + day * 86_400
        bundles.append(
            build_day_bundle(
                date=f"202701{day + 1:02d}",
                cutoff_time=cutoff,
                modality_records={
                    "behavior": (_record("behavior", day, (day, 1.0, 0.5)),),
                    "statistics": (_record("statistics", day, (day, 2.0)),),
                    "content_text": (_record("content", day, (day, 1.0, 2.0, 3.0)),),
                    "content_image": (_record("image", day, (day, 2.0, 3.0, 4.0)),),
                },
            )
        )
    sample = TrainingSample(
        user_id="u1",
        business_type="COMMENT",
        days=tuple(bundles),
        labels=tuple(DailyLabel(float(day % 2), True) for day in range(days)),
        burn_in_days=2,
        data_version="data-v1",
        label_version="label-v1",
        sample_version="sample-v1",
    )
    generator = torch.Generator().manual_seed(5)
    return collate_samples(
        [sample],
        policy_tokens=torch.randn(1, days, 2, 4, generator=generator),
        policy_mask=torch.ones(1, days, 2, dtype=torch.bool),
    )


def _model(batch: SequenceBatch, mode: str = "p") -> EviStateModel:
    torch.manual_seed(0)
    return EviStateModel(
        modality_dims={
            name: tokens.shape[-1] for name, tokens in batch.modality_tokens.items()
        },
        policy_dim=batch.policy_tokens.shape[-1],
        hidden_dim=8,
        heads=2,
        mode=mode,
    )


def test_model_uses_exact_four_slot_order() -> None:
    batch = _batch()
    output = _model(batch)(batch)

    assert SLOT_NAMES == (
        "behavior",
        "statistics",
        "content",
        "image",
    )
    assert output.state.shape == (1, 5, 4, 8)


def test_policy_changes_detector_output_not_state() -> None:
    batch = _batch()
    model = _model(batch).eval()
    changed_policy = replace(batch, policy_tokens=batch.policy_tokens + 10.0)

    with torch.no_grad():
        original = model(batch)
        changed = model(changed_policy)

    assert torch.equal(original.state, changed.state)
    assert not torch.allclose(original.risk_logit, changed.risk_logit)


@pytest.mark.parametrize("mode", ["p", "c2"])
def test_future_inputs_do_not_change_past_outputs(mode: str) -> None:
    batch = _batch()
    model = _model(batch, mode).eval()
    changed_tokens = {
        name: tokens.clone() for name, tokens in batch.modality_tokens.items()
    }
    for tokens in changed_tokens.values():
        tokens[:, 3:] += 100.0
    changed = replace(batch, modality_tokens=changed_tokens)

    with torch.no_grad():
        before = model(batch)
        after = model(changed)

    assert torch.allclose(before.state[:, :3], after.state[:, :3])
    assert torch.allclose(before.risk_logit[:, :3], after.risk_logit[:, :3])


def test_empty_event_day_has_zero_recurrent_update_gate() -> None:
    batch = _batch()
    masks = {name: value.clone() for name, value in batch.modality_masks.items()}
    for modality in ("behavior", "content_text", "content_image"):
        masks[modality][:, 2] = False
    output = _model(batch)(replace(batch, modality_masks=masks))

    recurrent_indices = [SLOT_NAMES.index(name) for name in ("behavior", "content", "image")]
    assert torch.count_nonzero(output.update_gates[:, 2, recurrent_indices]) == 0


def test_burn_in_days_have_zero_risk_weight() -> None:
    logits = torch.tensor([[0.5, -0.5]])
    targets = torch.tensor([[1.0, 0.0]])
    labels = torch.tensor([[True, False]])
    burn_in = torch.tensor([[True, False]])

    loss = risk_loss(logits, targets, labels, burn_in)

    assert loss.item() == 0.0


def test_future_target_artifact_is_frozen_and_stable_across_updates() -> None:
    batch = _batch()
    model = _model(batch)
    target_parameters = [
        parameter
        for name, parameter in model.named_parameters()
        if name.startswith("future_target_artifact.")
    ]
    assert target_parameters
    assert all(not parameter.requires_grad for parameter in target_parameters)

    before = model(batch)
    optimizer = torch.optim.AdamW(
        (parameter for parameter in model.parameters() if parameter.requires_grad),
        lr=1e-2,
    )
    optimizer.zero_grad()
    before.risk_logit.sum().backward()
    optimizer.step()
    after = model(batch)

    assert before.future_target_version == "fixture-target-v1"
    for slot_name in ("behavior", "content", "image"):
        assert torch.equal(
            before.future_targets[slot_name],
            after.future_targets[slot_name],
        )
