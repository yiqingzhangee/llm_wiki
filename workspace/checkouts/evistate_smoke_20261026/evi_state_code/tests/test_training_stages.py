"""Parameter-update and information-flow contracts for two-stage training."""

from __future__ import annotations

import copy
import io
from dataclasses import replace

import pytest
import torch

from evi_state.training.fixtures import make_fixture_batch
from evi_state.training.model import EviStateModel
from evi_state.training.trainer import Trainer


def _setup():
    torch.manual_seed(12)
    batch = make_fixture_batch(sequence_length=7, burn_in_days=6, seed=12)
    model = EviStateModel(
        modality_dims={name: value.shape[-1] for name, value in batch.modality_tokens.items()},
        policy_dim=8,
        hidden_dim=8,
        heads=2,
        mode="p",
    )
    return batch, model


def _parameters(model):
    return {name: value.detach().clone() for name, value in model.named_parameters()}


def _changed(model, before):
    return {
        name for name, value in model.named_parameters()
        if not torch.equal(before[name], value)
    }


def _forbidden_forward(module, inputs):
    raise AssertionError("this branch must not run in this stage")


def test_pretraining_is_independent_of_policy_and_review_labels() -> None:
    batch, first = _setup()
    second = copy.deepcopy(first)
    changed = replace(
        batch,
        policy_tokens=torch.full_like(batch.policy_tokens, float("nan")),
        targets=torch.full_like(batch.targets, float("nan")),
        label_mask=torch.ones_like(batch.label_mask),
    )
    before = _parameters(first)
    first.detector.register_forward_pre_hook(_forbidden_forward)
    second.detector.register_forward_pre_hook(_forbidden_forward)
    result = Trainer(first, learning_rate=1e-3, stage="pretrain").train_step(batch)
    other = Trainer(second, learning_rate=1e-3, stage="pretrain").train_step(changed)

    assert result["risk_loss"] == 0.0
    assert result["future_loss"] > 0.0
    assert result == other
    assert _changed(first, before)
    assert not any(
        name.startswith(("detector.", "statistics_encoder.", "future_target_artifact."))
        for name in _changed(first, before)
    )
    assert any(name.startswith("state_updater.") for name in _changed(first, before))
    for name, value in first.named_parameters():
        assert torch.equal(value, dict(second.named_parameters())[name])


def test_policy_stage_freezes_pretrained_state_and_uses_only_detector() -> None:
    batch, model = _setup()
    Trainer(model, learning_rate=1e-3, stage="pretrain").train_step(batch)
    before = _parameters(model)
    model.eval()
    with torch.no_grad():
        state_before = model(batch).state.clone()
    assert any(p.grad is not None for p in model.state_updater.parameters())
    trainer = Trainer(model, learning_rate=1e-3, stage="policy")
    model.future_target_artifact.register_forward_pre_hook(_forbidden_forward)
    model.future_heads["behavior"].register_forward_pre_hook(_forbidden_forward)
    result = trainer.train_step(batch)

    assert result["risk_loss"] > 0.0
    assert result["future_loss"] == 0.0
    assert result["gradient_norm"] > 0.0
    changed = _changed(model, before)
    assert changed and all(name.startswith("detector.") for name in changed)
    assert any(name.startswith("detector.policy_projection.") for name in changed)
    for name, parameter in model.named_parameters():
        if not name.startswith("detector."):
            assert not parameter.requires_grad
            assert parameter.grad is None
    assert not model.behavior_encoder.training
    assert not model.statistics_encoder.training
    assert not model.state_updater.training
    assert not model.projectors.training
    with torch.no_grad():
        first = model(batch, stage="policy")
        second = model(
            replace(batch, policy_tokens=batch.policy_tokens + 10.0), stage="policy"
        )
    assert torch.equal(first.state, state_before)
    assert torch.equal(first.state, second.state)
    assert not torch.allclose(first.risk_logit, second.risk_logit)


def test_policy_stage_loads_stage_a_weights_from_checkpoint() -> None:
    batch, pretrained = _setup()
    Trainer(pretrained, learning_rate=1e-3, stage="pretrain").train_step(batch)
    checkpoint = io.BytesIO()
    torch.save(pretrained.state_dict(), checkpoint)
    checkpoint.seek(0)
    _, restored = _setup()
    restored.load_state_dict(torch.load(checkpoint, weights_only=True))
    before = _parameters(restored)
    Trainer(restored, learning_rate=1e-3, stage="policy").train_step(batch)

    changed = _changed(restored, before)
    assert changed and all(name.startswith("detector.") for name in changed)


@pytest.mark.parametrize("stage", ["pretrain", "policy"])
def test_missing_stage_targets_do_not_update_any_parameters(stage: str) -> None:
    batch, model = _setup()
    if stage == "policy":
        batch = replace(batch, label_mask=torch.zeros_like(batch.label_mask))
    else:
        batch = replace(
            batch,
            modality_masks={
                name: torch.zeros_like(mask) for name, mask in batch.modality_masks.items()
            },
        )
    before = _parameters(model)
    result = Trainer(model, learning_rate=1e-3, stage=stage).train_step(batch)

    assert result["total_loss"] == 0.0
    assert result["gradient_norm"] == 0.0
    assert result["finite"]
    assert not _changed(model, before)


def test_joint_training_requires_explicit_mode_and_keeps_both_losses() -> None:
    batch, model = _setup()
    before = _parameters(model)
    result = Trainer(model, learning_rate=1e-3, stage="joint").train_step(batch)

    assert result["risk_loss"] > 0.0 and result["future_loss"] > 0.0
    changed = _changed(model, before)
    assert any(name.startswith("detector.") for name in changed)
    assert any(name.startswith("state_updater.") for name in changed)


def test_default_training_stage_does_not_train_review_detector() -> None:
    batch, model = _setup()
    before = _parameters(model)
    result = Trainer(model, learning_rate=1e-3).train_step(batch)

    assert result["risk_loss"] == 0.0
    assert not any(name.startswith("detector.") for name in _changed(model, before))


def test_invalid_stage_is_rejected_before_parameter_changes() -> None:
    _, model = _setup()
    before = _parameters(model)
    with pytest.raises(ValueError, match="stage"):
        Trainer(model, learning_rate=1e-3, stage="unknown")
    assert not _changed(model, before)


def test_policy_stage_keeps_frozen_modules_in_eval_after_model_train() -> None:
    batch, model = _setup()
    Trainer(model, learning_rate=1e-3, stage="pretrain").train_step(batch)
    Trainer(model, learning_rate=1e-3, stage="policy")
    assert not model.behavior_encoder.training
    with torch.no_grad():
        before = model(batch, stage="policy")
        model.train()
        after = model(batch, stage="policy")
    assert model.detector.training
    assert not model.behavior_encoder.training
    assert not model.statistics_encoder.training
    assert not model.projectors.training
    assert not model.state_updater.training
    assert torch.equal(before.state, after.state)


@pytest.mark.parametrize("stage", ["pretrain", "policy", "joint"])
def test_disabled_objectives_skip_forward_even_with_nonfinite_inputs(stage: str) -> None:
    batch, model = _setup()
    batch = replace(
        batch,
        modality_tokens={
            name: torch.full_like(value, float("nan"))
            for name, value in batch.modality_tokens.items()
        },
        targets=torch.full_like(batch.targets, float("nan")),
        policy_tokens=torch.full_like(batch.policy_tokens, float("nan")),
    )
    model.register_forward_pre_hook(_forbidden_forward)
    before = _parameters(model)
    result = Trainer(
        model, learning_rate=1e-3, stage=stage, risk_weight=0.0, future_weight=0.0
    ).train_step(batch)

    assert result["total_loss"] == 0.0 and result["finite"]
    assert not _changed(model, before)


def test_missing_policy_labels_skip_detector_with_invalid_policy_input() -> None:
    batch, model = _setup()
    batch = replace(
        batch,
        label_mask=torch.zeros_like(batch.label_mask),
        policy_tokens=torch.full_like(batch.policy_tokens, float("nan")),
    )
    model.detector.register_forward_pre_hook(_forbidden_forward)
    result = Trainer(model, learning_rate=1e-3, stage="policy").train_step(batch)

    assert result["total_loss"] == 0.0 and result["finite"]


def test_joint_future_only_skips_disabled_detector_branch() -> None:
    batch, model = _setup()
    model.detector.register_forward_pre_hook(_forbidden_forward)
    result = Trainer(
        model, learning_rate=1e-3, stage="joint", risk_weight=0.0
    ).train_step(batch)

    assert result["risk_loss"] == 0.0 and result["future_loss"] > 0.0
