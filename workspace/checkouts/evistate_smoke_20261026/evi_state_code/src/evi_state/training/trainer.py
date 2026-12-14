"""One-batch training loop that always rebuilds state from day one."""

from __future__ import annotations

import math

import torch

from .batching import SequenceBatch
from .losses import future_loss, risk_loss
from .model import EviStateModel


class Trainer:
    """Pretrain representations, freeze them for policy review, or explicitly adapt jointly."""

    def __init__(
        self,
        model: EviStateModel,
        *,
        learning_rate: float,
        stage: str = "pretrain",
        risk_weight: float = 1.0,
        future_weight: float = 1.0,
        gradient_clip: float = 1.0,
        temperature: float = 0.1,
        negative_min_gap_days: int = 7,
    ) -> None:
        if stage not in {"pretrain", "policy", "joint"}:
            raise ValueError("stage must be pretrain, policy, or joint")
        self.model = model
        self.stage = stage
        self.risk_weight = risk_weight
        self.future_weight = future_weight
        self.gradient_clip = gradient_clip
        self.temperature = temperature
        self.negative_min_gap_days = negative_min_gap_days
        # A fresh Trainer marks a stage transition: discard stale gradients and
        # build a new optimizer without the previous stage's momentum.
        model.zero_grad(set_to_none=True)
        for name, parameter in model.named_parameters():
            if name.startswith("future_target_artifact."):
                enabled = False
            elif stage == "policy":
                enabled = name.startswith("detector.")
            elif stage == "pretrain":
                # Statistics has no approved self-supervised target yet.
                enabled = name.startswith(
                    ("behavior_encoder.", "projectors.", "state_updater.", "future_heads.")
                )
            else:
                enabled = True
            parameter.requires_grad_(enabled)
        model.training_stage = stage
        model.train()
        self.trainable_parameters = [
            parameter for parameter in model.parameters() if parameter.requires_grad
        ]
        self.optimizer = torch.optim.AdamW(self.trainable_parameters, lr=learning_rate)

    def train_step(
        self,
        batch: SequenceBatch,
        *,
        online_snapshot_state: torch.Tensor | None = None,
    ) -> dict[str, float | bool]:
        """Run one fresh full-sequence update and reject online state reuse."""
        if online_snapshot_state is not None:
            raise ValueError("training cannot read online snapshot state")
        self.optimizer.zero_grad(set_to_none=True)
        use_risk = (
            self.stage != "pretrain"
            and self.risk_weight != 0.0
            and bool((batch.label_mask & ~batch.burn_in_mask).any())
        )
        use_future = (
            self.stage != "policy"
            and self.future_weight != 0.0
            and any(
                batch.modality_masks[name][:, 1:].any(dim=-1).sum().item() >= 2
                for name in ("behavior", "content_text", "content_image")
            )
        )
        if not use_risk and not use_future:
            return {
                "risk_loss": 0.0,
                "future_loss": 0.0,
                "total_loss": 0.0,
                "gradient_norm": 0.0,
                "finite": True,
            }
        self.model.train()
        forward_stage = (
            "joint" if use_risk and use_future else "policy" if use_risk else "pretrain"
        )
        output = self.model(batch, stage=forward_stage)
        zero = output.state.new_zeros(())
        risk, future = zero, zero
        if use_risk:
            risk = risk_loss(
                output.risk_logit,
                batch.targets,
                batch.label_mask,
                batch.burn_in_mask,
            )
        if use_future:
            future = future_loss(
                output.future_predictions,
                output.future_targets,
                output.future_target_masks,
                temperature=self.temperature,
                negative_min_gap_days=self.negative_min_gap_days,
            )
        total = self.risk_weight * risk + self.future_weight * future
        if not torch.isfinite(total):
            raise FloatingPointError("training loss is not finite")

        gradient_norm = total.new_zeros(())
        if total.detach().item() != 0.0:
            total.backward()
            gradient_norm = torch.nn.utils.clip_grad_norm_(
                self.trainable_parameters, self.gradient_clip, error_if_nonfinite=True
            )
            self.optimizer.step()
        values = {
            "risk_loss": float(risk.detach()),
            "future_loss": float(future.detach()),
            "total_loss": float(total.detach()),
            "gradient_norm": float(gradient_norm.detach()),
        }
        values["finite"] = all(math.isfinite(value) for value in values.values())
        return values


__all__ = ["Trainer"]
