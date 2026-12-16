"""Four-slot recurrent P and prefix-recomputed C2 training models."""

from __future__ import annotations

import copy
from dataclasses import dataclass

import torch
from torch import nn

from .batching import SequenceBatch
from .encoders import BehaviorEncoder, StatisticsEncoder

SLOT_NAMES = (
    "behavior",
    "statistics",
    "content",
    "image",
)
RECURRENT_SLOTS = ("behavior", "content", "image")
OBSERVATION_SLOTS = ("statistics",)


@dataclass(frozen=True)
class ModelOutput:
    risk_logit: torch.Tensor | None
    abstain_logit: torch.Tensor | None
    state: torch.Tensor
    update_gates: torch.Tensor
    group_inputs: dict[str, torch.Tensor]
    group_masks: dict[str, torch.Tensor]
    future_predictions: dict[str, torch.Tensor]
    future_targets: dict[str, torch.Tensor]
    future_target_masks: dict[str, torch.Tensor]
    future_target_version: str


def _masked_mean(tokens: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    weights = mask.unsqueeze(-1).to(tokens.dtype)
    return (tokens * weights).sum(dim=-2) / weights.sum(dim=-2).clamp_min(1.0)


class ModalityProjector(nn.Module):
    """Map frozen-cache tokens into the shared hidden space."""

    def __init__(self, input_dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.projection = nn.Linear(input_dim, hidden_dim)
        self.normalization = nn.LayerNorm(hidden_dim)

    def forward(self, values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        return self.normalization(self.projection(values)) * mask.unsqueeze(-1)


class FrozenFutureTargetArtifact(nn.Module):
    """Versioned, frozen target branch for next-day recurrent-slot objectives."""

    def __init__(
        self,
        *,
        behavior_encoder: BehaviorEncoder,
        content_projector: ModalityProjector,
        image_projector: ModalityProjector,
        version: str,
    ) -> None:
        super().__init__()
        if not version:
            raise ValueError("future target artifact version is required")
        self.behavior_encoder = copy.deepcopy(behavior_encoder)
        self.content_projector = copy.deepcopy(content_projector)
        self.image_projector = copy.deepcopy(image_projector)
        self.version = version
        for parameter in self.parameters():
            parameter.requires_grad = False

    def train(self, mode: bool = True) -> FrozenFutureTargetArtifact:
        """Keep the frozen target artifact in evaluation mode."""
        super().train(False)
        return self

    def forward(
        self,
        batch: SequenceBatch,
    ) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
        with torch.no_grad():
            behavior_values = batch.modality_tokens["behavior"]
            behavior_mask = batch.modality_masks["behavior"]
            batch_size, sequence_length, record_count, feature_dim = (
                behavior_values.shape
            )
            behavior = self.behavior_encoder(
                behavior_values.reshape(
                    batch_size * sequence_length,
                    record_count,
                    feature_dim,
                ),
                behavior_mask.reshape(
                    batch_size * sequence_length,
                    record_count,
                ),
            ).tokens.reshape(batch_size, sequence_length, record_count, -1)
            content = self.content_projector(
                batch.modality_tokens["content_text"],
                batch.modality_masks["content_text"],
            )
            image = self.image_projector(
                batch.modality_tokens["content_image"],
                batch.modality_masks["content_image"],
            )
            image_mask = batch.modality_masks["content_image"]
            return (
                {
                    "behavior": _masked_mean(behavior, behavior_mask),
                    "content": _masked_mean(
                        content,
                        batch.modality_masks["content_text"],
                    ),
                    "image": _masked_mean(image, image_mask),
                },
                {
                    "behavior": behavior_mask.any(dim=-1),
                    "content": batch.modality_masks["content_text"].any(dim=-1),
                    "image": image_mask.any(dim=-1),
                },
            )


class FourSlotStateUpdater(nn.Module):
    """Update recurrent deltas and overwrite observations without policy input."""

    def __init__(self, hidden_dim: int, mode: str) -> None:
        super().__init__()
        if mode not in {"p", "c2"}:
            raise ValueError("mode must be p or c2")
        self.mode = mode
        self.initial_state = nn.Parameter(torch.randn(len(SLOT_NAMES), hidden_dim) * 0.02)
        self.recurrent_cells = nn.ModuleDict(
            {name: nn.GRUCell(hidden_dim, hidden_dim) for name in RECURRENT_SLOTS}
        )
        self.decay_logits = nn.Parameter(torch.zeros(len(RECURRENT_SLOTS)))

    def _p(
        self,
        group_inputs: torch.Tensor,
        group_masks: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch_size, sequence_length = group_inputs.shape[:2]
        previous = self.initial_state.unsqueeze(0).expand(batch_size, -1, -1)
        states = []
        gates = []
        for day_index in range(sequence_length):
            next_slots = []
            day_gates = []
            for slot_index, slot_name in enumerate(SLOT_NAMES):
                present = group_masks[:, day_index, slot_index]
                current = group_inputs[:, day_index, slot_index]
                prior = previous[:, slot_index]
                if slot_name in RECURRENT_SLOTS:
                    recurrent_index = RECURRENT_SLOTS.index(slot_name)
                    decay = torch.sigmoid(self.decay_logits[recurrent_index])
                    initial = self.initial_state[slot_index]
                    decayed = initial + (prior - initial) * decay
                    candidate = self.recurrent_cells[slot_name](current, prior)
                    updated = torch.where(present[:, None], candidate, decayed)
                else:
                    updated = torch.where(present[:, None], current, prior)
                next_slots.append(updated)
                day_gates.append(present.to(current.dtype))
            previous = torch.stack(next_slots, dim=1)
            states.append(previous)
            gates.append(torch.stack(day_gates, dim=1))
        return torch.stack(states, dim=1), torch.stack(gates, dim=1)

    def _c2(
        self,
        group_inputs: torch.Tensor,
        group_masks: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch_size, sequence_length = group_inputs.shape[:2]
        observation_state = self.initial_state.unsqueeze(0).expand(batch_size, -1, -1)
        recurrent_sums = {
            name: torch.zeros_like(observation_state[:, 0]) for name in RECURRENT_SLOTS
        }
        recurrent_counts = {
            name: torch.zeros(batch_size, 1, device=group_inputs.device)
            for name in RECURRENT_SLOTS
        }
        states = []
        gates = []
        for day_index in range(sequence_length):
            day_slots = []
            day_gates = []
            for slot_index, slot_name in enumerate(SLOT_NAMES):
                present = group_masks[:, day_index, slot_index]
                current = group_inputs[:, day_index, slot_index]
                if slot_name in RECURRENT_SLOTS:
                    recurrent_sums[slot_name] = recurrent_sums[slot_name] + (
                        current * present[:, None]
                    )
                    recurrent_counts[slot_name] = recurrent_counts[slot_name] + present[
                        :, None
                    ]
                    prefix = recurrent_sums[slot_name] / recurrent_counts[
                        slot_name
                    ].clamp_min(1.0)
                    value = torch.where(
                        (recurrent_counts[slot_name] > 0),
                        prefix,
                        self.initial_state[slot_index],
                    )
                else:
                    value = torch.where(
                        present[:, None],
                        current,
                        observation_state[:, slot_index],
                    )
                day_slots.append(value)
                day_gates.append(present.to(current.dtype))
            observation_state = torch.stack(day_slots, dim=1)
            states.append(observation_state)
            gates.append(torch.stack(day_gates, dim=1))
        return torch.stack(states, dim=1), torch.stack(gates, dim=1)

    def forward(
        self,
        group_inputs: torch.Tensor,
        group_masks: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if group_inputs.shape[:3] != group_masks.shape:
            raise ValueError("group inputs and masks must align on [B,T,K]")
        return (
            self._p(group_inputs, group_masks)
            if self.mode == "p"
            else self._c2(group_inputs, group_masks)
        )


class PolicyConditionedDetector(nn.Module):
    """Score state and recent evidence while keeping policy out of state."""

    def __init__(self, hidden_dim: int, policy_dim: int) -> None:
        super().__init__()
        self.policy_projection = nn.Linear(policy_dim, hidden_dim)
        self.network = nn.Sequential(
            nn.Linear(4 * hidden_dim, 2 * hidden_dim),
            nn.GELU(),
            nn.Linear(2 * hidden_dim, hidden_dim),
            nn.GELU(),
        )
        self.risk_head = nn.Linear(hidden_dim, 1)
        self.abstain_head = nn.Linear(hidden_dim, 1)

    def forward(
        self,
        state: torch.Tensor,
        state_delta: torch.Tensor,
        recent_evidence: torch.Tensor,
        policy_tokens: torch.Tensor,
        policy_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        policy = _masked_mean(self.policy_projection(policy_tokens), policy_mask)
        features = torch.cat(
            [
                state.mean(dim=-2),
                state_delta.mean(dim=-2),
                recent_evidence.mean(dim=-2),
                policy,
            ],
            dim=-1,
        )
        hidden = self.network(features)
        return self.risk_head(hidden).squeeze(-1), self.abstain_head(hidden).squeeze(-1)


class EviStateModel(nn.Module):
    """Trainable structured encoders, projectors, four slots, and Detector."""

    def __init__(
        self,
        *,
        modality_dims: dict[str, int],
        policy_dim: int,
        hidden_dim: int,
        heads: int,
        mode: str,
        future_target_version: str = "fixture-target-v1",
    ) -> None:
        super().__init__()
        self.training_stage = "joint"
        required = {
            "behavior",
            "statistics",
            "content_text",
            "content_image",
        }
        if set(modality_dims) != required:
            raise ValueError(f"modality_dims must be exactly {sorted(required)}")
        self.behavior_encoder = BehaviorEncoder(
            modality_dims["behavior"], hidden_dim, heads
        )
        self.statistics_encoder = StatisticsEncoder(
            modality_dims["statistics"], hidden_dim, heads
        )
        projected_modalities = (
            "content_text",
            "content_image",
        )
        self.projectors = nn.ModuleDict(
            {
                name: ModalityProjector(modality_dims[name], hidden_dim)
                for name in projected_modalities
            }
        )
        self.future_target_artifact = FrozenFutureTargetArtifact(
            behavior_encoder=self.behavior_encoder,
            content_projector=self.projectors["content_text"],
            image_projector=self.projectors["content_image"],
            version=future_target_version,
        )
        self.state_updater = FourSlotStateUpdater(hidden_dim, mode)
        self.detector = PolicyConditionedDetector(hidden_dim, policy_dim)
        self.future_heads = nn.ModuleDict(
            {name: nn.Linear(hidden_dim, hidden_dim) for name in RECURRENT_SLOTS}
        )

    def train(self, mode: bool = True) -> EviStateModel:
        """Keep stage-frozen components in eval even after an external train call."""
        super().train(mode)
        if mode and self.training_stage == "pretrain":
            self.statistics_encoder.eval()
            self.detector.eval()
        elif mode and self.training_stage == "policy":
            self.behavior_encoder.eval()
            self.statistics_encoder.eval()
            self.projectors.eval()
            self.state_updater.eval()
            self.future_heads.eval()
        return self

    def _encode_structured(
        self,
        encoder: BehaviorEncoder | StatisticsEncoder,
        values: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        batch_size, sequence_length, record_count, feature_dim = values.shape
        output = encoder(
            values.reshape(batch_size * sequence_length, record_count, feature_dim),
            mask.reshape(batch_size * sequence_length, record_count),
        )
        return output.tokens.reshape(
            batch_size, sequence_length, record_count, -1
        )

    def _project_modalities(
        self,
        batch: SequenceBatch,
    ) -> dict[str, torch.Tensor]:
        projected = {
            "behavior": self._encode_structured(
                self.behavior_encoder,
                batch.modality_tokens["behavior"],
                batch.modality_masks["behavior"],
            ),
            "statistics": self._encode_structured(
                self.statistics_encoder,
                batch.modality_tokens["statistics"],
                batch.modality_masks["statistics"],
            ),
        }
        for name, projector in self.projectors.items():
            projected[name] = projector(
                batch.modality_tokens[name], batch.modality_masks[name]
            )
        return projected

    def _group_inputs(
        self,
        projected: dict[str, torch.Tensor],
        masks: dict[str, torch.Tensor],
    ) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
        group_tokens = {
            "behavior": projected["behavior"],
            "statistics": projected["statistics"],
            "content": projected["content_text"],
            "image": projected["content_image"],
        }
        group_token_masks = {
            "behavior": masks["behavior"],
            "statistics": masks["statistics"],
            "content": masks["content_text"],
            "image": masks["content_image"],
        }
        return (
            {
                name: _masked_mean(group_tokens[name], group_token_masks[name])
                for name in SLOT_NAMES
            },
            {
                name: group_token_masks[name].any(dim=-1)
                for name in SLOT_NAMES
            },
        )

    def forward(self, batch: SequenceBatch, *, stage: str = "joint") -> ModelOutput:
        """Build state and execute only the heads required by this stage."""
        if stage not in {"pretrain", "policy", "joint"}:
            raise ValueError("stage must be pretrain, policy, or joint")
        projected = self._project_modalities(batch)
        group_inputs, group_masks = self._group_inputs(
            projected, batch.modality_masks
        )
        stacked_inputs = torch.stack(
            [group_inputs[name] for name in SLOT_NAMES], dim=2
        )
        stacked_masks = torch.stack(
            [group_masks[name] for name in SLOT_NAMES], dim=2
        )
        state, gates = self.state_updater(stacked_inputs, stacked_masks)
        initial = self.state_updater.initial_state.unsqueeze(0).unsqueeze(0)
        previous = torch.cat(
            [initial.expand(state.shape[0], 1, -1, -1), state[:, :-1]], dim=1
        )
        risk, abstain = None, None
        if stage != "pretrain":
            risk, abstain = self.detector(
                state,
                state - previous,
                stacked_inputs,
                batch.policy_tokens,
                batch.policy_mask,
            )
        future_predictions, future_targets, future_target_masks = {}, {}, {}
        if stage != "policy":
            future_predictions = {
                name: self.future_heads[name](
                    state[:, :-1, SLOT_NAMES.index(name)]
                )
                for name in RECURRENT_SLOTS
            }
            future_targets, future_target_masks = self.future_target_artifact(batch)
        return ModelOutput(
            risk_logit=risk,
            abstain_logit=abstain,
            state=state,
            update_gates=gates,
            group_inputs=group_inputs,
            group_masks=group_masks,
            future_predictions=future_predictions,
            future_targets=future_targets,
            future_target_masks=future_target_masks,
            future_target_version=self.future_target_artifact.version,
        )


__all__ = [
    "OBSERVATION_SLOTS",
    "RECURRENT_SLOTS",
    "SLOT_NAMES",
    "EviStateModel",
    "FourSlotStateUpdater",
    "FrozenFutureTargetArtifact",
    "ModelOutput",
]
