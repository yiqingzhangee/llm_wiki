"""Pad training samples without dropping evidence trace metadata."""

from __future__ import annotations

from dataclasses import dataclass, replace

import torch

from .contracts import MODALITIES, TrainingSample


@dataclass(frozen=True)
class SequenceBatch:
    """Tensor batch plus the parallel metadata required for trace creation."""

    user_ids: tuple[str, ...]
    modality_tokens: dict[str, torch.Tensor]
    modality_masks: dict[str, torch.Tensor]
    evidence_ids: dict[str, tuple[tuple[tuple[str | None, ...], ...], ...]]
    locators: dict[str, tuple[tuple[tuple[str | None, ...], ...], ...]]
    available_times: dict[str, torch.Tensor]
    missing_reasons: dict[str, tuple[tuple[str | None, ...], ...]]
    cutoff_times: torch.Tensor
    targets: torch.Tensor
    label_mask: torch.Tensor
    burn_in_mask: torch.Tensor
    policy_tokens: torch.Tensor
    policy_mask: torch.Tensor
    business_types: tuple[str, ...]
    data_versions: tuple[str, ...]
    label_versions: tuple[str, ...]

    @property
    def sequence_length(self) -> int:
        return self.targets.shape[1]

    def to(self, device: torch.device | str) -> SequenceBatch:
        """Move tensors while leaving immutable trace strings on the host."""
        return replace(
            self,
            modality_tokens={
                name: value.to(device) for name, value in self.modality_tokens.items()
            },
            modality_masks={
                name: value.to(device) for name, value in self.modality_masks.items()
            },
            available_times={
                name: value.to(device) for name, value in self.available_times.items()
            },
            cutoff_times=self.cutoff_times.to(device),
            targets=self.targets.to(device),
            label_mask=self.label_mask.to(device),
            burn_in_mask=self.burn_in_mask.to(device),
            policy_tokens=self.policy_tokens.to(device),
            policy_mask=self.policy_mask.to(device),
        )


def collate_samples(
    samples: list[TrainingSample],
    *,
    policy_tokens: torch.Tensor,
    policy_mask: torch.Tensor,
) -> SequenceBatch:
    """Pad raw structured or frozen-cache feature vectors into one batch."""
    if not samples:
        raise ValueError("at least one sample is required")
    sequence_length = samples[0].sequence_length
    if any(sample.sequence_length != sequence_length for sample in samples):
        raise ValueError("all samples must have the same sequence length")
    batch_size = len(samples)
    if policy_tokens.shape[:2] != (batch_size, sequence_length):
        raise ValueError("policy_tokens must start with [B, T]")
    if policy_mask.shape != policy_tokens.shape[:3]:
        raise ValueError("policy_mask must match policy token axes")

    tokens: dict[str, torch.Tensor] = {}
    masks: dict[str, torch.Tensor] = {}
    evidence_ids = {}
    locators = {}
    available_times: dict[str, torch.Tensor] = {}
    missing_reasons = {}

    for modality_name in MODALITIES:
        inputs = [
            sample.days[day_index].modalities[modality_name]
            for sample in samples
            for day_index in range(sequence_length)
        ]
        feature_dims = {
            len(record.values)
            for modality_input in inputs
            for record in modality_input.records
        }
        if len(feature_dims) > 1:
            raise ValueError(f"{modality_name} feature dimensions are inconsistent")
        feature_dim = next(iter(feature_dims), 1)
        max_records = max(1, *(len(item.records) for item in inputs))
        modality_tokens = torch.zeros(
            batch_size, sequence_length, max_records, feature_dim
        )
        modality_mask = torch.zeros(
            batch_size, sequence_length, max_records, dtype=torch.bool
        )
        modality_times = torch.zeros(
            batch_size, sequence_length, max_records, dtype=torch.long
        )
        modality_ids: list[list[tuple[str | None, ...]]] = []
        modality_locators: list[list[tuple[str | None, ...]]] = []
        modality_missing: list[tuple[str | None, ...]] = []

        for batch_index, sample in enumerate(samples):
            sample_ids = []
            sample_locators = []
            sample_missing = []
            for day_index, day in enumerate(sample.days):
                modality_input = day.modalities[modality_name]
                padded_ids: list[str | None] = [None] * max_records
                padded_locators: list[str | None] = [None] * max_records
                for record_index, record in enumerate(modality_input.records):
                    modality_tokens[batch_index, day_index, record_index] = torch.tensor(
                        record.values
                    )
                    modality_mask[batch_index, day_index, record_index] = True
                    modality_times[batch_index, day_index, record_index] = (
                        record.available_time
                    )
                    padded_ids[record_index] = record.evidence_id
                    padded_locators[record_index] = record.locator
                sample_ids.append(tuple(padded_ids))
                sample_locators.append(tuple(padded_locators))
                sample_missing.append(modality_input.missing_reason)
            modality_ids.append(sample_ids)
            modality_locators.append(sample_locators)
            modality_missing.append(tuple(sample_missing))

        tokens[modality_name] = modality_tokens
        masks[modality_name] = modality_mask
        available_times[modality_name] = modality_times
        evidence_ids[modality_name] = tuple(tuple(days) for days in modality_ids)
        locators[modality_name] = tuple(
            tuple(days) for days in modality_locators
        )
        missing_reasons[modality_name] = tuple(modality_missing)

    targets = torch.tensor(
        [[label.risk_target for label in sample.labels] for sample in samples]
    )
    label_mask = torch.tensor(
        [[label.target_mask for label in sample.labels] for sample in samples],
        dtype=torch.bool,
    )
    burn_in_mask = torch.tensor(
        [
            [day_index < sample.burn_in_days for day_index in range(sequence_length)]
            for sample in samples
        ],
        dtype=torch.bool,
    )
    return SequenceBatch(
        user_ids=tuple(sample.user_id for sample in samples),
        modality_tokens=tokens,
        modality_masks=masks,
        evidence_ids=evidence_ids,
        locators=locators,
        available_times=available_times,
        missing_reasons=missing_reasons,
        cutoff_times=torch.tensor(
            [[day.cutoff_time for day in sample.days] for sample in samples],
            dtype=torch.long,
        ),
        targets=targets,
        label_mask=label_mask,
        burn_in_mask=burn_in_mask,
        policy_tokens=policy_tokens,
        policy_mask=policy_mask,
        business_types=tuple(sample.business_type for sample in samples),
        data_versions=tuple(sample.data_version for sample in samples),
        label_versions=tuple(sample.label_version for sample in samples),
    )


__all__ = ["SequenceBatch", "collate_samples"]

