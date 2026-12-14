"""Minimal supervised and next-day state objectives."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def risk_loss(
    risk_logit: torch.Tensor,
    target: torch.Tensor,
    label_mask: torch.Tensor,
    burn_in_mask: torch.Tensor,
) -> torch.Tensor:
    """Binary risk loss on mature, labeled, post-burn-in user-days only."""
    valid = label_mask & ~burn_in_mask
    if not valid.any():
        return risk_logit.sum() * 0.0
    return F.binary_cross_entropy_with_logits(risk_logit[valid], target[valid])


def future_loss(
    predictions: dict[str, torch.Tensor],
    targets: dict[str, torch.Tensor],
    target_masks: dict[str, torch.Tensor],
    *,
    temperature: float = 0.1,
    negative_min_gap_days: int = 7,
) -> torch.Tensor:
    """Per-slot InfoNCE against detached next-day frozen feature targets."""
    losses = []
    for name, prediction in predictions.items():
        target = targets[name][:, 1:].detach()
        valid = target_masks[name][:, 1:]
        query = prediction[valid]
        positive = target[valid]
        count = query.shape[0]
        if count < 2:
            continue
        query = F.normalize(query, dim=-1)
        positive = F.normalize(positive, dim=-1)
        logits = query @ positive.T / temperature
        batch_index, day_index = valid.nonzero(as_tuple=True)
        same_user_close_day = (batch_index[:, None] == batch_index[None]) & (
            (day_index[:, None] - day_index[None]).abs() < negative_min_gap_days
        )
        diagonal = torch.eye(count, dtype=torch.bool, device=query.device)
        logits = logits.masked_fill(same_user_close_day & ~diagonal, float("-inf"))
        losses.append(
            F.cross_entropy(logits, torch.arange(count, device=query.device))
        )
    if losses:
        return torch.stack(losses).mean()
    first = next(iter(predictions.values()))
    return first.sum() * 0.0


__all__ = ["future_loss", "risk_loss"]

