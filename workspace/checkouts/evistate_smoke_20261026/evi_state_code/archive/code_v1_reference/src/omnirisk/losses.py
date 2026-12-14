"""L_risk, L_future, L_stable (report §5)."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


def risk_loss(logit: torch.Tensor, target: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Weighted BCE with soft targets; weight = m_{u,d} * w_s (0 for immature/unlabeled/burn-in)."""
    denom = weight.sum()
    if denom <= 0:
        return logit.sum() * 0.0
    return (weight * F.binary_cross_entropy_with_logits(logit, target, reduction="none")).sum() / denom


def _masked_mean(tok: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    m = mask[..., None].to(tok.dtype)
    return (tok * m).sum(-2) / m.sum(-2).clamp_min(1.0)


def future_loss(
    state: torch.Tensor,
    raw_tokens: dict[str, torch.Tensor],
    masks: dict[str, torch.Tensor],
    heads: nn.ModuleDict,
    tau: float,
    neg_min_gap_days: int,
) -> torch.Tensor:
    """InfoNCE between P(S_{u,d}) and the frozen pooled day d+1 event representation, per recurrent modality.

    Days without next-day events of a modality are skipped, never replaced by a zero target.
    Same-user pairs closer than `neg_min_gap_days` are excluded from negatives.
    """
    pooled = state.mean(2)[:, :-1]  # [B, T-1, H]
    losses = []
    for m, head in heads.items():
        valid = masks[m][:, 1:].any(-1)  # [B, T-1]
        n = int(valid.sum())
        if n < 2:
            continue
        q = F.normalize(head(pooled[valid]), dim=-1)
        z = F.normalize(_masked_mean(raw_tokens[m].detach(), masks[m])[:, 1:][valid], dim=-1)
        bi, ti = valid.nonzero(as_tuple=True)
        logits = q @ z.T / tau
        eye = torch.eye(n, dtype=torch.bool, device=q.device)
        close = (bi[:, None] == bi[None]) & ((ti[:, None] - ti[None]).abs() < neg_min_gap_days)
        logits = logits.masked_fill(close & ~eye, float("-inf"))
        losses.append(F.cross_entropy(logits, torch.arange(n, device=q.device)))
    if not losses:
        return state.sum() * 0.0
    return torch.stack(losses).mean()


def abstain_loss(abstain_logit: torch.Tensor, risk_logit: torch.Tensor, target: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Selective-prediction head: predict whether the (detached) risk decision is wrong on supervised days.

    The report asks for an abstain score but gives no loss; this is the minimal error-predictor choice.
    """
    wrong = ((torch.sigmoid(risk_logit.detach()) - target).abs() > 0.5).float()
    return risk_loss(abstain_logit, wrong, weight)


def pu_loss(logit: torch.Tensor, positive: torch.Tensor, unlabeled: torch.Tensor, prior: float) -> torch.Tensor:
    """Non-negative PU risk (Kiryo et al., 2017) for report positives against unlabeled user-days."""
    if not positive.any() or not unlabeled.any():
        return logit.sum() * 0.0
    lp, lu = logit[positive], logit[unlabeled]
    pos_risk = F.binary_cross_entropy_with_logits(lp, torch.ones_like(lp))
    neg_risk = F.binary_cross_entropy_with_logits(lu, torch.zeros_like(lu)) - prior * F.binary_cross_entropy_with_logits(
        lp, torch.zeros_like(lp)
    )
    return prior * pos_risk + torch.clamp(neg_risk, min=0.0)


def aux_ce(logits: torch.Tensor | None, targets: torch.Tensor | None) -> torch.Tensor | None:
    if logits is None or targets is None or not (targets >= 0).any():
        return None
    return F.cross_entropy(logits.flatten(0, 1).float(), targets.flatten(), ignore_index=-1)


def stable_loss(state: torch.Tensor, stable_ref: torch.Tensor, no_change: torch.Tensor) -> torch.Tensor:
    if not no_change.any():
        return state.sum() * 0.0
    return (state - stable_ref)[no_change].pow(2).sum((-1, -2)).mean()
