"""E4 DecisionTrace faithfulness: deletion, keep-only, random equal-size control, replay (report §7.4).

These measure model faithfulness under input intervention, not real-world causality.
"""

from __future__ import annotations

import random

import torch

from ..batching import SequenceBatch
from ..model import RiskModel


def mask_evidence(
    batch: SequenceBatch, drop: list[set[str]] | None = None, keep: list[set[str]] | None = None
) -> SequenceBatch:
    masks = {}
    for m, mask in batch.masks.items():
        new = mask.clone()
        for b, days in enumerate(batch.evidence_ids[m]):
            for t, ids in enumerate(days):
                for l, e in enumerate(ids):
                    if e is None:
                        continue
                    if (drop and e in drop[b]) or (keep is not None and e not in keep[b]):
                        new[b, t, l] = False
        masks[m] = new
    return batch.with_masks(masks)


@torch.no_grad()
def _prob(model: RiskModel, batch: SequenceBatch, day: int) -> torch.Tensor:
    model.eval()
    return torch.sigmoid(model(batch).risk_logit[:, day])


def comprehensiveness(model: RiskModel, batch: SequenceBatch, cited: list[set[str]], day: int = -1) -> torch.Tensor:
    return _prob(model, batch, day) - _prob(model, mask_evidence(batch, drop=cited), day)


def sufficiency(model: RiskModel, batch: SequenceBatch, cited: list[set[str]], day: int = -1) -> torch.Tensor:
    return _prob(model, batch, day) - _prob(model, mask_evidence(batch, keep=cited), day)


def random_control(
    model: RiskModel, batch: SequenceBatch, cited: list[set[str]], day: int = -1, seed: int = 0
) -> torch.Tensor:
    """Comprehensiveness of deleting a random evidence set of the same size as the citation set."""
    rng = random.Random(seed)
    drop = []
    for b, c in enumerate(cited):
        pool = sorted({e for per_mod in batch.evidence_ids.values() for ids in per_mod[b] for e in ids if e})
        drop.append(set(rng.sample(pool, min(len(c), len(pool)))))
    return comprehensiveness(model, batch, drop, day)


@torch.no_grad()
def replay_error(model: RiskModel, batch: SequenceBatch) -> float:
    model.eval()
    a, b = model(batch), model(batch)
    return float((a.state - b.state).abs().max().item())
