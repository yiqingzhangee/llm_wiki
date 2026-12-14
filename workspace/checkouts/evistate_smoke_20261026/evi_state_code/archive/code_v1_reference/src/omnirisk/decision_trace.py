"""Bounded per-slot evidence pools and DecisionTrace (report §4.6).

Scores are model-internal attributions; they may only be called faithful after the
E4 deletion / keep-only / random-control checks pass.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from datetime import date


@dataclass
class DecisionTrace:
    user_id: str
    day: date
    model_version: str
    state_version: str
    policy_version: str
    risk_score: float
    score_delta: float | None
    evidence_ids: list[str]
    slot_deltas: dict[str, float]
    stale_days: dict[str, float | None]
    abstain: bool
    abstain_reason: str | None


def merge_pool(
    previous: dict[str, float], today: dict[str, float], decay: float, size: int
) -> dict[str, float]:
    merged = {e: v * decay for e, v in previous.items()}
    for e, v in today.items():
        merged[e] = merged.get(e, 0.0) + v
    top = sorted(merged.items(), key=lambda kv: (-kv[1], kv[0]))[:size]
    return dict(top)


def evidence_scores(pools: dict[int, dict[str, float]], slot_weights: list[float]) -> dict[str, float]:
    """r_e = sum_k b_k * a_{e,k}."""
    scores: dict[str, float] = defaultdict(float)
    for k, pool in pools.items():
        for e, a in pool.items():
            scores[e] += slot_weights[k] * a
    return dict(scores)


def select_citations(
    scores: dict[str, float], modality_of: dict[str, str], quota_per_modality: int, max_total: int
) -> list[str]:
    """Highest scores first, with a per-modality quota so one high-frequency modality cannot fill the list."""
    used: dict[str, int] = defaultdict(int)
    out = []
    for e, _ in sorted(scores.items(), key=lambda kv: (-kv[1], kv[0])):
        m = modality_of[e]
        if used[m] >= quota_per_modality:
            continue
        out.append(e)
        used[m] += 1
        if len(out) == max_total:
            break
    return out
