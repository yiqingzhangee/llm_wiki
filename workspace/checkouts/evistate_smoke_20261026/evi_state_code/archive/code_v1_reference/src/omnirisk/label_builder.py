"""Three-source labels -> training view (report §5.1, §6.5).

Reports and intercepts only produce positives; absence of a report/intercept is
unlabeled, never negative. Negatives come only from strong (review) labels.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date, datetime

from .schema import Label, LabelSource, LabelStrength


@dataclass(frozen=True)
class SourceReliability:
    soft_target: float  # q for a positive label of this strength
    weight: float  # w_s


@dataclass(frozen=True)
class ResolvedLabel:
    user_id: str
    day: date
    policy_version: str
    target: float
    weight: float
    strength: LabelStrength
    sources: tuple[LabelSource, ...]
    conflict: bool
    risk_type: str | None = None
    severity: int | None = None


def estimate_reliability(labels: Sequence[Label], as_of: datetime) -> dict[LabelStrength, SourceReliability]:
    """q_s = precision against overlapping review labels; w_s = agreement rate.

    A source with no review overlap gets weight 0 (label gate: fall back to review labels).
    """
    matured = [l for l in labels if l.maturity_time <= as_of]
    review = {(l.user_id, l.day, l.policy_version): l.value for l in matured if l.source is LabelSource.REVIEW}
    out = {LabelStrength.STRONG: SourceReliability(soft_target=1.0, weight=1.0)}
    for strength in (LabelStrength.WEAK, LabelStrength.MEDIUM):
        overlap = [
            review[k]
            for l in matured
            if l.strength is strength and l.value == 1 and (k := (l.user_id, l.day, l.policy_version)) in review
        ]
        if overlap:
            precision = sum(overlap) / len(overlap)
            out[strength] = SourceReliability(soft_target=precision, weight=precision)
        else:
            out[strength] = SourceReliability(soft_target=0.0, weight=0.0)
    return out


def build_training_view(
    labels: Sequence[Label],
    as_of: datetime,
    reliability: dict[LabelStrength, SourceReliability],
) -> dict[tuple[str, date, str], ResolvedLabel]:
    grouped: dict[tuple[str, date, str], list[Label]] = defaultdict(list)
    for l in labels:
        if l.maturity_time > as_of or l.censor_flag:
            continue
        if l.strength is not LabelStrength.STRONG and l.value != 1:
            continue
        grouped[(l.user_id, l.day, l.policy_version)].append(l)

    view = {}
    for key, ls in grouped.items():
        top = max(l.strength for l in ls)
        winners = [l for l in ls if l.strength is top]
        values = {l.value for l in winners}
        conflict = len(values) > 1
        if top is LabelStrength.STRONG:
            target = float(winners[-1].value)
        else:
            target = reliability[top].soft_target
        view[key] = ResolvedLabel(
            user_id=key[0],
            day=key[1],
            policy_version=key[2],
            target=target,
            weight=0.0 if conflict else reliability[top].weight,
            strength=top,
            sources=tuple(sorted({l.source for l in ls}, key=lambda s: s.value)),
            conflict=conflict,
            risk_type=None if conflict else winners[-1].risk_type,
            severity=None if conflict else winners[-1].severity,
        )
    return view
