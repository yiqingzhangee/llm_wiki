"""Versioned production-label and policy resolution."""

from __future__ import annotations

from dataclasses import dataclass

from .contracts import DailyLabel

_MAX_UNIX_SECONDS = 4_102_444_800
_FINAL_APPEAL_STATUSES = frozenset({"none", "upheld"})


@dataclass(frozen=True)
class LabelRecord:
    """One version of a review label and its supervision gates."""

    label_path_id: str
    label_source: str
    label_strength: str
    label_l1: str
    label_l2: str
    label_l3: str
    review_available_time: int
    maturity_time: int
    appeal_status: str
    censor_flag: bool
    policy_version: str
    record_version: int
    record_status: str

    def __post_init__(self) -> None:
        if not all(
            (
                self.label_path_id,
                self.label_source,
                self.label_strength,
                self.policy_version,
            )
        ):
            raise ValueError("label identity, source, strength, and policy are required")
        if not 0 <= self.review_available_time <= _MAX_UNIX_SECONDS:
            raise ValueError("review_available_time must be UTC Unix seconds")
        if not 0 <= self.maturity_time <= _MAX_UNIX_SECONDS:
            raise ValueError("maturity_time must be UTC Unix seconds")
        if self.record_version < 1:
            raise ValueError("record_version must be positive")
        if self.record_status not in {"active", "retracted"}:
            raise ValueError("record_status must be active or retracted")


@dataclass(frozen=True)
class LabelMapping:
    """Versioned mapping from one policy label path to a model target."""

    policy_version: str
    label_l1: str
    label_l2: str
    label_l3: str
    risk_target: float
    risk_type: str
    mapping_version: str

    def __post_init__(self) -> None:
        if not all((self.policy_version, self.risk_type, self.mapping_version)):
            raise ValueError("policy, risk type, and mapping version are required")
        if not 0.0 <= self.risk_target <= 1.0:
            raise ValueError("risk_target must be in [0, 1]")

    @property
    def key(self) -> tuple[str, str, str, str]:
        return (
            self.policy_version,
            self.label_l1,
            self.label_l2,
            self.label_l3,
        )


@dataclass(frozen=True)
class PolicyRecord:
    """One immutable policy version with a half-open effective interval."""

    policy_id: str
    policy_version: str
    effective_start: int
    effective_end: int | None
    policy_text: str

    def __post_init__(self) -> None:
        if not all((self.policy_id, self.policy_version, self.policy_text)):
            raise ValueError("policy identity, version, and text are required")
        if not 0 <= self.effective_start <= _MAX_UNIX_SECONDS:
            raise ValueError("effective_start must be UTC Unix seconds")
        if self.effective_end is not None:
            if not 0 <= self.effective_end <= _MAX_UNIX_SECONDS:
                raise ValueError("effective_end must be UTC Unix seconds")
            if self.effective_end <= self.effective_start:
                raise ValueError("effective_end must be after effective_start")


def resolve_policy(
    policies: tuple[PolicyRecord, ...],
    cutoff_time: int,
) -> PolicyRecord | None:
    """Resolve exactly one policy active at cutoff, rejecting overlap."""
    active = tuple(
        policy
        for policy in policies
        if policy.effective_start <= cutoff_time
        and (policy.effective_end is None or cutoff_time < policy.effective_end)
    )
    if len(active) > 1:
        raise ValueError("policy registry has overlapping effective intervals")
    return active[0] if active else None


def _unlabeled(reason: str, policy_version: str | None = None) -> DailyLabel:
    return DailyLabel(
        risk_target=0.0,
        target_mask=False,
        policy_version=policy_version,
        missing_reason=reason,
    )


def build_daily_label(
    *,
    records: tuple[LabelRecord, ...],
    mappings: tuple[LabelMapping, ...],
    policies: tuple[PolicyRecord, ...],
    cutoff_time: int,
) -> DailyLabel:
    """Build conservative strong supervision at one decision cutoff."""
    policy = resolve_policy(policies, cutoff_time)
    if policy is None:
        return _unlabeled("no_effective_policy")

    latest: dict[str, LabelRecord] = {}
    for record in records:
        if (
            record.policy_version != policy.policy_version
            or record.review_available_time > cutoff_time
        ):
            continue
        previous = latest.get(record.label_path_id)
        if previous is None or (
            record.record_version,
            record.review_available_time,
        ) > (
            previous.record_version,
            previous.review_available_time,
        ):
            latest[record.label_path_id] = record

    mature = tuple(
        record
        for record in latest.values()
        if record.record_status == "active"
        and record.label_strength == "strong"
        and record.maturity_time <= cutoff_time
        and record.appeal_status in _FINAL_APPEAL_STATUSES
        and not record.censor_flag
    )
    if not mature:
        return _unlabeled("no_mature_label", policy.policy_version)

    mapping_by_key = {mapping.key: mapping for mapping in mappings}
    resolved: list[tuple[LabelRecord, LabelMapping]] = []
    for record in mature:
        key = (
            record.policy_version,
            record.label_l1,
            record.label_l2,
            record.label_l3,
        )
        mapping = mapping_by_key.get(key)
        if mapping is None:
            return _unlabeled("missing_label_mapping", policy.policy_version)
        resolved.append((record, mapping))

    targets = {mapping.risk_target for _, mapping in resolved}
    mapping_versions = {mapping.mapping_version for _, mapping in resolved}
    if len(targets) != 1 or len(mapping_versions) != 1:
        return DailyLabel(
            risk_target=0.0,
            target_mask=False,
            policy_version=policy.policy_version,
            conflict_flag=True,
            missing_reason="conflicting_strong_labels",
        )

    resolved.sort(key=lambda item: item[0].label_path_id)
    return DailyLabel(
        risk_target=targets.pop(),
        target_mask=True,
        label_strength="strong",
        label_sources=tuple(record.label_source for record, _ in resolved),
        label_path_ids=tuple(record.label_path_id for record, _ in resolved),
        label_available_times=tuple(
            record.review_available_time for record, _ in resolved
        ),
        policy_version=policy.policy_version,
        mapping_version=mapping_versions.pop(),
    )


__all__ = [
    "LabelMapping",
    "LabelRecord",
    "PolicyRecord",
    "build_daily_label",
    "resolve_policy",
]
