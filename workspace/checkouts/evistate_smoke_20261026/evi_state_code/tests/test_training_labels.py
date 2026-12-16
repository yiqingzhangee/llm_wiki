"""Production label and policy time-validity contracts."""

from __future__ import annotations

from dataclasses import replace

from evi_state.training.labels import (
    LabelMapping,
    LabelRecord,
    PolicyRecord,
    build_daily_label,
    resolve_policy,
)

CUTOFF = 1_791_849_600


def _policy() -> PolicyRecord:
    return PolicyRecord(
        policy_id="comment-risk",
        policy_version="comment-policy-v1",
        effective_start=CUTOFF - 86_400,
        effective_end=CUTOFF + 86_400,
        policy_text="Detect risky comment behavior.",
    )


def _mapping() -> LabelMapping:
    return LabelMapping(
        policy_version="comment-policy-v1",
        label_l1="Risk",
        label_l2="Abuse",
        label_l3="Harassment",
        risk_target=1.0,
        risk_type="harassment",
        mapping_version="mapping-v1",
    )


def _label() -> LabelRecord:
    return LabelRecord(
        label_path_id="label-1",
        label_source="HUMAN_REVIEW",
        label_strength="strong",
        label_l1="Risk",
        label_l2="Abuse",
        label_l3="Harassment",
        review_available_time=CUTOFF - 200,
        maturity_time=CUTOFF - 100,
        appeal_status="none",
        censor_flag=False,
        policy_version="comment-policy-v1",
        record_version=1,
        record_status="active",
    )


def test_policy_resolution_uses_effective_interval() -> None:
    policy = _policy()

    assert resolve_policy((policy,), CUTOFF) == policy
    assert resolve_policy((policy,), policy.effective_end) is None


def test_mature_mapped_label_is_supervised() -> None:
    label = build_daily_label(
        records=(_label(),),
        mappings=(_mapping(),),
        policies=(_policy(),),
        cutoff_time=CUTOFF,
    )

    assert label.risk_target == 1.0
    assert label.target_mask is True
    assert label.label_path_ids == ("label-1",)
    assert label.policy_version == "comment-policy-v1"
    assert label.mapping_version == "mapping-v1"


def test_future_or_immature_labels_remain_unlabeled() -> None:
    for record in (
        replace(_label(), review_available_time=CUTOFF + 1),
        replace(_label(), maturity_time=CUTOFF + 1),
    ):
        label = build_daily_label(
            records=(record,),
            mappings=(_mapping(),),
            policies=(_policy(),),
            cutoff_time=CUTOFF,
        )

        assert label.target_mask is False
        assert label.missing_reason == "no_mature_label"


def test_pending_appeal_censor_and_retraction_are_not_supervised() -> None:
    for record in (
        replace(_label(), appeal_status="pending"),
        replace(_label(), censor_flag=True),
        replace(_label(), record_version=2, record_status="retracted"),
    ):
        label = build_daily_label(
            records=(record,),
            mappings=(_mapping(),),
            policies=(_policy(),),
            cutoff_time=CUTOFF,
        )

        assert label.target_mask is False
        assert label.missing_reason == "no_mature_label"


def test_missing_mapping_remains_unlabeled() -> None:
    label = build_daily_label(
        records=(_label(),),
        mappings=(),
        policies=(_policy(),),
        cutoff_time=CUTOFF,
    )

    assert label.target_mask is False
    assert label.missing_reason == "missing_label_mapping"
