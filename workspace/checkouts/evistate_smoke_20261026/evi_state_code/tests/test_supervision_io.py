"""Local supervision input validation and point-in-time resolution."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

CUTOFF = 1_791_849_600
DAY = "20261013"


def config() -> dict:
    return {
        "label_version": "review-export-v1",
        "policy_encoder_version": "approved-encoder-v1",
        "policies": [{
            "policy_id": "comment-risk",
            "policy_version": "policy-v1",
            "effective_start": CUTOFF - 86400,
            "effective_end": CUTOFF + 86400,
            "available_time": CUTOFF,
            "policy_text": "PRIVATE_POLICY_TEXT",
        }],
        "mappings": [{
            "policy_version": "policy-v1",
            "label_l1": "Risk",
            "label_l2": "Abuse",
            "label_l3": "Harassment",
            "risk_target": 1.0,
            "risk_type": "harassment",
            "mapping_version": "mapping-v1",
        }],
        "policy_vectors": {"policy-v1": [0.25, -0.5]},
    }


def record() -> dict:
    return {
        "label_path_id": "PRIVATE_LABEL_ID",
        "label_source": "HUMAN_REVIEW",
        "label_strength": "strong",
        "label_l1": "Risk",
        "label_l2": "Abuse",
        "label_l3": "Harassment",
        "review_available_time": CUTOFF - 200,
        "maturity_time": CUTOFF - 100,
        "appeal_status": "none",
        "censor_flag": False,
        "policy_version": "policy-v1",
        "record_version": 1,
        "record_status": "active",
    }


def row(records: list | None = None) -> dict:
    return {
        "user_id": "PRIVATE_USER_ID", "business_type": "COMMENT", "date": DAY,
        "records": [record()] if records is None else records,
    }


def write_inputs(tmp_path: Path, cfg: dict, rows: list) -> tuple[Path, Path]:
    config_path = tmp_path / "config.json"
    labels_path = tmp_path / "labels.jsonl"
    config_path.write_text(json.dumps(cfg), encoding="utf-8")
    labels_path.write_text(
        "".join(json.dumps(item) + "\n" for item in rows), encoding="utf-8",
    )
    return config_path, labels_path


def load(tmp_path: Path, cfg: dict | None = None, rows: list | None = None):
    from evi_state.training.supervision_io import load_supervision

    return load_supervision(*write_inputs(
        tmp_path, config() if cfg is None else cfg, [row()] if rows is None else rows,
    ))


def resolve(supervision, cutoff: int = CUTOFF):
    return supervision.resolve("PRIVATE_USER_ID", "COMMENT", DAY, cutoff)


def test_resolve_matches_existing_builder(tmp_path: Path) -> None:
    from evi_state.training.labels import (
        LabelMapping,
        LabelRecord,
        PolicyRecord,
        build_daily_label,
    )

    supervision = load(tmp_path)
    policy = config()["policies"][0]
    policy.pop("available_time")
    expected = build_daily_label(
        records=(LabelRecord(**record()),),
        mappings=(LabelMapping(**config()["mappings"][0]),),
        policies=(PolicyRecord(**policy),),
        cutoff_time=CUTOFF,
    )
    label, vector = resolve(supervision)
    assert label == expected
    assert vector == (0.25, -0.5)
    assert all(type(value) is float for value in vector)
    assert supervision.label_version == "review-export-v1"
    assert supervision.policy_dim == 2
    assert supervision.policy_encoder_version == "approved-encoder-v1"


@pytest.mark.parametrize("field,value", [
    ("available_time", CUTOFF + 1),
    ("effective_start", CUTOFF + 1),
    ("effective_end", CUTOFF),
])
def test_future_or_ineffective_policy_masks_label_and_vector(tmp_path, field, value):
    cfg = config()
    cfg["policies"][0][field] = value
    label, vector = resolve(load(tmp_path, cfg))
    assert not label.target_mask
    assert label.missing_reason == "no_effective_policy"
    assert vector is None


@pytest.mark.parametrize("change", [
    {"review_available_time": CUTOFF + 1},
    {"maturity_time": CUTOFF + 1},
    {"record_status": "retracted"},
    {"appeal_status": "pending"},
    {"appeal_status": "overturned"},
    {"censor_flag": True},
    {"label_strength": "weak"},
])
def test_label_gates_are_preserved(tmp_path, change):
    label, vector = resolve(load(tmp_path, rows=[row([record() | change])]))
    assert not label.target_mask
    assert label.missing_reason == "no_mature_label"
    assert vector == (0.25, -0.5)


def test_future_retraction_does_not_hide_visible_label(tmp_path):
    correction = record() | {
        "record_version": 2, "record_status": "retracted",
        "review_available_time": CUTOFF + 1,
    }
    supervision = load(tmp_path, rows=[row([record(), correction])])
    assert resolve(supervision)[0].target_mask
    assert not resolve(supervision, CUTOFF + 1)[0].target_mask


def test_missing_mapping_and_conflicting_strong_labels(tmp_path):
    cfg = config()
    cfg["mappings"] = []
    label, _ = resolve(load(tmp_path, cfg))
    assert label.missing_reason == "missing_label_mapping"
    cfg = config()
    cfg["mappings"].append(cfg["mappings"][0] | {
        "label_l3": "Safe", "risk_target": 0.0,
    })
    label, _ = resolve(load(tmp_path, cfg, [row([
        record(), record() | {"label_path_id": "second", "label_l3": "Safe"},
    ])]))
    assert label.conflict_flag
    assert not label.target_mask
    assert label.missing_reason == "conflicting_strong_labels"


def test_conflicting_mapping_versions_mask_even_equal_targets(tmp_path):
    cfg = config()
    cfg["mappings"].append(cfg["mappings"][0] | {
        "label_l3": "Other", "mapping_version": "mapping-v2",
    })
    label, _ = resolve(load(tmp_path, cfg, [row([
        record(), record() | {"label_path_id": "second", "label_l3": "Other"},
    ])]))
    assert label.conflict_flag
    assert not label.target_mask


def test_label_availability_and_maturity_equal_cutoff_are_accepted(tmp_path):
    label, _ = resolve(load(tmp_path, rows=[row([record() | {
        "review_available_time": CUTOFF, "maturity_time": CUTOFF,
    }])]))
    assert label.target_mask


@pytest.mark.parametrize("field", ["maturity_time", "review_available_time", "censor_flag"])
def test_label_gate_metadata_cannot_be_defaulted(tmp_path, field):
    payload = record()
    del payload[field]
    with pytest.raises(ValueError):
        load(tmp_path, rows=[row([payload])])


def test_missing_vector_is_not_fabricated(tmp_path):
    cfg = config()
    cfg["policy_vectors"] = {}
    supervision = load(tmp_path, cfg)
    label, vector = resolve(supervision)
    assert label.target_mask
    assert vector is None
    assert supervision.policy_dim == 0


def test_empty_and_missing_user_labels_are_explicitly_masked(tmp_path):
    supervision = load(tmp_path, rows=[])
    label, _ = resolve(supervision)
    assert not label.target_mask
    assert label.missing_reason == "no_mature_label"
    supervision = load(tmp_path)
    label, _ = supervision.resolve("another-user", "FEED", DAY, CUTOFF)
    assert not label.target_mask


def test_optional_config_only_supports_unsupervised_labels(tmp_path):
    from evi_state.training.supervision_io import load_supervision

    _, labels_path = write_inputs(tmp_path, config(), [row([])])
    supervision = load_supervision(None, labels_path)
    label, vector = resolve(supervision)
    assert not label.target_mask
    assert label.missing_reason == "no_effective_policy"
    assert vector is None
    assert supervision.label_version == "unsupervised"
    assert supervision.policy_dim == 0
    _, labels_path = write_inputs(tmp_path, config(), [row()])
    with pytest.raises(ValueError):
        load_supervision(None, labels_path)


@pytest.mark.parametrize("section", ["policies", "mappings"])
def test_duplicate_registry_keys_are_rejected(tmp_path, section):
    cfg = config()
    cfg[section].append(dict(cfg[section][0]))
    if section == "mappings":
        cfg[section][-1]["risk_target"] = 0.0
    with pytest.raises(ValueError):
        load(tmp_path, cfg)


@pytest.mark.parametrize("rows", [
    [row(), row()],
    [row([record(), record()])],
    [row([record(), record() | {"maturity_time": CUTOFF + 10}])],
    [row([record(), record() | {"review_available_time": CUTOFF + 10}])],
])
def test_duplicate_or_ambiguous_label_payloads_are_rejected(tmp_path, rows):
    with pytest.raises(ValueError):
        load(tmp_path, rows=rows)


@pytest.mark.parametrize("vector", [
    [], [True], ["0.5"], [float("nan")], [float("inf")], [-float("inf")],
])
def test_invalid_vectors_are_rejected(tmp_path, vector):
    cfg = config()
    cfg["policy_vectors"]["policy-v1"] = vector
    with pytest.raises(ValueError):
        load(tmp_path, cfg)


def test_unknown_vector_policy_and_inconsistent_dimensions(tmp_path):
    cfg = config()
    cfg["policy_vectors"]["unknown"] = [1.0]
    with pytest.raises(ValueError):
        load(tmp_path, cfg)
    cfg["policies"].append(cfg["policies"][0] | {"policy_version": "unknown"})
    with pytest.raises(ValueError):
        load(tmp_path, cfg)


@pytest.mark.parametrize("section,field,value", [
    ("policies", "available_time", None),
    ("policies", "available_time", True),
    ("policies", "effective_start", 1.5),
    ("policies", "effective_end", -1),
    ("policies", "policy_text", ""),
    ("mappings", "risk_target", True),
    ("mappings", "risk_target", float("nan")),
    ("mappings", "policy_version", "unknown"),
])
def test_bad_config_fields_are_rejected(tmp_path, section, field, value):
    cfg = config()
    cfg[section][0][field] = value
    with pytest.raises(ValueError):
        load(tmp_path, cfg)


@pytest.mark.parametrize("field", ["label_version", "policy_encoder_version", "available_time"])
def test_required_versions_and_policy_availability_are_not_defaulted(tmp_path, field):
    cfg = config()
    if field == "available_time":
        del cfg["policies"][0][field]
    else:
        del cfg[field]
    with pytest.raises(ValueError):
        load(tmp_path, cfg)


@pytest.mark.parametrize("field,value", [
    ("review_available_time", True), ("maturity_time", -1),
    ("maturity_time", 4_102_444_801), ("record_version", True),
    ("record_version", 1.2), ("censor_flag", 0),
    ("label_source", []), ("record_status", "deleted"),
])
def test_bad_label_fields_are_rejected(tmp_path, field, value):
    with pytest.raises(ValueError):
        load(tmp_path, rows=[row([record() | {field: value}])])


@pytest.mark.parametrize("field,value", [
    ("date", "20260230"), ("date", "2026-10-13"), ("date", True),
    ("user_id", 123), ("business_type", "OTHER"), ("records", None),
])
def test_bad_label_rows_are_rejected(tmp_path, field, value):
    with pytest.raises(ValueError):
        load(tmp_path, rows=[row() | {field: value}])


@pytest.mark.parametrize("args", [
    ("user", "COMMENT", "20260230", CUTOFF),
    ("user", "COMMENT", DAY, True),
    ("user", "COMMENT", DAY, 1.5),
    ("user", "COMMENT", DAY, -1),
    ("user", "OTHER", DAY, CUTOFF),
])
def test_resolve_validates_arguments(tmp_path, args):
    with pytest.raises(ValueError):
        load(tmp_path).resolve(*args)


def test_overlapping_visible_policies_are_rejected_at_cutoff(tmp_path):
    cfg = config()
    cfg["policies"].append(cfg["policies"][0] | {
        "policy_version": "policy-v2", "available_time": CUTOFF + 1,
    })
    supervision = load(tmp_path, cfg)
    assert resolve(supervision)[0].target_mask
    with pytest.raises(ValueError, match="overlapping"):
        resolve(supervision, CUTOFF + 1)


def test_duplicate_json_keys_and_unknown_fields_are_rejected(tmp_path):
    from evi_state.training.supervision_io import load_supervision

    config_path, labels_path = write_inputs(tmp_path, config(), [row()])
    config_path.write_text('{"label_version":"a","label_version":"b"}')
    with pytest.raises(ValueError):
        load_supervision(config_path, labels_path)
    with pytest.raises(ValueError):
        load(tmp_path, config() | {"typo": []})
    labels_path.write_text('{"user_id":"secret","user_id":"other"}\n')
    with pytest.raises(ValueError):
        load_supervision(None, labels_path)


def cli(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-m", "evi_state.training.supervision_io", *args],
        capture_output=True, text=True, check=False,
    )


def test_cli_anchor_summary_has_counts_not_private_payloads(tmp_path):
    config_path, labels_path = write_inputs(tmp_path, config(), [row()])
    anchors = tmp_path / "anchors.jsonl"
    anchors.write_text(json.dumps({
        "user_id": "PRIVATE_USER_ID", "business_type": "COMMENT",
        "date": DAY, "as_of_time": CUTOFF,
    }) + "\n")
    result = cli("--config", str(config_path), "--labels", str(labels_path),
                 "--anchors", str(anchors))
    assert result.returncode == 0, result.stderr
    summary = json.loads(result.stdout)
    assert summary["anchors"] == 1
    assert summary["target_masks"] == {"true": 1, "false": 0}
    assert summary["missing_reasons"] == {}
    assert summary["policy_vectors_present"] == 1
    for secret in ("PRIVATE_USER_ID", "PRIVATE_LABEL_ID", "PRIVATE_POLICY_TEXT"):
        assert secret not in result.stdout + result.stderr
    anchors.write_text(json.dumps({
        "user_id": "PRIVATE_USER_ID", "business_type": "COMMENT",
        "date": DAY, "as_of_time": True,
    }) + "\n")
    result = cli("--config", str(config_path), "--labels", str(labels_path),
                 "--anchors", str(anchors))
    assert result.returncode != 0
    assert "PRIVATE_USER_ID" not in result.stdout + result.stderr


def test_cli_empty_unsupervised_and_missing_reason_counts(tmp_path):
    _, labels_path = write_inputs(tmp_path, config(), [])
    result = cli("--labels", str(labels_path))
    assert result.returncode == 0
    assert json.loads(result.stdout)["unsupervised"]
    anchors = tmp_path / "anchors.jsonl"
    anchors.write_text(json.dumps({
        "user_id": "user", "business_type": "COMMENT", "date": DAY,
        "as_of_time": CUTOFF,
    }) + "\n")
    result = cli("--labels", str(labels_path), "--anchors", str(anchors))
    assert result.returncode == 0
    summary = json.loads(result.stdout)
    assert summary["target_masks"] == {"true": 0, "false": 1}
    assert summary["missing_reasons"] == {"no_effective_policy": 1}


def test_cli_rejects_duplicate_anchors_and_invalid_json_without_payloads(tmp_path):
    config_path, labels_path = write_inputs(tmp_path, config(), [row()])
    anchors = tmp_path / "anchors.jsonl"
    payload = json.dumps({
        "user_id": "PRIVATE_USER_ID", "business_type": "COMMENT", "date": DAY,
        "as_of_time": CUTOFF,
    }) + "\n"
    anchors.write_text(payload * 2)
    result = cli("--config", str(config_path), "--labels", str(labels_path),
                 "--anchors", str(anchors))
    assert result.returncode == 1
    assert json.loads(result.stdout) == {"error": "invalid_supervision_inputs"}
    labels_path.write_text('{"PRIVATE_LABEL_ID":')
    result = cli("--config", str(config_path), "--labels", str(labels_path))
    assert result.returncode == 1
    assert "PRIVATE_LABEL_ID" not in result.stdout + result.stderr
