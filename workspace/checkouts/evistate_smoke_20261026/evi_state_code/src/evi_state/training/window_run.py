"""Independent seven-calendar-day evidence windows, without recurrent user state."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import time
from collections.abc import Iterable, Mapping
from datetime import UTC, datetime
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from .bert_sequence import BehaviorEncoder
from .ft_statistics import StatisticsEncoder

DATA_VERSION = "evistate_timefix_v1"
MODALITIES = ("behavior", "statistics", "content_text", "content_image")
STATISTICS_FEATURES = ("vv_1d", "comment_cnt_1d", "publish_cnt_1d", "like_cnt_click_1d")
HIDDEN_DIM = 16
TRAINED_MODALITIES = ("behavior", "statistics")
HEADS = ("event_head", "statistics_head")
OBJECTIVE = "masked_behavior_event_classification+masked_statistics_log1p_count_smooth_l1"


def _json_bytes(value: object) -> bytes:
    return (json.dumps(value, sort_keys=True, allow_nan=False) + "\n").encode()


def _digest(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _integer(row: Mapping, name: str) -> int:
    value = row.get(name)
    if type(value) is not int:
        raise ValueError(f"{name} must be an explicit integer")
    return value


def _text(row: Mapping, name: str) -> str:
    value = row.get(name)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a nonempty string")
    return value


def _key(row: Mapping) -> tuple[str, str, str]:
    return tuple(_text(row, name) for name in ("user_id", "business_type", "date"))


def _midnight(date: str) -> int:
    fmt = "%Y%m%d" if len(date) == 8 else "%Y-%m-%d"
    try:
        value = datetime.strptime(date, fmt).replace(tzinfo=UTC)
    except ValueError as error:
        raise ValueError("date must be YYYYMMDD or YYYY-MM-DD") from error
    if value.strftime(fmt) != date:
        raise ValueError("date must use zero-padded UTC calendar format")
    return int(value.timestamp())


def validate_window_rows(rows: Iterable[Mapping]) -> list[dict]:
    """Validate all rows; return independent groups in canonical key order.

    Statistics cover exactly [D-1 midnight, D midnight), with exclusive end.
    Missing markers are valid input but do not certify a four-modality forward.
    """
    records = []
    anchors = {}
    dimensions = {}
    for original in rows:
        if not isinstance(original, Mapping):
            raise ValueError("each window row must be an object")  # noqa: TRY004
        row = dict(original)
        key = _key(row)
        kind = row.get("kind")
        if kind not in {"anchor", "evidence", "missing"}:
            raise ValueError("kind must be anchor, evidence or missing")
        if kind == "anchor":
            if key in anchors:
                raise ValueError("duplicate anchor")
            midnight = _midnight(key[2])
            cutoff = _integer(row, "as_of_time")
            if not midnight <= cutoff < midnight + 86400:
                raise ValueError("as_of_time must be within the anchor UTC day")
            if row.get("data_version") != DATA_VERSION:
                raise ValueError("unsupported data_version")
            anchors[key] = {
                "anchor": row,
                "window_start_time": midnight - 6 * 86400,
                "as_of_time": cutoff,
                "evidence": {name: [] for name in MODALITIES},
                "missing": {},
            }
        else:
            records.append((key, row))
    if not anchors:
        raise ValueError("at least one anchor is required")
    identities = {key: set() for key in anchors}
    for key, row in records:
        if key not in anchors:
            raise ValueError("orphan row without anchor")
        window = anchors[key]
        modality = row.get("modality")
        if modality not in MODALITIES:
            raise ValueError("unsupported modality")
        if row["kind"] == "missing":
            reason = _text(row, "missing_reason")
            if modality in window["missing"]:
                raise ValueError("duplicate missing marker")
            window["missing"][modality] = reason
            continue
        evidence_id = _text(row, "evidence_id")
        _text(row, "locator")
        _text(row, "origin")
        version = row.setdefault("record_version", 1)
        if type(version) is not int or version < 1:
            raise ValueError("record_version must be a positive integer")
        identity = (evidence_id, version)
        if identity in identities[key]:
            raise ValueError("duplicate evidence ID/version within prefix")
        identities[key].add(identity)
        if row.get("record_status") != "active":
            raise ValueError("only active evidence is accepted")
        if row.get("source_version") != DATA_VERSION:
            raise ValueError("unsupported source_version")
        available = _integer(row, "available_time")
        if available > window["as_of_time"]:
            raise ValueError("evidence available after cutoff")
        values = row.get("values")
        if not isinstance(values, list) or not values:
            raise ValueError("values must be a nonempty finite numeric list")
        if any(
            type(value) not in (int, float)
            or abs(value) > torch.finfo(torch.float32).max
            or not math.isfinite(value)
            for value in values
        ):
            raise ValueError("values must be finite and representable as float32")
        dimension = len(values)
        if modality in dimensions and dimensions[modality] != dimension:
            raise ValueError("dimensions must be stable per modality across all windows")
        dimensions[modality] = dimension
        if modality in {"behavior", "content_text", "content_image"}:
            field = "event_time" if modality == "behavior" else "content_time"
            event_time = _integer(row, field)
            if not window["window_start_time"] <= event_time <= window["as_of_time"]:
                raise ValueError(f"{field} outside seven-calendar-day window")
            if available < event_time:
                raise ValueError("available_time precedes event/content time")
        if modality == "behavior":
            index = _integer(row, "event_type_index")
            vocabulary = dimension - 1
            if vocabulary < 1 or not 0 <= index < vocabulary:
                raise ValueError("event_type_index outside vocabulary")
            if values[:-1] != [float(i == index) for i in range(vocabulary)]:
                raise ValueError(
                    "behavior values must be vocabulary onehot followed by log1p(count)"
                )
            if values[-1] <= 0:
                raise ValueError("behavior log1p(count) must be positive")
        elif modality == "statistics":
            if any(value < 0 for value in values):
                raise ValueError("statistics counts must be finite and nonnegative")
            midnight = _midnight(key[2])
            start = _integer(row, "coverage_start_time")
            end = _integer(row, "coverage_end_time")
            if (
                start != midnight - 86400
                or end != midnight
                or start < window["window_start_time"]
                or end > window["as_of_time"]
            ):
                raise ValueError("statistics coverage must be full UTC D-1 within window")
            if available < end:
                raise ValueError("statistics available before coverage ends")
            feature_names = row.get("feature_names")
            if (
                dimension != 4
                or not isinstance(feature_names, (list, tuple))
                or tuple(feature_names) != STATISTICS_FEATURES
            ):
                raise ValueError("statistics require exactly the four ordered feature_names")
        else:
            for field in ("encoder_version", "model_digest", "input_digest"):
                _text(row, field)
        window["evidence"][modality].append(row)
    for window in anchors.values():
        for modality in MODALITIES:
            actual = window["evidence"][modality]
            missing = modality in window["missing"]
            if actual and missing:
                raise ValueError("missing marker conflicts with actual evidence")
            if not actual and not missing:
                raise ValueError("all four modalities must be represented")
            actual.sort(
                key=lambda row: (
                    row.get("event_time", row.get("content_time", row.get("coverage_start_time"))),
                    row["evidence_id"],
                    row["record_version"],
                )
            )
    return [anchors[key] for key in sorted(anchors)]


class _WindowModel(nn.Module):
    def __init__(self, dimensions: dict[str, int], stage: str) -> None:
        super().__init__()
        self.branches = nn.ModuleDict(
            {
                "behavior": BehaviorEncoder(dimensions["behavior"], HIDDEN_DIM, heads=2),
                "statistics": StatisticsEncoder(dimensions["statistics"], HIDDEN_DIM, heads=2),
                "content_text": nn.Linear(dimensions["content_text"], HIDDEN_DIM),
                "content_image": nn.Linear(dimensions["content_image"], HIDDEN_DIM),
            }
        )
        self.event_head = nn.Linear(HIDDEN_DIM, dimensions["behavior"] - 1)
        self.statistics_head = nn.Linear(HIDDEN_DIM, dimensions["statistics"])
        for name, parameter in self.named_parameters():
            parameter.requires_grad_(
                stage == "pretrain"
                and name.startswith(
                    ("branches.behavior.", "branches.statistics.", "event_head.", "statistics_head.")
                )
            )

    def tokens(self, modality: str, values: torch.Tensor) -> torch.Tensor:
        if modality in {"behavior", "statistics"}:
            valid = torch.ones(values.shape[:2], dtype=torch.bool, device=values.device)
            return self.branches[modality](values, valid).tokens
        return self.branches[modality](values)


def _parameter_hash(model: nn.Module) -> str:
    hashes = {}
    for name, value in model.state_dict().items():
        value = value.detach().cpu().contiguous()
        hashes[name] = _digest(
            str((tuple(value.shape), str(value.dtype))).encode() + value.numpy().tobytes()
        )
    return _digest(_json_bytes(hashes))


def _snapshot(model: nn.Module) -> dict[str, torch.Tensor]:
    return {name: value.detach().cpu().clone() for name, value in model.named_parameters()}


def _changes(before: dict[str, torch.Tensor], model: nn.Module) -> dict[str, int]:
    counts = dict.fromkeys((*MODALITIES, *HEADS), 0)
    for name, value in model.named_parameters():
        if not torch.equal(before[name], value.detach().cpu()):
            branch = name.split(".")[1] if name.startswith("branches.") else name.split(".")[0]
            counts[branch] += 1
    return counts


def _synchronize(device: str) -> None:
    if device == "cuda":
        torch.cuda.synchronize()
    elif device == "mps":
        torch.mps.synchronize()


def _publish(destination: Path, result: dict, model: nn.Module, dimensions: dict) -> None:
    """Reserve a new directory; a manifest written last is the completion marker."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.mkdir(mode=0o700)
    summary = {key: value for key, value in result.items() if key != "representation_tokens"}
    artifacts = {
        "summary.json": _json_bytes(summary),
        "representation_tokens.jsonl": b"".join(
            _json_bytes(row) for row in result["representation_tokens"]
        ),
    }
    for name, content in artifacts.items():
        with (destination / name).open("xb") as stream:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
    with (destination / "checkpoint.pt").open("xb") as stream:
        torch.save(
            {
                "state_dict": {
                    name: value.detach().cpu() for name, value in model.state_dict().items()
                },
                "dimensions": dimensions,
                "hidden_dim": HIDDEN_DIM,
                "seed": result["seed"],
                "input_digest": result["input_digest"],
                "model_hash": result["model_hash"],
                "data_version": DATA_VERSION,
                "stage": result["stage"],
                "objective": result["objective"],
            },
            stream,
        )
        stream.flush()
        os.fsync(stream.fileno())
    hashes = {
        name: _digest((destination / name).read_bytes()) for name in (*artifacts, "checkpoint.pt")
    }
    manifest = {
        "format_version": 1,
        "status": "complete",
        "artifact_sha256": hashes,
        "input_digest": result["input_digest"],
        "model_hash": result["model_hash"],
        "data_version": DATA_VERSION,
        "reuse_binding": "exact input digest and model hash; no online snapshot or user state",
    }
    with (destination / "manifest.json").open("xb") as stream:
        stream.write(_json_bytes(manifest))
        stream.flush()
        os.fsync(stream.fileno())


def run_window(
    rows: Iterable[Mapping],
    *,
    output_dir: str | Path | None = None,
    stage: str = "forward",
    steps: int = 1,
    device: str = "cpu",
    seed: int = 42,
    max_samples: int = 1,
    input_digest: str | None = None,
) -> dict:
    """Run every supplied anchor or fail; never truncate to max_samples.

    The API digest covers canonical original JSON rows. The CLI binds exact bytes.
    Provided media vectors are inputs; this runner does not load or train Qwen3-VL.
    """
    started = time.perf_counter()
    if stage not in {"forward", "pretrain"}:
        raise ValueError("stage must be forward or pretrain")
    if type(steps) is not int or not 1 <= steps <= 100:
        raise ValueError("steps must be 1..100")
    if type(max_samples) is not int or not 1 <= max_samples <= 10:
        raise ValueError("max_samples must be 1..10")
    if type(seed) is not int or not 0 <= seed < 2**63:
        raise ValueError("seed must be an integer in 0..2**63-1")
    if device not in {"cpu", "cuda", "mps"}:
        raise ValueError("device must be cpu, cuda or mps")
    if (
        device == "cuda"
        and not torch.cuda.is_available()
        or device == "mps"
        and not torch.backends.mps.is_available()
    ):
        raise ValueError("requested device is unavailable")
    destination = Path(output_dir) if output_dir is not None else None
    if destination is not None and os.path.lexists(destination):
        raise FileExistsError("output directory already exists")
    records = list(rows)
    windows = validate_window_rows(records)
    if len(windows) > max_samples:
        raise ValueError("input exceeds max_samples; explicitly authorize a larger bound")
    if any(window["missing"] for window in windows):
        raise ValueError(
            "incomplete four-modality window: actual evidence required in every modality"
        )
    dimensions = {name: len(windows[0]["evidence"][name][0]["values"]) for name in MODALITIES}
    vocabulary = dimensions["behavior"] - 1
    if stage == "pretrain" and vocabulary < 2:
        raise ValueError("masked behavior pretraining requires vocabulary >= 2")
    digest = input_digest or _digest(b"".join(_json_bytes(row) for row in records))
    if (
        not isinstance(digest, str)
        or len(digest) != 64
        or any(character not in "0123456789abcdef" for character in digest)
    ):
        raise ValueError("input_digest must be a SHA256 hex digest")
    validated = time.perf_counter()
    torch.manual_seed(seed)
    model = _WindowModel(dimensions, stage).to(device)
    initial = _snapshot(model)
    initial_hash = _parameter_hash(model)
    inputs = [
        {
            name: torch.tensor(
                [row["values"] for row in window["evidence"][name]],
                dtype=torch.float32,
                device=device,
            ).unsqueeze(0)
            for name in MODALITIES
        }
        for window in windows
    ]
    for tensors in inputs:
        tensors["statistics"] = tensors["statistics"].log1p()
    _synchronize(device)
    setup_done = time.perf_counter()
    training_steps = []
    optimizer_steps = 0
    if stage == "pretrain":
        optimizer = torch.optim.Adam(
            [parameter for parameter in model.parameters() if parameter.requires_grad], lr=1e-3
        )
        for step in range(steps):
            before = _snapshot(model)
            optimizer.zero_grad(set_to_none=True)
            behavior_losses, statistics_losses, masked, masked_statistics = [], [], [], []
            for index, (window, tensors) in enumerate(zip(windows, inputs, strict=True)):
                values = tensors["behavior"].clone()
                count = values.shape[1]
                mask_seed = int(
                    _digest(_json_bytes([seed, step, _key(window["anchor"])]))[:16], 16
                ) % (2**63)
                generator = torch.Generator().manual_seed(mask_seed)
                positions = torch.randperm(count, generator=generator)[
                    : max(1, math.ceil(count * 0.15))
                ]
                targets = torch.tensor(
                    [
                        window["evidence"]["behavior"][position]["event_type_index"]
                        for position in positions.tolist()
                    ],
                    device=device,
                    dtype=torch.long,
                )
                positions = positions.to(device)
                values[0, positions, :vocabulary] = 0
                tokens = model.tokens("behavior", values)
                behavior_losses.append(
                    F.cross_entropy(model.event_head(tokens[0, positions]), targets)
                )
                masked.append(
                    {
                        "sample_index": index,
                        "positions": positions.cpu().tolist(),
                        "target_onehot_removed": True,
                    }
                )
                values = tensors["statistics"].clone()
                feature_count = values.shape[-1]
                cell_count = values.shape[1] * feature_count
                cells = torch.randperm(cell_count, generator=generator)[
                    : max(1, math.ceil(cell_count * 0.15))
                ].to(device)
                positions = cells // feature_count
                features = cells % feature_count
                targets = values[0, positions, features].clone()
                values[0, positions, features] = 0
                tokens = model.tokens("statistics", values)
                predictions = model.statistics_head(tokens)[0, positions, features]
                statistics_losses.append(F.smooth_l1_loss(predictions, targets))
                masked_statistics.append(
                    {
                        "sample_index": index,
                        "positions": positions.cpu().tolist(),
                        "feature_indices": features.cpu().tolist(),
                        "feature_names": [STATISTICS_FEATURES[i] for i in features.cpu().tolist()],
                        "target_values_removed": True,
                    }
                )
            behavior_loss = torch.stack(behavior_losses).mean()
            statistics_loss = torch.stack(statistics_losses).mean()
            if (
                not bool(torch.isfinite(behavior_loss))
                or float(behavior_loss.detach()) <= 0
                or not bool(torch.isfinite(statistics_loss))
                or float(statistics_loss.detach()) < 0
            ):
                raise FloatingPointError("masked losses must be finite with valid ranges")
            loss = behavior_loss + statistics_loss
            if not bool(torch.isfinite(loss)):
                raise FloatingPointError("combined masked loss must be finite")
            loss.backward()
            gradient_counts = {}
            for name in (*TRAINED_MODALITIES, *HEADS):
                branch = model.branches[name] if name in TRAINED_MODALITIES else getattr(model, name)
                gradients = [parameter.grad for parameter in branch.parameters()]
                if any(
                    gradient is None or not bool(torch.isfinite(gradient).all())
                    for gradient in gradients
                ):
                    raise FloatingPointError(f"missing or nonfinite {name} gradients")
                gradient_counts[name] = sum(bool((gradient != 0).any()) for gradient in gradients)
                if not gradient_counts[name]:
                    raise FloatingPointError(f"all {name} gradients are zero")
            optimizer.step()
            optimizer_steps += 1
            if not all(bool(torch.isfinite(parameter).all()) for parameter in model.parameters()):
                raise FloatingPointError(
                    "optimizer produced nonfinite parameters; nothing published"
                )
            changed = _changes(before, model)
            if any(not changed[name] for name in (*TRAINED_MODALITIES, *HEADS)) or any(
                changed[name] for name in MODALITIES[2:]
            ):
                raise RuntimeError("a target branch/head did not update or a frozen branch changed")
            training_steps.append(
                {
                    "step": step + 1,
                    "loss": float(loss.detach()),
                    "behavior_loss": float(behavior_loss.detach()),
                    "statistics_loss": float(statistics_loss.detach()),
                    "finite_gradients": True,
                    "gradient_nonzero_parameter_counts": gradient_counts,
                    "optimizer_stepped": True,
                    "changed_behavior_parameter_count": changed["behavior"],
                    "changed_statistics_parameter_count": changed["statistics"],
                    "changed_head_parameters": {name: changed[name] for name in HEADS},
                    "masked_positions": masked,
                    "masked_statistics": masked_statistics,
                }
            )
    _synchronize(device)
    training_done = time.perf_counter()
    model.eval()
    tokens_out = []
    with torch.no_grad():
        for window, tensors in zip(windows, inputs, strict=True):
            for modality in MODALITIES:
                tokens = model.tokens(modality, tensors[modality])[0]
                if not bool(torch.isfinite(tokens).all()):
                    raise FloatingPointError("nonfinite representation tokens; nothing published")
                for row, token in zip(window["evidence"][modality], tokens, strict=True):
                    tokens_out.append(
                        dict(
                            row,
                            token=token.cpu().tolist(),
                            window_start_time=window["window_start_time"],
                            as_of_time=window["as_of_time"],
                            window_input_digest=digest,
                        )
                    )
    model_hash = _parameter_hash(model)
    for row in tokens_out:
        row.setdefault("input_digest", digest)
        row["model_hash"] = model_hash
    changed = _changes(initial, model)
    _synchronize(device)
    finished = time.perf_counter()
    result = {
        "status": "updated" if optimizer_steps else "forward-only",
        "stage": stage,
        "seed": seed,
        "max_samples": max_samples,
        "sample_count": len(windows),
        "optimizer_steps": optimizer_steps,
        "changed_parameter_count": sum(changed.values()),
        "changed_parameters_by_modality": {name: changed[name] for name in MODALITIES},
        "changed_head_parameter_count": sum(changed[name] for name in HEADS),
        "changed_head_parameters": {name: changed[name] for name in HEADS},
        "finite_gradients": True if optimizer_steps else None,
        "loss_finite": True if optimizer_steps else None,
        "training_steps": training_steps,
        "objective": OBJECTIVE if optimizer_steps else None,
        "input_digest": digest,
        "model_hash": model_hash,
        "initial_model_hash": initial_hash,
        "encoder_initialization": "fixed-seed local weights, not pretrained",
        "behavior_encoder": "transformers==4.57.6 BertModel; BERT4Rec-style event Cloze",
        "behavior_contract_status": "event IDs and positions; internal context mapping pending",
        "statistics_encoder": "rtdl-revisiting-models==0.0.2 FTTransformer; six blocks",
        "statistics_contract_status": "four-count engineering fixture; TIBMLLM mapping pending",
        "tibmllm_contrastive_pretraining_connected": False,
        "frozen_modalities": list(MODALITIES[2:] if optimizer_steps else MODALITIES),
        "pretrained_modalities": list(TRAINED_MODALITIES) if optimizer_steps else [],
        "media_features": (
            "provided local vectors; formal media encoder is Qwen3-VL, "
            "not loaded or trained by this runner"
        ),
        "inputs_by_modality": {
            name: {
                "rows": sum(len(window["evidence"][name]) for window in windows),
                "dimension": dimensions[name],
                "hidden_dimension": HIDDEN_DIM,
            }
            for name in MODALITIES
        },
        "input_row_count": len(records),
        "output_token_count": len(tokens_out),
        "windows": [
            {
                **{name: window["anchor"][name] for name in ("user_id", "business_type", "date")},
                "window_start_time": window["window_start_time"],
                "as_of_time": window["as_of_time"],
                "data_version": DATA_VERSION,
            }
            for window in windows
        ],
        "representation_tokens": tokens_out,
        "resources": {
            "device": device,
            "torch_version": str(torch.__version__),
            "validation_seconds": validated - started,
            "setup_seconds": setup_done - validated,
            "training_seconds": training_done - setup_done,
            "forward_seconds": finished - training_done,
            "wall_seconds": finished - started,
            "wall_scope": "validation, setup, training and forward; excludes publication",
        },
        "independent_windows": True,
        "recurrent_user_state": False,
        "future_targets": False,
        "risk_labels": False,
        "policy_input": False,
        "research_generalization_evaluated": False,
    }
    if destination is not None:
        _publish(destination, result, model, dimensions)
    return result


def main(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--stage", choices=("forward", "pretrain"), default="forward")
    parser.add_argument("--steps", type=int, default=1)
    parser.add_argument("--device", choices=("cpu", "cuda", "mps"), default="cpu")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-samples", type=int, default=1)
    args = parser.parse_args(argv)
    if os.path.lexists(args.output_dir):
        raise FileExistsError("output directory already exists")
    content = args.input.read_bytes()
    rows = []
    for line_number, line in enumerate(content.splitlines(), 1):
        try:
            rows.append(json.loads(line))
        except (ValueError, UnicodeDecodeError) as error:
            raise ValueError(f"invalid JSONL at line {line_number}") from error
    result = run_window(
        rows,
        output_dir=args.output_dir,
        stage=args.stage,
        steps=args.steps,
        device=args.device,
        seed=args.seed,
        max_samples=args.max_samples,
        input_digest=_digest(content),
    )
    print(json.dumps({name: result[name] for name in ("status", "optimizer_steps", "model_hash")}))
    return result


if __name__ == "__main__":
    main()


__all__ = ["main", "run_window", "validate_window_rows"]
