"""Bounded local engineering runs on normalized, already-encoded evidence."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import tempfile
import time
from dataclasses import fields, replace
from pathlib import Path

import torch
import torch.nn.functional as F

from .batching import SequenceBatch
from .model import EviStateModel, ModelOutput
from .trainer import Trainer

MAX_STEPS = 100
STATE_VERSION = "four-slot-state-v1"


def _digest(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _json_bytes(value: object) -> bytes:
    return (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()


def _tensor_hash(value: torch.Tensor) -> str:
    value = value.detach().cpu().contiguous()
    return _digest(
        str((tuple(value.shape), value.dtype)).encode()
        + value.reshape(-1).view(torch.uint8).numpy().tobytes()
    )


def _parameter_hash(model: torch.nn.Module, *, representation: bool = False) -> str:
    entries = {
        name: _tensor_hash(value)
        for name, value in model.state_dict().items()
        if not representation or not name.startswith("detector.")
    }
    return _digest(_json_bytes(entries))


def _parameters(model: EviStateModel) -> dict[str, str]:
    return {name: _tensor_hash(value) for name, value in model.named_parameters()}


def _select(batch: SequenceBatch, indices: list[int]) -> SequenceBatch:
    """Slice tensors and every parallel metadata axis, not just label masks."""
    values = {}
    for field in fields(batch):
        value = getattr(batch, field.name)
        if isinstance(value, torch.Tensor):
            values[field.name] = value[indices]
        elif isinstance(value, dict):
            values[field.name] = {
                name: item[indices]
                if isinstance(item, torch.Tensor)
                else tuple(item[index] for index in indices)
                for name, item in value.items()
            }
        else:
            values[field.name] = tuple(value[index] for index in indices)
    return replace(batch, **values)


def _mask_counts(batch: SequenceBatch) -> dict[str, object]:
    return {
        "supervised_days": int((batch.label_mask & ~batch.burn_in_mask).sum()),
        "label_days": int(batch.label_mask.sum()),
        "burn_in_days": int(batch.burn_in_mask.sum()),
        "policy_days": int(batch.policy_mask.any(-1).sum()),
        "evidence_records": {name: int(mask.sum()) for name, mask in batch.modality_masks.items()},
        "future_target_days": {
            name: int(batch.modality_masks[name][:, 1:].any(-1).sum())
            for name in ("behavior", "content_text", "content_image")
        },
    }


def _validate_batch(batch: SequenceBatch, *, stage: str) -> None:
    if not batch.user_ids or batch.sequence_length < 1:
        raise ValueError("a nonempty sequence batch is required")
    # Trainer's negative exclusion uses row identity and day indices.
    if stage in {"pretrain", "two-stage"} and len(set(batch.user_ids)) != len(batch.user_ids):
        raise ValueError("pretraining requires one sequence per user to avoid false negatives")
    if batch.cutoff_times.shape != batch.targets.shape:
        raise ValueError("cutoff and target axes must align")
    business_days = batch.cutoff_times // 86_400
    if batch.sequence_length > 1 and not bool(
        (business_days[:, 1:] - business_days[:, :-1] == 1).all()
    ):
        raise ValueError("Trainer requires consecutive daily cutoffs for the day gap")
    for name, values in batch.modality_tokens.items():
        mask = batch.modality_masks[name]
        if not bool(torch.isfinite(values).all()):
            raise ValueError("encoded evidence must be finite")
        if bool((mask & (batch.available_times[name] > batch.cutoff_times[..., None])).any()):
            raise ValueError("evidence is available after its cutoff")
        for row, day, record in mask.nonzero().tolist():
            if (
                not batch.evidence_ids[name][row][day][record]
                or not (batch.locators[name][row][day][record])
            ):
                raise ValueError("present evidence requires evidence IDs and locators")
    valid = batch.label_mask & ~batch.burn_in_mask
    if stage in {"policy", "two-stage"} and bool(valid.any()):
        if not bool(batch.policy_mask.any(-1)[valid].all()):
            raise ValueError("supervised days require valid policy tokens")
        if not bool(torch.isfinite(batch.policy_tokens).all()):
            raise ValueError("policy tokens must be finite")
        targets = batch.targets[valid]
        if not bool((torch.isfinite(targets) & (targets >= 0) & (targets <= 1)).all()):
            raise ValueError("supervised targets must be finite probabilities")


def _train_stage(
    model: EviStateModel, batch: SequenceBatch, *, stage: str, steps: int, gap: int
) -> dict[str, object]:
    before = _parameters(model)
    target_before = _parameter_hash(model.future_target_artifact)
    trainer = Trainer(model, stage=stage, learning_rate=1e-3, negative_min_gap_days=gap)
    optimizer_steps = 0

    def stepped(*_args: object) -> None:
        nonlocal optimizer_steps
        optimizer_steps += 1

    records = []
    handle = trainer.optimizer.register_step_post_hook(stepped)
    try:
        for _ in range(steps):
            prior = _parameters(model)
            previous_steps = optimizer_steps
            record = trainer.train_step(batch)
            if not record["finite"] or not all(
                parameter.grad is None or bool(torch.isfinite(parameter.grad).all())
                for parameter in model.parameters()
            ):
                raise FloatingPointError("nonfinite training gradients or losses")
            current = _parameters(model)
            changed = sum(prior[name] != current[name] for name in prior)
            record.update(
                optimizer_stepped=optimizer_steps > previous_steps,
                changed_parameters=changed,
                status="updated" if changed else "not-trained",
            )
            records.append(record)
    finally:
        handle.remove()
    if not all(bool(torch.isfinite(value).all()) for value in model.parameters()):
        raise FloatingPointError("nonfinite parameters after training")
    if target_before != _parameter_hash(model.future_target_artifact):
        raise RuntimeError("frozen future target artifact changed")
    after = _parameters(model)
    changed = sum(before[name] != after[name] for name in before)
    return {
        "status": "updated" if changed else "not-trained",
        "optimizer_steps": optimizer_steps,
        "changed_parameters": changed,
        "finite_gradients": True,
        "gradient_users": len(set(batch.user_ids)),
        "gradient_sequences": len(batch.user_ids),
        "holdout_users_in_gradients": 0,
        "steps": records,
    }


def _policy_isolation(model: EviStateModel, batch: SequenceBatch) -> dict[str, object]:
    count = int(batch.policy_mask.sum())
    if not count:
        return {"status": "not-evaluated", "reason": "no valid policy tokens"}
    if not bool(torch.isfinite(batch.policy_tokens).all()):
        raise ValueError("policy isolation requires finite policy tokens")
    perturbed = replace(
        batch,
        policy_tokens=batch.policy_tokens
        + batch.policy_mask[..., None].to(batch.policy_tokens.dtype),
    )
    model.eval()
    with torch.no_grad():
        first = model(batch, stage="policy")
        second = model(perturbed, stage="policy")
    equal = torch.equal(first.state, second.state)
    if not equal:
        raise RuntimeError("policy perturbation changed representation state")
    return {
        "status": "checked",
        "state_equal": equal,
        "state_hash": _tensor_hash(first.state),
        "valid_tokens_perturbed": count,
        "detector_logits_changed": not torch.equal(first.risk_logit, second.risk_logit),
        "interpretation": "information-flow check only, not cross-policy generalization",
    }


def _risk_metrics(output: ModelOutput, batch: SequenceBatch, indices: list[int]) -> object:
    if output.risk_logit is None or not indices:
        return None
    logits = output.risk_logit[indices]
    targets = batch.targets[indices]
    valid = (batch.label_mask & ~batch.burn_in_mask)[indices]
    count = int(valid.sum())
    if not count:
        return None
    loss = float(F.binary_cross_entropy_with_logits(logits[valid], targets[valid]))
    if not math.isfinite(loss):
        raise FloatingPointError("nonfinite evaluation loss")
    return {"count": count, "binary_cross_entropy": loss}


def _trace(batch: SequenceBatch, output: ModelOutput, model_hash: str) -> dict[str, object]:
    sequences = []
    for row, user_id in enumerate(batch.user_ids):
        prefix = []
        days = []
        for day in range(batch.sequence_length):
            evidence = []
            for name, mask in batch.modality_masks.items():
                for record in mask[row, day].nonzero().flatten().tolist():
                    evidence.append(
                        {
                            "modality": name,
                            "evidence_id": batch.evidence_ids[name][row][day][record],
                            "locator": batch.locators[name][row][day][record],
                            "available_time": int(batch.available_times[name][row, day, record]),
                            "encoded_values_hash": _tensor_hash(
                                batch.modality_tokens[name][row, day, record]
                            ),
                        }
                    )
            prefix.append(
                {
                    "cutoff": int(batch.cutoff_times[row, day]),
                    "evidence": evidence,
                    "missing_reasons": {
                        name: reasons[row][day] for name, reasons in batch.missing_reasons.items()
                    },
                }
            )
            days.append(
                {
                    "cutoff": int(batch.cutoff_times[row, day]),
                    "evidence": evidence,
                    "evidence_prefix_hash": _digest(_json_bytes(prefix)),
                    "state_hash": _tensor_hash(output.state[row, day]),
                    "state": output.state[row, day].cpu().tolist(),
                }
            )
        sequences.append(
            {
                "user_hash": _digest(user_id.encode()),
                "data_version": batch.data_versions[row],
                "label_version": batch.label_versions[row],
                "days": days,
            }
        )
    return {
        "kind": "engineering-state-trace",
        "model_hash": model_hash,
        "state_version_hash": _digest(STATE_VERSION.encode()),
        "future_target_version_hash": _digest(output.future_target_version.encode()),
        "sequences": sequences,
    }


def _publish(
    output_dir: Path,
    result: dict[str, object],
    trace: dict[str, object],
    model: EviStateModel,
    input_hashes: dict[str, str],
) -> None:
    """Publish complete files without replacement; manifest is the commit marker."""
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".real-run-", dir=output_dir.parent) as temporary:
        staging = Path(temporary)
        stage_rows = "\n".join(
            f"| {name} | {record['status']} | {record['optimizer_steps']} | "
            f"{record['changed_parameters']} |"
            for name, record in result["stages"].items()
        )
        limitations = result["input_summary"].get("known_limitations", [])
        approved_pic = "COMMENT Pic count discrepancy accepted for this engineering run"
        limitation_note = approved_pic + ".\n\n" if approved_pic in limitations else ""
        report = (
            "# Local EviState Engineering Run\n\n"
            f"Mode: `{result['mode']}`. Stage: `{result['stage']}`. "
            f"Status: `{result['status']}`.\n\n"
            f"Train users: {result['split']['train_users']}. "
            f"Holdout users: {result['split']['holdout_users']}.\n\n"
            f"Scope: `{result['split']['scope']}`. "
            "No cross-policy or research generalization claim is made.\n\n"
            f"Wall seconds: {result['resources']['wall_seconds']:.6f}. "
            f"Peak GPU allocated bytes: {result['resources']['peak_gpu_memory_bytes']}.\n\n"
            "| Stage | Status | Optimizer Steps | Changed Parameters |\n"
            "| --- | --- | --- | --- |\n"
            f"{stage_rows}\n\n"
            f"Recorded input limitations: {len(limitations)}.\n\n"
            f"{limitation_note}"
            "See results.json for mask counts, losses, actual optimizer steps and changes. "
            "Zero-loss runs are not trained. Forward-only runs report no risk metrics.\n\n"
            "Model and frozen targets start from seed-initialized local weights; "
            "pinning a target version does not certify an externally trained artifact.\n\n"
            "Sensitive evidence references are confined to trace.json. "
            "Treat that file as restricted local data. Manifest hashes verify file contents, "
            "not model quality. A run is published only when manifest.json exists.\n"
        )
        artifacts = {
            "results.json": _json_bytes(result),
            "trace.json": _json_bytes(trace),
            "report.md": report.encode(),
        }
        for name, content in artifacts.items():
            with (staging / name).open("xb") as stream:
                stream.write(content)
                stream.flush()
                os.fsync(stream.fileno())
        with (staging / "model.pt").open("xb") as stream:
            torch.save(
                {name: value.detach().cpu() for name, value in model.state_dict().items()}, stream
            )
            stream.flush()
            os.fsync(stream.fileno())
        hashes = {name: _digest((staging / name).read_bytes()) for name in (*artifacts, "model.pt")}
        manifest = {
            "format_version": 1,
            "status": "published",
            "artifact_sha256": hashes,
            "input_sha256": input_hashes,
            "model_hash": result["model_hash"],
            "input_summary": result["input_summary"],
        }
        with (staging / "manifest.json").open("xb") as stream:
            stream.write(_json_bytes(manifest))
            stream.flush()
            os.fsync(stream.fileno())
        # Exclusive directory reservation also closes the preflight/compute race.
        output_dir.mkdir(mode=0o700)
        for name in (*hashes, "manifest.json"):
            os.link(staging / name, output_dir / name)


def _safe_version(value: str) -> str:
    if re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.:@+-]{0,159}", value):
        return value
    return "sha256:" + _digest(value.encode())


def _safe_summary(summary: dict[str, object]) -> dict[str, object]:
    """Retain known reconciliation counts, never free-form source text."""
    result = {
        name: summary[name]
        for name in ("sample_count", "distinct_user_count", "supervised_post_burn_in_count")
        if type(summary.get(name)) is int
    }
    for name in (
        "prefix_record_counts",
        "model_input_record_counts",
        "dimensions",
        "business_counts",
    ):
        values = summary.get(name)
        if isinstance(values, dict):
            result[name] = {
                key: value
                for key, value in values.items()
                if key
                in {"behavior", "statistics", "content_text", "content_image", "COMMENT", "FEED"}
                and type(value) is int
            }
    for name in ("data_version", "sample_version"):
        if isinstance(summary.get(name), str):
            result[name] = _safe_version(summary[name])
    encoder_versions = summary.get("encoder_versions")
    if isinstance(encoder_versions, dict):
        result["encoder_versions"] = {
            name: [_safe_version(version) for version in versions if isinstance(version, str)]
            for name, versions in encoder_versions.items()
            if name in {"content_text", "content_image"} and isinstance(versions, list)
        }
    dates = summary.get("dates")
    if isinstance(dates, list):
        result["dates"] = [
            date for date in dates if isinstance(date, str) and re.fullmatch(r"[0-9]{8}", date)
        ]
    limitations = summary.get("known_limitations")
    if isinstance(limitations, list):
        approved = "COMMENT Pic count discrepancy accepted for this engineering run"
        result["known_limitations"] = [
            value if value == approved else "input limitation sha256:" + _digest(value.encode())
            for value in limitations
            if isinstance(value, str)
        ]
    missing = summary.get("source_missing_reasons")
    if isinstance(missing, dict):
        result["source_missing_counts_by_reason_hash"] = {
            _digest(reason.encode()): count
            for reason, count in missing.items()
            if isinstance(reason, str) and type(count) is int
        }
    return result


def run_batch(
    batch: SequenceBatch,
    *,
    output_dir: str | Path | None = None,
    mode: str = "p",
    stage: str = "forward",
    seed: int = 42,
    steps: int = 1,
    device: str = "cpu",
    future_target_version: str | None = None,
    negative_min_gap_days: int = 7,
    input_hashes: dict[str, str] | None = None,
    input_summary: dict[str, object] | None = None,
) -> dict[str, object]:
    """Run a direct batch; optionally publish a new local artifact directory."""
    if mode not in {"p", "c2"} or stage not in {"forward", "pretrain", "policy", "two-stage"}:
        raise ValueError("invalid mode or stage")
    if not 1 <= steps <= MAX_STEPS or negative_min_gap_days < 1:
        raise ValueError("steps must be 1..100 and negative_min_gap_days must be positive")
    if stage in {"pretrain", "two-stage"} and not (
        future_target_version and future_target_version.strip()
    ):
        raise ValueError("pretraining requires an explicit pinned future_target_version")
    if device not in {"cpu", "cuda"} or (device == "cuda" and not torch.cuda.is_available()):
        raise ValueError("requested device is not available")
    destination = Path(output_dir) if output_dir is not None else None
    if destination is not None and os.path.lexists(destination):
        raise FileExistsError("output directory already exists")
    _validate_batch(batch, stage=stage)
    started = time.perf_counter()
    torch.manual_seed(seed)
    if device == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    batch = batch.to(device)
    users = sorted(set(batch.user_ids), key=lambda user: _digest(f"{seed}:{user}".encode()))
    train_count = len(users) * 9 // 10 if len(users) >= 10 else len(users)
    train_users = set(users[:train_count])
    train_indices = [i for i, user in enumerate(batch.user_ids) if user in train_users]
    holdout_indices = [i for i, user in enumerate(batch.user_ids) if user not in train_users]
    train_batch = _select(batch, train_indices)
    split = {
        "scope": "user-disjoint-engineering-holdout" if holdout_indices else "engineering-only",
        "train_users": train_count,
        "holdout_users": len(users) - train_count,
        "train_sequences": len(train_indices),
        "holdout_sequences": len(holdout_indices),
        "train_user_hashes": [_digest(user.encode()) for user in users[:train_count]],
        "holdout_user_hashes": [_digest(user.encode()) for user in users[train_count:]],
        "train_masks": _mask_counts(train_batch),
        "holdout_masks": _mask_counts(_select(batch, holdout_indices)),
    }
    model = EviStateModel(
        modality_dims={name: value.shape[-1] for name, value in batch.modality_tokens.items()},
        policy_dim=batch.policy_tokens.shape[-1],
        hidden_dim=16,
        heads=2,
        mode=mode,
        future_target_version=future_target_version or "local-untrained-target-v1",
    ).to(device)
    stages = {}
    checks = None
    for current_stage in (
        ("pretrain", "policy") if stage == "two-stage" else () if stage == "forward" else (stage,)
    ):
        representation_before = _parameter_hash(model, representation=True)
        stages[current_stage] = _train_stage(
            model, train_batch, stage=current_stage, steps=steps, gap=negative_min_gap_days
        )
        if stage == "two-stage" and current_stage == "policy":
            representation_after = _parameter_hash(model, representation=True)
            if representation_before != representation_after:
                raise RuntimeError("policy training changed frozen representation parameters")
            checks = {
                "representation_hash_before": representation_before,
                "representation_hash_after": representation_after,
                "frozen_representation": True,
                "policy_isolation": _policy_isolation(model, batch),
                "generalization_evaluated": False,
            }
    model.eval()
    with torch.no_grad():
        evaluate_risk = stage in {"policy", "two-stage"} and bool(
            (batch.label_mask & ~batch.burn_in_mask).any()
        )
        output = model(batch, stage="policy" if evaluate_risk else "pretrain")
    if not bool(torch.isfinite(output.state).all()):
        raise FloatingPointError("nonfinite forward state")
    risk_metrics = (
        {
            "train": _risk_metrics(output, batch, train_indices),
            "holdout": _risk_metrics(output, batch, holdout_indices),
            "interpretation": "within-input-policy engineering loss only",
        }
        if evaluate_risk
        else None
    )
    model_hash = _parameter_hash(model)
    trace = _trace(batch, output, model_hash)
    if device == "cuda":
        torch.cuda.synchronize()
    result = {
        "mode": mode,
        "stage": stage,
        "seed": seed,
        "steps_per_stage": steps,
        "status": "updated"
        if any(record["changed_parameters"] for record in stages.values())
        else "not-trained",
        "negative_min_gap_days": negative_min_gap_days,
        "future_target_version": _safe_version(model.future_target_artifact.version),
        "target_initialization": "seed-initialized frozen local artifact",
        "future_target_horizon_days": 1,
        "future_target_hash": _parameter_hash(model.future_target_artifact),
        "model_hash": model_hash,
        "state_hash": _tensor_hash(output.state),
        "state_version_hash": _digest(STATE_VERSION.encode()),
        "split": split,
        "stages": stages,
        "two_stage_checks": checks,
        "risk_metrics": risk_metrics,
        "input_summary": _safe_summary(input_summary or {}),
        "resources": {
            "wall_seconds": time.perf_counter() - started,
            "wall_scope": "model setup, training, evaluation and trace; excludes loading/publication",
            "peak_gpu_memory_bytes": torch.cuda.max_memory_allocated()
            if device == "cuda"
            else None,
            "device": device,
            "torch_version": str(torch.__version__),
        },
    }
    if destination is not None:
        _publish(destination, result, trace, model, input_hashes or {})
    return result


def main(argv: list[str] | None = None) -> dict[str, object]:
    """Load parent-owned adapters only at the CLI boundary."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--mode", choices=("p", "c2"), default="p")
    parser.add_argument(
        "--stage", choices=("forward", "pretrain", "policy", "two-stage"), default="forward"
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=1)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--supervision-config", type=Path)
    parser.add_argument("--labels", type=Path)
    parser.add_argument("--future-target-version")
    parser.add_argument("--negative-min-gap-days", type=int, default=7)
    args = parser.parse_args(argv)
    if not 1 <= args.steps <= MAX_STEPS or args.negative_min_gap_days < 1:
        parser.error("--steps must be 1..100 and --negative-min-gap-days must be positive")
    if args.stage in {"pretrain", "two-stage"} and not args.future_target_version:
        parser.error("pretraining requires --future-target-version")
    if bool(args.supervision_config) != bool(args.labels):
        parser.error("--supervision-config and --labels must be supplied together")
    if os.path.lexists(args.output_dir):
        raise FileExistsError("output directory already exists")
    paths = {"input": args.input}
    if args.labels:
        paths.update(supervision_config=args.supervision_config, labels=args.labels)
    hashes = {name: _digest(path.read_bytes()) for name, path in paths.items()}
    from .real_data import prepare_batch

    supervision = None
    if args.labels:
        from .supervision_io import load_supervision

        supervision = load_supervision(args.supervision_config, args.labels)
    batch, summary = prepare_batch(args.input, supervision=supervision)
    if hashes != {name: _digest(path.read_bytes()) for name, path in paths.items()}:
        raise RuntimeError("input files changed during loading")
    result = run_batch(
        batch,
        output_dir=args.output_dir,
        mode=args.mode,
        stage=args.stage,
        seed=args.seed,
        steps=args.steps,
        device=args.device,
        future_target_version=args.future_target_version,
        negative_min_gap_days=args.negative_min_gap_days,
        input_hashes=hashes,
        input_summary=summary,
    )
    print(json.dumps({"status": result["status"], "model_hash": result["model_hash"]}))
    return result


if __name__ == "__main__":
    main()


__all__ = ["main", "run_batch"]
