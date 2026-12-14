"""Bounded single-modality forward checks without seven-day cohort requirements."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
import time
from pathlib import Path
from typing import Any

import torch

from .contracts import MODALITIES
from .encoders import BehaviorEncoder, StatisticsEncoder
from .media_encoding import BackendFactory, MediaEncoder
from .real_data import DATA_VERSION, _day, _evidence, _integer, _key


def _digest(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def _json(value: object) -> bytes:
    return (json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n").encode()


def _read(path: Path, maximum: int) -> tuple[list[dict[str, Any]], bool]:
    rows = []
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            if len(rows) == maximum:
                return rows, True
            row = json.loads(line)
            if not isinstance(row, dict):
                raise TypeError("each JSONL row must be an object")
            rows.append(row)
    if not rows:
        raise ValueError("input contains no evidence records")
    return rows, False


def _model_hash(model: torch.nn.Module) -> str:
    entries = {
        name: _digest(value.detach().cpu().contiguous().numpy().tobytes())
        for name, value in model.state_dict().items()
    }
    return _digest(_json(entries))


def run_smoke(
    input_path: str | Path,
    output_dir: str | Path,
    *,
    modality: str,
    max_records: int = 1,
    seed: int = 42,
    device: str = "cpu",
    model_path: str | Path | None = None,
    encoder_version: str | None = None,
    backend_factory: BackendFactory | None = None,
) -> dict[str, Any]:
    """Forward supplied evidence; structured outputs are initialized smoke features.

    Each record provides its own user, date and cutoff. Records for the same
    user/domain/date/cutoff are grouped in input order. Different users and dates
    are allowed. No optimizer, target label, policy, or synthetic evidence is added.
    """
    if modality not in MODALITIES:
        raise ValueError("unsupported modality")
    if type(max_records) is not int or not 1 <= max_records <= 100:
        raise ValueError("max_records must be 1..100")
    if type(seed) is not int or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    if device not in {"cpu", "cuda", "mps"}:
        raise ValueError("device must be cpu, cuda or mps")
    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable")
    if device == "mps" and not torch.backends.mps.is_available():
        raise ValueError("MPS is unavailable")
    source, destination = Path(input_path), Path(output_dir)
    if os.path.lexists(destination):
        raise FileExistsError("output directory already exists")
    records, remaining = _read(source, max_records)
    groups: dict[tuple[Any, ...], list[int]] = {}
    seen = set()
    dimensions = set()
    for index, row in enumerate(records):
        key = _key(row)
        if row.get("modality") != modality or row.get("kind", "evidence") != "evidence":
            raise ValueError("input must contain only evidence for the selected modality")
        cutoff = _integer(row.get("as_of_time"), "as_of_time")
        start = int(_day(key[2]).timestamp())
        if not start <= cutoff < start + 86400:
            raise ValueError("cutoff must be inside the UTC business date")
        available = _integer(row.get("available_time"), "available_time")
        if available > cutoff:
            raise ValueError("evidence is available after its cutoff")
        if row.get("source_version") != DATA_VERSION:
            raise ValueError("source version mismatch")
        if row.get("record_status", "active") != "active":
            raise ValueError("smoke inputs must be latest visible active evidence")
        identity = (*key, cutoff, row.get("evidence_id"), row.get("record_version", 1))
        if identity in seen:
            raise ValueError("duplicate evidence in the same decision prefix")
        seen.add(identity)
        groups.setdefault((*key, cutoff), []).append(index)
        if modality in {"behavior", "statistics"}:
            record = _evidence(row)
            dimensions.add(len(record.values))
    if len(dimensions) > 1:
        raise ValueError("structured input dimensions differ")

    started = time.perf_counter()
    torch.manual_seed(seed)
    features: list[dict[str, Any]] = [{} for _ in records]
    model = None
    if modality in {"behavior", "statistics"}:
        if model_path is not None or encoder_version is not None or backend_factory is not None:
            raise ValueError("structured smoke uses seed-initialized encoders, not media weights")
        encoder_cls = BehaviorEncoder if modality == "behavior" else StatisticsEncoder
        model = encoder_cls(next(iter(dimensions)), hidden_dim=16, heads=2).to(device).eval()
        model_digest = _model_hash(model)
        with torch.inference_mode():
            for indices in groups.values():
                values = torch.tensor(
                    [[records[index]["values"] for index in indices]],
                    dtype=torch.float32, device=device,
                )
                mask = torch.ones(values.shape[:2], dtype=torch.bool, device=device)
                output = model(values, mask)
                if not torch.isfinite(output.tokens).all() or not torch.isfinite(output.pooled).all():
                    raise FloatingPointError("structured output is nonfinite")
                for position, index in enumerate(indices):
                    row = records[index]
                    metadata = {name: row[name] for name in (
                        "user_id", "business_type", "date", "modality", "evidence_id",
                        "locator", "available_time", "source_version",
                    )}
                    features[index] = {
                        **metadata, "record_version": row.get("record_version", 1),
                        "record_status": "active", "origin": row.get("origin", ""),
                        "as_of_time": row["as_of_time"],
                        "values": output.tokens[0, position].cpu().tolist(),
                        "input_digest": _digest(_json(row["values"])),
                        "model_digest": model_digest,
                        "encoder_version": f"initialized-{modality}-seed-{seed}",
                        "kind": "modality_smoke_features",
                    }
        initialization = "seed-initialized; not pretrained"
        backend = "structured_encoder"
    else:
        if model_path is None or encoder_version is None:
            raise ValueError("media smoke requires explicit local model_path and encoder_version")
        encoder = MediaEncoder(
            model_path=model_path, encoder_version=encoder_version,
            device=device, backend_factory=backend_factory,
        )
        if destination.resolve().is_relative_to(encoder.model_path.resolve()):
            raise ValueError("output must be outside the model directory")
        model_digest = encoder.model_digest
        for index, row in enumerate(records):
            features[index] = {
                **encoder.encode(row), "as_of_time": row["as_of_time"],
                "kind": "modality_smoke_features",
            }
        initialization = "caller-supplied local weights; training provenance not certified"
        backend = "injected-test-backend" if backend_factory is not None else "local_clip"
    summary = {
        "modality": modality, "record_count": len(records), "group_count": len(groups),
        "remaining_records": remaining, "max_records": max_records,
        "feature_dimension": len(features[0]["values"]),
        "encoder_initialization": initialization, "backend": backend,
        "model_digest": model_digest, "seed": seed, "device": device,
        "torch_version": str(torch.__version__), "training_steps": 0,
        "time_gate": "PASS", "finite_outputs": True,
        "input_scope": "caller-supplied evidence; source authenticity not independently certified",
        "selected_records_sha256": _digest(_json(records)),
        "wall_seconds": time.perf_counter() - started,
        "wall_scope": "encoder construction and forward; excludes validation and publication",
    }
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".modality-smoke-", dir=destination.parent) as temp:
        staging = Path(temp)
        (staging / "features.jsonl").write_bytes(b"".join(_json(row) for row in features))
        (staging / "summary.json").write_bytes(_json(summary))
        report = (
            f"# {modality} encoding smoke\n\n"
            f"Records: {len(records)}. Groups: {len(groups)}. "
            f"Dimension: {summary['feature_dimension']}.\n\n"
            f"Backend: {backend}. Initialization: {initialization}.\n\n"
            "Training steps: 0. This is a forward check, not pretraining or a model quality result.\n\n"
            "Input authenticity and source availability remain caller-owned facts. "
            "features.jsonl is restricted local provenance. Structured smoke vectors must "
            "not replace raw structured values in the existing training model.\n"
        )
        (staging / "report.md").write_text(report, encoding="utf-8")
        names = ["features.jsonl", "summary.json", "report.md"]
        if model is not None:
            torch.save(model.cpu().state_dict(), staging / "encoder.pt")
            names.append("encoder.pt")
        manifest = {
            "status": "published", "format": "single-modality-smoke-v1",
            "artifact_sha256": {
                name: _digest((staging / name).read_bytes()) for name in names
            },
            "selected_records_sha256": summary["selected_records_sha256"],
            "model_digest": model_digest,
        }
        (staging / "manifest.json").write_bytes(_json(manifest))
        destination.mkdir(mode=0o700)
        for name in (*names, "manifest.json"):
            os.link(staging / name, destination / name)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", dest="input_path", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--modality", choices=MODALITIES, required=True)
    parser.add_argument("--max-records", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("cpu", "cuda", "mps"), default="cpu")
    parser.add_argument("--model-path", type=Path)
    parser.add_argument("--encoder-version")
    args = parser.parse_args()
    print(json.dumps(run_smoke(**vars(args)), ensure_ascii=False))


if __name__ == "__main__":
    main()
