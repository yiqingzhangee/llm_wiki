"""Bounded independent-window smoke: train, save, reload and encode two modalities."""

from __future__ import annotations

import argparse
import hashlib
import platform
import subprocess
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path

import torch

from . import external_repr as r


def fixture(records):
    """Generate synthetic anchors only; no user data or source-release claim."""
    day = r.midnight("20261004")
    rows = []
    for i in range(records):
        uid = f"synthetic-{i}"
        common = {"user_id": uid, "date": "20261004",
                  "business_type": "COMMENT" if i % 2 else "FEED",
                  "as_of_time": day + 3600, "data_version": r.VERSION}
        events = [
            {"evidence_id": f"{uid}-event-{j}", "event_name": name,
             "event_time": day - 100 + j, "available_time": day - 99 + j,
             "request_count": 1, "locator": f"synthetic://behavior/{uid}/{j}"}
            for j, name in enumerate(("view", "like", "comment", "publish"))
        ]
        rows.append(dict(common, modality="behavior", events=events))
        rows.append(dict(
            common, modality="statistics", feature_names=list(r.FIELDS),
            values=[i + 1, i % 3, i % 5, i % 7],
            coverage_start_time=day - 86400, coverage_end_time=day,
            available_time=day + 1, evidence_id=f"{uid}-stats",
            locator=f"hive://synthetic/{uid}/20261003",
            origin="synthetic", provenance="synthetic fixture; not verified source release",
        ))
    return rows


def run(*, records, output_dir, device, steps, seed, input_path):
    if records not in (10, 100) or steps < 1:
        raise ValueError("records must be 10 or 100; steps must be positive")
    output = Path(output_dir)
    if output.exists():
        raise ValueError("output directory already exists; use a fresh attempt")
    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA requested but unavailable")
    torch.set_num_threads(1)
    rows = r.read_jsonl(input_path) if input_path else fixture(records)
    r.validate(rows)
    grouped = {}
    for row in rows:
        grouped.setdefault(r.key(row), set()).add(row["modality"])
    if any(modalities != {"behavior", "statistics"} for modalities in grouped.values()):
        raise ValueError("each anchor must have both modalities")
    if len(grouped) < records:
        raise ValueError(f"need at least {records} complete anchors")
    selected = set(sorted(grouped)[:records])
    rows = [row for row in rows if r.key(row) in selected]
    output.mkdir(parents=True, exist_ok=False)
    r.write_jsonl(output / "prepared.jsonl", rows)
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"], capture_output=True, text=True,
        cwd=Path(__file__).resolve().parent, check=False,
    )
    summary = {
        "status": "started", "data_kind": "prepared_input" if input_path else "synthetic",
        "anchors": records, "prepared_rows": len(rows), "input_digest": r.digest(rows),
        "source_anchors": len(grouped), "selection": "sorted_complete_anchor_keys_first_n",
        "device": device, "python": platform.python_version(), "torch": torch.__version__,
        "transformers": version("transformers"),
        "rtdl_revisiting_models": version("rtdl-revisiting-models"),
        "started_at": datetime.now(UTC).isoformat(),
        "source_digests": {
            name: hashlib.sha256(Path(path).read_bytes()).hexdigest()
            for name, path in (("representation_smoke.py", __file__),
                               ("external_repr.py", r.__file__))
        },
        "code_commit": commit.stdout.strip() if commit.returncode == 0 else None,
        "models": {},
    }
    (output / "receipt.json").write_text(r.dumps(summary) + "\n")
    try:
        for modality in ("behavior", "statistics"):
            model_dir = output / modality
            trained = r.train(rows, modality, model_dir, steps=steps,
                              batch_size=8, device=device, seed=seed)
            encoded = r.encode(rows, model_dir, device=device)
            reloaded = r.encode(rows, model_dir, device=device)
            if encoded != reloaded or len(encoded) != records:
                raise ValueError("frozen reload mismatch or encoded count mismatch")
            r.write_jsonl(output / f"{modality}_encoded.jsonl", encoded)
            summary["models"][modality] = {
                "updated_parameters": trained["updated_parameters"],
                "train_samples": trained["train_samples"],
                "validation_samples": trained["validation_samples"],
                "validation_status": trained["validation_status"],
                "encoded_records": len(encoded), "reload_equal": True,
                "model_digest": trained["model_digest"], "losses": trained["losses"],
            }
        summary["status"] = "passed"
    except Exception as error:
        summary.update(status="failed", error_type=type(error).__name__)
        raise
    finally:
        summary["finished_at"] = datetime.now(UTC).isoformat()
        (output / "receipt.json").write_text(r.dumps(summary) + "\n")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", choices=(10, 100), type=int, default=10)
    parser.add_argument("--input", type=Path, help="Prepared two-modality JSONL; omit for synthetic")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--steps", type=int, default=1)
    parser.add_argument("--seed", type=int, default=20261026)
    args = parser.parse_args()
    print(r.dumps(run(records=args.records, output_dir=args.output_dir, device=args.device,
                      steps=args.steps, seed=args.seed, input_path=args.input)), flush=True)


if __name__ == "__main__":
    main()
