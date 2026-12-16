# EviState Contract-First Vertical Slice Design

## Goal

Build a GPU-capable, reproducible research repository for EviState: evidence-grounded daily user-risk state learning with deterministic synthetic data, auditable replay, a paired snapshot/recurrent comparison, DecisionTrace evidence references, and Qwen3-VL-4B LoRA encoder adaptation.

## Scope and Success Criteria

The first milestone is a runnable synthetic-data vertical slice, not production serving. It must:

- generate deterministic 30-day evidence/label sequences;
- enforce `available_time <= cutoff` for every training and inference input;
- train snapshot C2 and recurrent P paths on GPU through the same trainer;
- use a seven-day burn-in and supervise days 8–30 without reading online hidden-state snapshots;
- resolve every DecisionTrace evidence reference back to ledger evidence;
- rebuild deterministically after corrections;
- run Qwen3-VL-4B LoRA SFT through its official framework and load the versioned adapter through an EviState encoder interface;
- produce CPU-safe contract tests and GPU-only smoke tests.

Model-quality comparisons are smoke signals in this milestone. A claim that P is better than C2 is deferred until real, audited data and equal-budget experiments are available.

## Non-Goals

The first milestone does not include production table adapters, online snapshot serving, independent graph-recursive state, codebook quantization, DPO, or automated enforcement actions. DPO remains deferred until preference-pair provenance and evaluation criteria are defined.

## Architecture

### Data and Time Boundary

`EvidenceEnvelope` is the immutable source-of-truth record. It carries `evidence_id`, user and hierarchy IDs, semantic type, event/availability times, version fields, locator, quality flags, and correction/retraction metadata. `EvidenceLedger` filters inputs by cutoff, returns day-level event deltas and observation snapshots, and replays from the nearest compatible state boundary after a correction.

`UserDayBundle` separates event evidence from daily observations. `behavior_sequence` owns request→event aggregation, temporal event encoding, and the event deltas that may update memory. `behavior_statistics` owns rolling/account statistics and produces overwrite-only daily observations. Profile values and relation snapshots are also daily overwrite observations. Missing inputs use an explicit `missing_reason`; they are never represented by an ordinary zero vector.

### Encoder and Qwen LoRA Boundary

EviState uses a small model-neutral encoder interface that returns bounded modality embeddings, validity masks, evidence references, and encoder-version metadata. Its Qwen implementation loads Qwen3-VL-4B with a pinned LoRA adapter and extracts text/image representations while retaining each source locator.

A separate adapter builder converts only time-valid text/image evidence into the official Qwen3-VL conversation/sample format. The official Qwen fine-tuning entrypoint owns SFT/LoRA training; the repository launcher validates commands, paths, GPU availability, and output artifacts but does not reimplement Qwen training. Base model, adapter ID, dataset manifest, and framework revision are written to each run manifest.

### State and Detection Boundary

C2 and P use the same encoders, fixed semantic slots, projector, detector, data, sampling, random seeds, and loss functions.

- C2 recomputes fixed semantic continuous slots from all evidence in the time-valid prefix for each supervised day.
- P updates recursive event memory from that day’s event delta and overwrites daily observations. No policy representation enters the updater.

The policy-conditioned Detector receives state, state delta, evidence-pool summaries, and policy representation. It returns risk logits, abstention logits, slot weights, and candidate evidence weights. A bounded `DecisionTrace` stores date, state/model/policy versions, scores, evidence IDs, slot deltas, stale/missing status, and abstention state.

### Training and Evaluation

The trainer unfolds 30-day sequences from current parameters per batch. The first seven days initialize state only; days 8–30 are supervised when labels have matured. Online snapshots are inference/replay artifacts only and are rejected as trainer inputs.

The first loss set is daily weighted risk loss, next-day representation prediction, and no-change-day stability. Evaluation verifies cutoff compliance, replay equality, correction replay, C2/P isolation, trace resolution, and basic calibration/detection metrics. GPU smoke tests cover official Qwen LoRA invocation, adapter artifact loading, a one-batch forward/backward, and checkpoint restoration.

## Repository Layout

```text
risk-trace/
├── pyproject.toml
├── README.md
├── conf/
│   ├── data/synthetic.yaml
│   ├── model/c2.yaml
│   ├── model/p.yaml
│   ├── encoder/qwen3_vl_4b_lora.yaml
│   ├── trainer/gpu.yaml
│   └── experiment/{e0_audit,e1_lora_smoke,e2_minimal}.yaml
├── scripts/
│   ├── build_synthetic_data.py
│   ├── run_audit.py
│   ├── train_evistate.py
│   └── train_qwen_lora.py
├── src/evi_state/
│   ├── schema.py
│   ├── ledger.py
│   ├── synthetic.py
│   ├── state.py
│   ├── detector.py
│   ├── trainer.py
│   ├── trace.py
│   ├── evaluation.py
│   └── modalities/
│       ├── base.py
│       ├── behavior_sequence/
│       ├── behavior_statistics/
│       ├── text/
│       ├── image/
│       └── relation/
└── tests/
    ├── test_ledger.py
    ├── test_state_replay.py
    ├── test_trace.py
    └── modalities/
        └── test_qwen_lora_smoke.py
```

## Configuration and Reproducibility

Use `uv`, Python, PyTorch, Hydra, OmegaConf, and frozen dataclasses. Configs pin the seed, devices, precision, distributed runtime, base model, LoRA rank/alpha/dropout/target modules, data and label versions, cutoff/timezone, and experiment name. Each run writes the resolved Hydra configuration, Git revision if available, Python/PyTorch/CUDA environment details, manifest hashes, model/adaptor IDs, checkpoints, and metrics to `outputs/{experiment}_{timestamp}`.

## Errors and Safety Boundaries

Data contract violations—missing versions or locators, invalid timestamps, future evidence, unresolved trace IDs, or invalid correction histories—fail before model training. GPU, weights, and official-framework preconditions fail with actionable configuration errors. A trace whose evidence can no longer be resolved is invalid; its result is not silently retained.

## Verification Matrix

- Ledger: cutoff filtering excludes future-available evidence; corrections produce a deterministic replay input.
- State: C2 and P receive the same time-valid inputs; P only accumulates event deltas; observations overwrite; no-change updates only decay recursive memory.
- Training: burn-in days have no risk loss; later days have labels only after maturity; cached hidden states are rejected.
- Trace: evidence IDs and locators resolve; trace is deterministic for same evidence/model versions.
- Qwen LoRA: launcher validates official command and artifact metadata; GPU smoke confirms a trainable LoRA path and reloadable adapter.

## Development Sequence

1. Bootstrap packaging/config and deterministic contracts.
2. Build ledger, synthetic data, cutoff/correction tests, and E0 audit.
3. Implement model-neutral encoders, fixed slots, C2/P state paths, detector, traces, and replay checks.
4. Add GPU trainer, losses, run manifests, checkpoints, and CPU/GPU smoke scripts.
5. Add the official Qwen3-VL-4B LoRA launcher, sample adapter, artifact loader, and GPU smoke test.
6. Run E2 minimal C2/P experiments and publish the contract/audit report.
