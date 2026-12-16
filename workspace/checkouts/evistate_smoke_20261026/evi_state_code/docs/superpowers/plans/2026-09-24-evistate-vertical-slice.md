# EviState Contract-First Vertical Slice Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Deliver a GPU-capable EviState synthetic-data vertical slice with auditable time-bounded evidence, paired C2/P training, DecisionTrace replay, and Qwen3-VL-4B LoRA integration through the official fine-tuning framework.

**Architecture:** Immutable schema and ledger modules establish time/version invariants. A common encoder, slot, detector, and trainer stack supports C2 (prefix recomputation) and P (event-memory recurrence) as configuration-selected variants. A separate Qwen integration validates and launches official LoRA SFT, then exposes versioned adapter embeddings to EviState without duplicating framework training logic.

**Tech Stack:** Python 3.11+, uv, PyTorch, Hydra/OmegaConf, pytest, Qwen3-VL official fine-tuning framework, CUDA GPU for training/smoke jobs.

## Global Constraints

- Use frozen dataclasses, complete type hints, module loggers, and explicit `__all__` exports.
- Keep source files below 400 lines; no source file may exceed 800 lines.
- Use `uv`; do not hardcode secrets, GPU paths, model revisions, or hyperparameters.
- All runs write to `outputs/{experiment}_{timestamp}` with resolved config, environment, manifests, checkpoints, and metrics.
- Every evidence read must enforce `available_time <= cutoff`; missing data uses `missing_reason`, never an ordinary zero vector.
- C2 and P must share data, encoders, slots, detector, seed, and losses; their only state-path difference is prefix recomputation versus daily recurrence.
- StateUpdater must not receive policy input; Detector receives policy input.
- Training always unfolds from ledger evidence using current parameters; online snapshots must never be trainer inputs.
- Qwen3-VL-4B LoRA runs only through the official Qwen framework; DPO is out of scope.

---

## File Structure

| Path | Responsibility |
|---|---|
| `pyproject.toml` | uv dependencies, package/test/tool configuration. |
| `conf/*.yaml` | Hydra defaults for synthetic data, C2/P, GPU, Qwen LoRA, and experiments. |
| `src/evi_state/schema.py` | Immutable contracts for evidence, daily bundles, labels, model versions, and traces. |
| `src/evi_state/ledger.py` | Cutoff filtering, daily bundle construction, correction-aware replay inputs. |
| `src/evi_state/synthetic.py` | Seeded synthetic evidence/label generator and manifest writer. |
| `src/evi_state/modalities/base.py` | Model-neutral encoded-output contract and shared encoder protocol. |
| `src/evi_state/modalities/behavior_sequence/` | Request→event aggregation, temporal event encoder, and event-delta representations that may update recurrent memory. |
| `src/evi_state/modalities/behavior_statistics/` | Rolling/account-statistics field encoder producing overwrite-only daily observations. |
| `src/evi_state/modalities/text/` | Text sample preparation and Qwen text adapter implementation/configuration. |
| `src/evi_state/modalities/image/` | Image sample preparation and Qwen visual adapter/LoRA launcher implementation/configuration. |
| `src/evi_state/modalities/relation/` | Daily relation-observation encoder implementation/configuration. |
| `src/evi_state/state.py` | C2/P state builders with identical public state output. |
| `src/evi_state/detector.py` | Policy-conditioned detector and supported losses. |
| `src/evi_state/trace.py` | Bounded evidence pools and trace construction/resolution. |
| `src/evi_state/trainer.py` | GPU trainer, burn-in/supervision logic, checkpoint/run manifest output. |
| `src/evi_state/evaluation.py` | Data audit, replay, isolation, trace, and metric checks. |
| `src/evi_state/qwen_lora.py` | Official-framework command builder, validation, metadata artifact handling. |
| `scripts/*.py` | Small CLI entrypoints only. |
| `tests/*.py` | Contract, replay, trace, and Qwen smoke coverage. |

### Task 1: Bootstrap the reproducible Python project

**Files:**
- Create: `pyproject.toml`
- Create: `README.md`
- Create: `src/evi_state/__init__.py`
- Create: `conf/data/synthetic.yaml`
- Create: `conf/model/c2.yaml`
- Create: `conf/model/p.yaml`
- Create: `conf/trainer/gpu.yaml`
- Create: `conf/encoder/qwen3_vl_4b_lora.yaml`
- Create: `tests/test_project_config.py`

**Interfaces:**
- Produces package `evi_state` and Hydra config groups consumed by all later scripts.

- [ ] **Step 1: Write the failing configuration test**

```python
from pathlib import Path


def test_required_config_groups_exist() -> None:
    root = Path(__file__).parents[1]
    for relative_path in (
        "conf/data/synthetic.yaml",
        "conf/model/c2.yaml",
        "conf/model/p.yaml",
        "conf/trainer/gpu.yaml",
        "conf/encoder/qwen3_vl_4b_lora.yaml",
    ):
        assert (root / relative_path).is_file()
```

- [ ] **Step 2: Run it to verify it fails**

Run: `uv run pytest tests/test_project_config.py -v`

Expected: FAIL because config files do not exist.

- [ ] **Step 3: Add package metadata and minimal configs**

```toml
[project]
name = "evi-state"
version = "0.1.0"
requires-python = ">=3.11"
dependencies = ["hydra-core>=1.3", "omegaconf>=2.3", "torch>=2.5"]

[dependency-groups]
dev = ["pytest>=8.0", "ruff>=0.8"]

[tool.pytest.ini_options]
testpaths = ["tests"]
pythonpath = ["src"]
```

Create package `__init__.py` with `__all__: list[str] = []`. Add YAML files with explicit starting values: `seed: 42`; `window_days: 30`; `burn_in_days: 7`; models `name: c2` / `name: p`; GPU `device: cuda`; Qwen model ID, adapter path, LoRA rank, alpha, dropout, and target modules.

- [ ] **Step 4: Run validation**

Run: `uv sync --group dev && uv run pytest tests/test_project_config.py -v && uv run ruff check .`

Expected: PASS; Ruff reports no errors.

- [ ] **Step 5: Commit**

```bash
git add pyproject.toml README.md src/evi_state/__init__.py conf tests/test_project_config.py
git commit -m "chore: bootstrap evistate project"
```

### Task 2: Implement immutable evidence and trace contracts

**Files:**
- Create: `src/evi_state/schema.py`
- Create: `tests/test_schema.py`

**Interfaces:**
- Produces `EvidenceKind`, `EvidenceEnvelope`, `Observation`, `UserDayBundle`, `RiskLabel`, `ModelVersion`, and `DecisionTrace`.
- `EvidenceEnvelope.is_available_at(cutoff: datetime) -> bool` is consumed by `EvidenceLedger`.

- [ ] **Step 1: Write failing schema tests**

```python
from datetime import UTC, datetime
import pytest

from evi_state.schema import EvidenceEnvelope, EvidenceKind


def test_evidence_is_immutable_and_time_bounded() -> None:
    evidence = EvidenceEnvelope(
        evidence_id="e-1", user_id="u-1", kind=EvidenceKind.TEXT,
        event_time=datetime(2026, 1, 1, tzinfo=UTC),
        available_time=datetime(2026, 1, 2, tzinfo=UTC),
        source_version="v1", locator="text://e-1",
    )
    assert not evidence.is_available_at(datetime(2026, 1, 1, tzinfo=UTC))
    assert evidence.is_available_at(datetime(2026, 1, 2, tzinfo=UTC))
    with pytest.raises(Exception):
        evidence.user_id = "u-2"  # type: ignore[misc]
```

- [ ] **Step 2: Run it to verify it fails**

Run: `uv run pytest tests/test_schema.py -v`

Expected: FAIL with `ModuleNotFoundError: No module named 'evi_state.schema'`.

- [ ] **Step 3: Implement minimal frozen contracts**

```python
@dataclass(frozen=True)
class EvidenceEnvelope:
    evidence_id: str
    user_id: str
    kind: EvidenceKind
    event_time: datetime
    available_time: datetime
    source_version: str
    locator: str
    missing_reason: str | None = None

    def is_available_at(self, cutoff: datetime) -> bool:
        return self.available_time <= cutoff
```

Validate non-empty IDs/versions/locators, timezone-aware timestamps, and `available_time >= event_time` only where source semantics require it. Define trace records with evidence IDs and versions, not raw content.

- [ ] **Step 4: Run schema tests and lint**

Run: `uv run pytest tests/test_schema.py -v && uv run ruff check src/evi_state/schema.py`

Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/evi_state/schema.py tests/test_schema.py
git commit -m "feat: add immutable evidence contracts"
```

### Task 3: Build the ledger, cutoff filter, and correction replay inputs

**Files:**
- Create: `src/evi_state/ledger.py`
- Create: `tests/test_ledger.py`

**Interfaces:**
- Consumes: `EvidenceEnvelope`, `UserDayBundle`.
- Produces `EvidenceLedger.available_for(user_id: str, cutoff: datetime) -> tuple[EvidenceEnvelope, ...]` and `EvidenceLedger.bundle_for_day(user_id: str, day: date, cutoff: datetime) -> UserDayBundle`.
- Produces `EvidenceLedger.replay_start(user_id: str, corrected_evidence_id: str) -> date`.

- [ ] **Step 1: Write failing cutoff and correction tests**

```python
def test_ledger_excludes_future_available_evidence() -> None:
    ledger = EvidenceLedger((available_evidence, future_evidence))
    selected = ledger.available_for("u-1", cutoff)
    assert [item.evidence_id for item in selected] == ["available"]


def test_correction_replays_from_first_affected_day() -> None:
    ledger = EvidenceLedger((original, correction))
    assert ledger.replay_start("u-1", "original") == date(2026, 1, 3)
```

- [ ] **Step 2: Run the test to verify failure**

Run: `uv run pytest tests/test_ledger.py -v`

Expected: FAIL with `ModuleNotFoundError: No module named 'evi_state.ledger'`.

- [ ] **Step 3: Implement deterministic ledger behavior**

```python
class EvidenceLedger:
    def available_for(self, user_id: str, cutoff: datetime) -> tuple[EvidenceEnvelope, ...]:
        return tuple(
            item for item in self._evidence
            if item.user_id == user_id and item.is_available_at(cutoff) and not item.retracted
        )
```

Sort by `(event_time, available_time, evidence_id)`. Split event kinds into event deltas and observation kinds into overwrite observations. Correction records retain history and identify the earliest affected date.

- [ ] **Step 4: Run tests**

Run: `uv run pytest tests/test_ledger.py -v`

Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/evi_state/ledger.py tests/test_ledger.py
git commit -m "feat: add cutoff-aware evidence ledger"
```

### Task 4: Add deterministic synthetic 30-day data and E0 audit

**Files:**
- Create: `src/evi_state/synthetic.py`
- Create: `src/evi_state/evaluation.py`
- Create: `scripts/build_synthetic_data.py`
- Create: `scripts/run_audit.py`
- Create: `tests/test_synthetic.py`

**Interfaces:**
- Produces `build_synthetic_ledger(seed: int, users: int, days: int = 30) -> EvidenceLedger`.
- Produces `run_data_audit(ledger: EvidenceLedger, cutoff: datetime) -> AuditReport`.

- [ ] **Step 1: Write reproducibility and audit tests**

```python
def test_synthetic_generator_is_seed_deterministic() -> None:
    left = build_synthetic_ledger(seed=42, users=2)
    right = build_synthetic_ledger(seed=42, users=2)
    assert left.manifest_hash() == right.manifest_hash()


def test_audit_reports_no_future_evidence_for_cutoff() -> None:
    report = run_data_audit(build_synthetic_ledger(seed=42, users=2), cutoff)
    assert report.future_evidence_count == 0
```

- [ ] **Step 2: Run to verify failure**

Run: `uv run pytest tests/test_synthetic.py -v`

Expected: FAIL because synthetic/audit symbols do not exist.

- [ ] **Step 3: Implement a fixed-seed generator and audit report**

Use `random.Random(seed)` only inside the generator. Generate behavior/text/image event evidence, statistics/relation observations, delayed availability cases, mature labels, and one correction fixture. Audit checks all evidence IDs/locators/versions, cutoff visibility, daily coverage, and label maturity.

- [ ] **Step 4: Run tests and CLIs**

Run: `uv run pytest tests/test_synthetic.py -v && uv run python scripts/build_synthetic_data.py data/synthetic.json && uv run python scripts/run_audit.py data/synthetic.json`

Expected: PASS; audit reports `future_evidence_count=0` for its time-valid views.

- [ ] **Step 5: Commit**

```bash
git add src/evi_state/synthetic.py src/evi_state/evaluation.py scripts tests/test_synthetic.py
git commit -m "feat: add synthetic ledger and data audit"
```

### Task 5: Implement common encoder outputs and C2/P state paths

**Files:**
- Create: `src/evi_state/modalities/base.py`
- Create: `src/evi_state/modalities/behavior_sequence/encoder.py`
- Create: `src/evi_state/modalities/behavior_sequence/event_builder.py`
- Create: `src/evi_state/modalities/behavior_statistics/encoder.py`
- Create: `src/evi_state/modalities/text/encoder.py`
- Create: `src/evi_state/modalities/image/encoder.py`
- Create: `src/evi_state/modalities/relation/encoder.py`
- Create: `src/evi_state/state.py`
- Create: `tests/test_state_replay.py`

**Interfaces:**
- Produces `EncodedEvidence(vectors: Tensor, mask: Tensor, evidence_ids: tuple[str, ...], encoder_version: str)`.
- Produces `StateBuilder.build(bundle: UserDayBundle, prior: UserState | None) -> UserState`.
- `SnapshotStateBuilder` ignores `prior`; `RecurrentStateBuilder` updates only event memory and overwrites observations.

- [ ] **Step 1: Write failing state-isolation tests**

```python
def test_snapshot_builder_ignores_prior_state() -> None:
    assert builder.build(bundle, prior=state_a) == builder.build(bundle, prior=state_b)


def test_recurrent_builder_overwrites_observations_not_memory() -> None:
    next_state = builder.build(observation_only_bundle, prior=prior)
    assert torch.equal(next_state.memory, prior.memory * decay)
    assert not torch.equal(next_state.observation, prior.observation)
```

- [ ] **Step 2: Run to verify failure**

Run: `uv run pytest tests/test_state_replay.py -v`

Expected: FAIL with missing state builder classes.

- [ ] **Step 3: Implement one shared state output contract**

```python
@dataclass(frozen=True)
class UserState:
    slots: torch.Tensor
    memory: torch.Tensor
    observation: torch.Tensor
    evidence_ids: tuple[str, ...]
    stale_days: int
```

Use five fixed slots: behavior, statistics, content, image, relation. `behavior_sequence` produces only event-delta inputs for memory updates; `behavior_statistics` produces only overwrite observations and is never accumulated recursively. Implement deterministic test encoders first; Qwen integration is added later. Keep policy arguments out of all state-builder signatures.

- [ ] **Step 4: Run test suite**

Run: `uv run pytest tests/test_state_replay.py -v`

Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/evi_state/modalities src/evi_state/state.py tests/test_state_replay.py
git commit -m "feat: add paired snapshot and recurrent state builders"
```

### Task 6: Add detector, bounded trace, and trace resolution checks

**Files:**
- Create: `src/evi_state/detector.py`
- Create: `src/evi_state/trace.py`
- Create: `tests/test_trace.py`

**Interfaces:**
- Produces `DetectorOutput(risk_logit: Tensor, abstain_logit: Tensor, slot_weights: Tensor, evidence_weights: Tensor)`.
- Produces `build_decision_trace(...) -> DecisionTrace` and `resolve_trace(trace: DecisionTrace, ledger: EvidenceLedger) -> tuple[EvidenceEnvelope, ...]`.

- [ ] **Step 1: Write failing trace test**

```python
def test_trace_resolves_all_referenced_evidence() -> None:
    trace = build_decision_trace(output, state, policy_version="p1", date=target_date)
    resolved = resolve_trace(trace, ledger)
    assert {item.evidence_id for item in resolved} == set(trace.evidence_ids)
```

- [ ] **Step 2: Run to verify failure**

Run: `uv run pytest tests/test_trace.py -v`

Expected: FAIL with missing detector/trace modules.

- [ ] **Step 3: Implement minimal policy-conditioned detector and bounded trace**

Detector accepts state slots, state delta, and policy embedding. It returns logits and evidence weights. The trace builder keeps at most 16 evidence IDs per slot, preserves versions and stale/missing indicators, and raises `ValueError` if any reference cannot resolve.

- [ ] **Step 4: Run tests**

Run: `uv run pytest tests/test_trace.py -v`

Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/evi_state/detector.py src/evi_state/trace.py tests/test_trace.py
git commit -m "feat: add policy detector and decision traces"
```

### Task 7: Implement GPU trainer, burn-in, checkpoints, and minimal experiment CLI

**Files:**
- Create: `src/evi_state/trainer.py`
- Create: `scripts/train_evistate.py`
- Create: `conf/experiment/e2_minimal.yaml`
- Create: `tests/test_trainer.py`

**Interfaces:**
- Produces `train_experiment(cfg: DictConfig) -> TrainingResult`.
- `TrainingResult` provides `run_dir: Path`, `checkpoint_path: Path`, and `metrics: Mapping[str, float]`.

- [ ] **Step 1: Write failing burn-in test**

```python
def test_trainer_excludes_burn_in_days_from_risk_loss() -> None:
    result = train_one_batch(cfg_with_days(30, burn_in_days=7))
    assert result.supervised_day_count == 23
    assert result.risk_loss_days == tuple(range(8, 31))
```

- [ ] **Step 2: Run to verify failure**

Run: `uv run pytest tests/test_trainer.py -v`

Expected: FAIL with `ModuleNotFoundError: No module named 'evi_state.trainer'`.

- [ ] **Step 3: Implement trainer and artifact writing**

Use `torch.device(cfg.trainer.device)`. Reject `cuda` configuration when CUDA is unavailable. For each batch, reconstruct all state from day one, apply risk loss only after burn-in/maturity, add future/stability losses when eligible, and save `best_model.pt`, `checkpoint_latest.pt`, resolved config, manifest hash, and environment report under `outputs/{experiment}_{timestamp}`.

- [ ] **Step 4: Run CPU contract test and GPU smoke test**

Run: `uv run pytest tests/test_trainer.py -v && uv run python scripts/train_evistate.py experiment=e2_minimal trainer.device=cuda`

Expected: unit test PASS; GPU command writes checkpoint artifacts or fails before training with a clear CUDA configuration error.

- [ ] **Step 5: Commit**

```bash
git add src/evi_state/trainer.py scripts/train_evistate.py conf/experiment/e2_minimal.yaml tests/test_trainer.py
git commit -m "feat: add evistate GPU training loop"
```

### Task 8: Integrate official Qwen3-VL-4B LoRA SFT launcher and adapter loader

**Files:**
- Create: `src/evi_state/modalities/image/qwen_lora.py`
- Create: `src/evi_state/modalities/image/qwen_encoder.py`
- Create: `src/evi_state/modalities/{text,image}/sample_builder.py`
- Create: `scripts/train_qwen_lora.py`
- Create: `conf/experiment/e1_lora_smoke.yaml`
- Create: `tests/modalities/test_qwen_lora_smoke.py`

**Interfaces:**
- Produces `QwenLoraConfig`, `build_official_sft_command(config: QwenLoraConfig) -> list[str]`, and `validate_lora_artifact(path: Path) -> AdapterArtifact`.
- Produces `QwenLoraEncoder(config: QwenLoraConfig).encode(evidence: Sequence[EvidenceEnvelope]) -> EncodedEvidence`.

- [ ] **Step 1: Write failing launcher/artifact tests**

```python
def test_official_command_uses_lora_and_pinned_model() -> None:
    command = build_official_sft_command(config)
    assert "--use_lora" in command
    assert config.base_model in command
    assert "--output_dir" in command


def test_adapter_artifact_requires_metadata_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        validate_lora_artifact(tmp_path)
```

- [ ] **Step 2: Run to verify failure**

Run: `uv run pytest tests/modalities/test_qwen_lora_smoke.py -v`

Expected: FAIL because launcher module does not exist.

- [ ] **Step 3: Implement validated delegation to the official framework**

The launcher constructs a subprocess argument list from Hydra values; it does not embed shell strings. Validate base model revision, framework executable path, GPU availability, train data manifest, LoRA configuration, and output directory. On completion write `adapter_manifest.json` containing base model, framework revision, LoRA settings, dataset hash, and output adapter path. The encoder verifies this manifest before loading base model plus adapter.

- [ ] **Step 4: Run launcher tests and optional GPU smoke**

Run: `uv run pytest tests/test_qwen_lora_smoke.py -v && uv run python scripts/train_qwen_lora.py experiment=e1_lora_smoke`

Expected: unit tests PASS; GPU command either completes a configured one-batch official LoRA run and writes `adapter_manifest.json`, or exits before invoking training with an actionable missing-framework/weights/GPU error.

- [ ] **Step 5: Commit**

```bash
git add src/evi_state/modalities/image src/evi_state/modalities/text scripts/train_qwen_lora.py conf/experiment/e1_lora_smoke.yaml tests/modalities/test_qwen_lora_smoke.py
git commit -m "feat: add qwen3 vl lora integration"
```

### Task 9: Add end-to-end replay and C2/P audit report

**Files:**
- Modify: `src/evi_state/evaluation.py`
- Create: `scripts/run_e2_report.py`
- Create: `tests/test_end_to_end.py`
- Modify: `README.md`

**Interfaces:**
- Produces `run_contract_report(cfg: DictConfig) -> ContractReport` with `cutoff_passed`, `replay_passed`, `trace_passed`, `c2_p_input_match`, and `metrics`.

- [ ] **Step 1: Write failing end-to-end contract test**

```python
def test_minimal_pipeline_passes_contract_checks(tmp_path: Path) -> None:
    report = run_contract_report(minimal_config(tmp_path))
    assert report.cutoff_passed
    assert report.replay_passed
    assert report.trace_passed
    assert report.c2_p_input_match
```

- [ ] **Step 2: Run to verify failure**

Run: `uv run pytest tests/test_end_to_end.py -v`

Expected: FAIL with missing `run_contract_report`.

- [ ] **Step 3: Implement report orchestration**

Build synthetic data, run E0 audit, execute paired C2/P forward/training paths with the same manifest and seed, check correction replay and trace resolution, then write JSON and Markdown reports under the experiment output directory. Document exact CPU and GPU commands in README, including the Qwen framework prerequisite and the fact that DPO is intentionally excluded.

- [ ] **Step 4: Run full verification**

Run: `uv run pytest -v && uv run ruff check . && uv run python scripts/run_e2_report.py experiment=e2_minimal`

Expected: tests and Ruff PASS; report contains all four contract booleans set to `true`.

- [ ] **Step 5: Commit**

```bash
git add src/evi_state/evaluation.py scripts/run_e2_report.py tests/test_end_to_end.py README.md
git commit -m "feat: add evistate contract report"
```

## Plan Self-Review

- Spec coverage: Tasks 1–4 cover package, configurations, schemas, ledger, synthetic data, and E0. Tasks 5–6 cover C2/P, detector, and traces. Task 7 covers GPU training, burn-in, losses/checkpoints, and artifacts. Task 8 covers official Qwen3-VL-4B LoRA SFT plus adapter loading. Task 9 covers replay, trace, paired-isolation reporting, documentation, and full verification.
- Placeholder scan: no TBD/TODO/future-work implementation placeholders; deferred DPO and non-goals are explicit scope exclusions.
- Type consistency: ledger consumes `EvidenceEnvelope`; state consumes `UserDayBundle`; detector consumes `UserState`; trace stores `DecisionTrace`; trainer and report consume the same public contracts.
