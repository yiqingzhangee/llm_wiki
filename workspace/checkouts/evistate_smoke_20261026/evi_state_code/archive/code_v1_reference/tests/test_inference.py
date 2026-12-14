import zlib
from datetime import date, datetime, timedelta, timezone

import torch

from conftest import DIM, small_cfg
from omnirisk.encoders.base import EncoderOutput
from omnirisk.inference import InferenceRunner
from omnirisk.ledger import EvidenceLedger
from omnirisk.model import RiskModel
from omnirisk.schema import EvidenceEnvelope, EvidenceKind, SemanticType
from omnirisk.snapshot_store import SnapshotStore

UTC = timezone.utc
D = date(2026, 9, 20)


def _vec(eid: str) -> torch.Tensor:
    return torch.randn(DIM, generator=torch.Generator().manual_seed(zlib.crc32(eid.encode())))


def encode_day(packet):
    out = {m: EncoderOutput.empty(DIM, "fake") for m in ("behavior", "content", "image", "statistics", "relation", "profile")}
    if packet.events:
        out["behavior"] = EncoderOutput(torch.stack([_vec(e.evidence_id) for e in packet.events]), [e.evidence_id for e in packet.events], "fake")
    if SemanticType.STATISTICS in packet.observations:
        e = packet.observations[SemanticType.STATISTICS]
        out["statistics"] = EncoderOutput(_vec(e.evidence_id)[None], [e.evidence_id], "fake")
    return out


def _ledger() -> EvidenceLedger:
    led = EvidenceLedger()
    for day_offset in (-2, -1, 0, 1):
        t = datetime(2026, 9, 20, 10, tzinfo=UTC) + timedelta(days=day_offset)
        for i in range(2):
            led.append(EvidenceEnvelope(f"ev{day_offset}-{i}", "u1", SemanticType.BEHAVIOR, EvidenceKind.EVENT_DELTA, t, t, "v1", "loc"))
        led.append(EvidenceEnvelope(f"st{day_offset}", "u1", SemanticType.STATISTICS, EvidenceKind.OBSERVATION, t, t, "v1", "loc", payload={"x": day_offset}))
    return led


def _runner(store):
    cfg = small_cfg()
    torch.manual_seed(0)
    model = RiskModel(cfg.model)
    pol = torch.randn(1, 3, DIM, generator=torch.Generator().manual_seed(1))
    return InferenceRunner(model, cfg, _ledger(), store, encode_day, pol, torch.ones(1, 3, dtype=torch.bool), {"p1": 0})


def test_snapshot_path_matches_full_rebuild():
    store = SnapshotStore()
    runner = _runner(store)
    runner.run_day("u1", D, "p1")
    incremental = runner.run_day("u1", D + timedelta(days=1), "p1")

    rebuilt = _runner(SnapshotStore()).run_day("u1", D + timedelta(days=1), "p1")
    assert abs(incremental.risk_score - rebuilt.risk_score) < 1e-5
    assert incremental.score_delta is not None and rebuilt.score_delta is None
    assert incremental.evidence_ids and all(e in {f"ev{o}-{i}" for o in (-2, -1, 0, 1) for i in range(2)} | {f"st{o}" for o in (-2, -1, 0, 1)} for e in incremental.evidence_ids)


def test_no_new_data_still_scores_and_goes_stale():
    runner = _runner(SnapshotStore())
    runner.cfg.model.max_stale_days = 2
    runner.cfg.model.abstain_threshold = 1.1
    traces = [runner.run_day("u1", D + timedelta(days=k), "p1") for k in range(1, 6)]
    assert all(0.0 <= t.risk_score <= 1.0 for t in traces)
    assert traces[0].stale_days["behavior"] == 0.0
    assert traces[-1].stale_days["behavior"] == 4.0
    assert not traces[0].abstain and traces[-1].abstain_reason == "stale_state"
