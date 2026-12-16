import json
import random
from datetime import date, datetime, timedelta, timezone

import pytest
import torch

from omnirisk.config import TrainConfig
from omnirisk.label_builder import ResolvedLabel
from omnirisk.schema import (
    DayPacket,
    Event,
    EvidenceEnvelope,
    EvidenceKind,
    IdSource,
    ImageItem,
    LabelSource,
    LabelStrength,
    Request,
    SemanticType,
    TextItem,
)
from omnirisk.training import behavior, relation, statistics  # noqa: F401
from omnirisk.training.behavior import train as behavior_train
from omnirisk.training.content.sft_data import build_content_sft_example
from omnirisk.training.image.sft_data import build_image_sft_example
from omnirisk.training.probe import ProbeTrainer, build_samples
from omnirisk.training.relation import train as relation_train
from omnirisk.training.statistics import train as statistics_train

UTC = timezone.utc
T = datetime(2026, 9, 1, 12, tzinfo=UTC)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def _event(risky: bool, i: int) -> Event:
    result = "fail" if risky else "ok"
    reqs = tuple(
        Request(f"r{i}-{k}", "u", T + timedelta(seconds=k), T, "login", "o", result, error_code="e" if risky else None)
        for k in range(3)
    )
    return Event(f"e{i}", "u", "login", "login", T, T, T, IdSource.UPSTREAM, reqs, {"request_count": 3.0, "error_rate": float(risky)})


def _packet(risky: bool, i: int) -> DayPacket:
    ev = EvidenceEnvelope(f"e{i}", "u", SemanticType.BEHAVIOR, EvidenceKind.EVENT_DELTA, T, T, "v", "l", payload=_event(risky, i))
    stats = EvidenceEnvelope(f"s{i}", "u", SemanticType.STATISTICS, EvidenceKind.OBSERVATION, T, T, "v", "l",
                             payload={"logins": 9.0 if risky else 1.0, "age_days": None})
    rel = EvidenceEnvelope(f"g{i}", "u", SemanticType.RELATION, EvidenceKind.OBSERVATION, T, T, "v", "l",
                           payload=[[1.0 if risky else -1.0, 0.5, 0.0, 0.0]])
    text = EvidenceEnvelope(f"t{i}", "u", SemanticType.CONTENT, EvidenceKind.EVENT_DELTA, T, T, "v", "l",
                            payload=TextItem(f"t{i}", "u", "hello", "en", T, T))
    img = EvidenceEnvelope(f"i{i}", "u", SemanticType.IMAGE, EvidenceKind.EVENT_DELTA, T, T, "v", "l",
                           payload=ImageItem(f"i{i}", "u", f"img/{i}.png", T, T, "h"))
    return DayPacket("u", date(2026, 9, 1), T, events=[ev], texts=[text], images=[img],
                     observations={SemanticType.STATISTICS: stats, SemanticType.RELATION: rel})


def _label(risky: bool, weight: float = 1.0) -> ResolvedLabel:
    return ResolvedLabel("u", date(2026, 9, 1), "p1", float(risky), weight, LabelStrength.STRONG, (LabelSource.REVIEW,), False)


@pytest.mark.parametrize("module", [behavior_train, statistics_train, relation_train], ids=["behavior", "statistics", "relation"])
def test_each_modality_probe_trains(module):
    random.seed(0)
    torch.manual_seed(0)
    windows = [([_packet(i % 2 == 0, i)], _label(i % 2 == 0)) for i in range(32)]
    windows.append(([_packet(True, 99)], _label(True, weight=0.0)))
    samples = build_samples(windows, module.extract)
    assert len(samples) == 32
    encoder = module.build_encoder(samples)
    cfg = TrainConfig(device=DEVICE, amp_dtype="none", epochs=15, batch_size=16, lr=3e-3)
    trainer = ProbeTrainer(encoder, module.pool, encoder.dim, cfg)
    losses = trainer.fit(samples)
    assert losses[-1] < losses[0]
    probs = trainer.predict([s.input for s in samples])
    assert probs[0] > probs[1]


def test_missing_modality_is_skipped_not_zero_filled():
    p = _packet(True, 0)
    p.observations.pop(SemanticType.STATISTICS)
    assert statistics_train.extract([p]) is None


def test_content_and_image_sft_only_render_their_modality():
    p = _packet(True, 0)
    content = build_content_sft_example([p], _label(True), "policy", cited_evidence=["t0", "i0"])
    image = build_image_sft_example([p], _label(True), "policy", cited_evidence=["t0", "i0"])
    assert "image" not in content and "[e0]" not in content["conversations"][0]["value"]
    assert json.loads(content["conversations"][1]["value"])["evidence_ids"] == ["t0"]
    assert image["image"] == ["img/0.png"] and "[t0]" not in image["conversations"][0]["value"]
    assert json.loads(image["conversations"][1]["value"])["evidence_ids"] == ["i0"]
