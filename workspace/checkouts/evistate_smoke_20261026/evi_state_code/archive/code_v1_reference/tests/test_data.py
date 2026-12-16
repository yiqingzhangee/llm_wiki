from datetime import date, datetime, timedelta, timezone

from omnirisk.config import DataConfig
from omnirisk.decision_trace import select_citations
from omnirisk.dedup import dedup_images, dedup_texts
from omnirisk.event_builder import build_events, cap_items, select_requests, sessionize
from omnirisk.label_builder import build_training_view, estimate_reliability
from omnirisk.ledger import EvidenceLedger, cutoff_for, day_of
from omnirisk.schema import (
    EvidenceEnvelope,
    EvidenceKind,
    IdSource,
    ImageItem,
    Label,
    LabelSource,
    LabelStrength,
    Request,
    SemanticType,
    TextItem,
)
from omnirisk.sequence import build_day_packets, evidence_prefix_hash, is_no_change

UTC = timezone.utc
CFG = DataConfig()
D0 = date(2026, 9, 1)


def at(day_offset: int, hour: int = 12, minute: int = 0) -> datetime:
    return datetime(2026, 9, 1, hour, minute, tzinfo=UTC) + timedelta(days=day_offset)


def env(eid: str, t: datetime, st=SemanticType.STATISTICS, payload=None, user="u1") -> EvidenceEnvelope:
    return EvidenceEnvelope(eid, user, st, EvidenceKind.OBSERVATION, t, t, "v1", f"loc:{eid}", payload=payload or {"x": 1})


def req(rid, t, scene="s", obj="o", result="ok", event_id=None, error=None) -> Request:
    return Request(rid, "u1", t, t, scene, obj, result, error_code=error, event_id=event_id)


# ---------- ledger ----------


def test_day_boundaries():
    assert day_of(cutoff_for(D0, CFG), CFG) == D0
    assert day_of(cutoff_for(D0, CFG) + timedelta(seconds=1), CFG) == D0 + timedelta(days=1)


def test_ledger_point_in_time_correction_and_retraction():
    led = EvidenceLedger()
    led.append(env("e1", at(0), payload={"x": 1}))
    led.correct("e1", at(2), payload={"x": 2})
    assert led.as_of("e1", at(1)).payload == {"x": 1}
    assert led.as_of("e1", at(2)).payload == {"x": 2}
    led.retract("e1", at(3))
    assert led.as_of("e1", at(3)) is None
    assert led.as_of("e1", at(0) - timedelta(seconds=1)) is None


def test_prefix_hash_changes_on_late_correction():
    led = EvidenceLedger()
    led.append(env("e1", at(0)))
    before = evidence_prefix_hash(led, "u1", cutoff_for(D0 + timedelta(days=2), CFG), D0 + timedelta(days=1), CFG)
    led.correct("e1", at(2), payload={"x": 9})
    after = evidence_prefix_hash(led, "u1", cutoff_for(D0 + timedelta(days=2), CFG), D0 + timedelta(days=1), CFG)
    assert before != after


# ---------- events ----------


def test_sessionize_splits_on_gap_and_keeps_upstream_ids():
    rs = [req("r1", at(0, 12, 0)), req("r2", at(0, 12, 4)), req("r3", at(0, 12, 10)), req("r4", at(0, 13), event_id="E")]
    groups = sessionize(rs, 5.0)
    sizes = sorted((src.value, len(g)) for _, src, g in groups)
    assert sizes == [("sessionized", 1), ("sessionized", 2), ("upstream", 1)]


def test_select_requests_head_tail_mid():
    rs = [req(f"r{i:03d}", at(0, 0) + timedelta(seconds=i)) for i in range(100)]
    kept = select_requests(rs, 32, 8, 16, 8)
    assert len(kept) == 32
    assert kept[:8] == rs[:8] and kept[-16:] == rs[-16:]


def test_events_cut_at_day_and_stats_use_all_requests():
    rs = [req(f"r{i:03d}", at(0, 23, 0) + timedelta(seconds=10 * i), event_id="E", error="x" if i % 2 else None) for i in range(40)]
    rs.append(req("late", at(1, 0, 1), event_id="E"))
    events = build_events(rs, CFG)
    assert [e.event_id for e in events] == ["E@2026-09-01", "E@2026-09-02"]
    assert len(events[0].requests) == 32 and events[0].stats["request_count"] == 40
    assert events[0].stats["error_rate"] == 0.5


def test_cap_items_is_deterministic_and_stratified():
    items = [(i, "a" if i < 90 else "b") for i in range(100)]
    picked = cap_items(items, 10, time_key=lambda x: x[0], stratum_key=lambda x: x[1])
    assert picked == cap_items(list(reversed(items)), 10, lambda x: x[0], lambda x: x[1])
    assert sum(1 for x in picked if x[1] == "b") == 5


# ---------- dedup ----------


def test_text_dedup_respects_context():
    t = lambda i, txt, ctx="c": TextItem(f"t{i}", "u1", txt, "en", at(0), at(0, 12, i), context=ctx)  # noqa: E731
    groups = dedup_texts([t(0, "Hello  World"), t(1, "hello world"), t(2, "hello world", ctx="other")], at(1))
    assert sorted(len(g.members) for g in groups) == [1, 2]
    assert groups[0].repeat_features()["repeat_count"] == 2


def test_image_dedup_blocks_different_ocr():
    img = lambda i, ph, ocr="": ImageItem(f"i{i}", "u1", "uri", at(0), at(0, 12, i), f"h{i}", ph, ocr)  # noqa: E731
    groups = dedup_images([img(0, 0b1111), img(1, 0b1110), img(2, 0b1111, ocr="pay here")], at(1))
    assert sorted(len(g.members) for g in groups) == [1, 2]


# ---------- labels ----------


def lab(user, src, value, matured=True):
    t = at(0)
    return Label(user, D0, "p1", src, value, t, t if matured else at(30))


def test_training_view_rules():
    labels = [
        lab("a", LabelSource.REPORT, 1), lab("a", LabelSource.REVIEW, 0),  # strong overrides weak
        lab("b", LabelSource.REPORT, 1), lab("b", LabelSource.REVIEW, 1),
        lab("c", LabelSource.REVIEW, 1), lab("c", LabelSource.REVIEW, 0),  # conflict
        lab("d", LabelSource.REPORT, 1),  # weak only
        lab("e", LabelSource.REVIEW, 1, matured=False),  # immature
        lab("f", LabelSource.INTERCEPT, 0),  # non-positive weak/medium is not a negative
    ]
    rel = estimate_reliability(labels, at(1))
    view = build_training_view(labels, at(1), rel)
    get = lambda u: view[(u, D0, "p1")]  # noqa: E731
    assert get("a").target == 0.0 and get("a").strength is LabelStrength.STRONG
    assert get("c").conflict and get("c").weight == 0.0
    assert get("d").target == rel[LabelStrength.WEAK].soft_target == 0.5
    assert ("e", D0, "p1") not in view and ("f", D0, "p1") not in view
    assert rel[LabelStrength.MEDIUM].weight == 0.0


# ---------- sequence ----------


def test_packets_respect_available_time_and_no_change():
    led = EvidenceLedger()
    led.append(env("s0", at(0), payload={"x": 1}))
    led.append(env("s1", at(1), payload={"x": 1}))
    late = EvidenceEnvelope("late", "u1", SemanticType.STATISTICS, EvidenceKind.OBSERVATION, at(1), at(3), "v1", "l", payload={"x": 5})
    led.append(late)
    packets = build_day_packets(led, "u1", D0 + timedelta(days=3), CFG, window_days=4)
    assert [sorted(e.evidence_id for e in p.observations.values()) for p in packets] == [["s0"], ["s1"], [], ["late"]]
    assert is_no_change(packets[0], packets[1]) and is_no_change(packets[1], packets[2])
    assert not is_no_change(packets[2], packets[3])


def test_citation_quota():
    scores = {"a1": 0.9, "a2": 0.8, "a3": 0.7, "b1": 0.1}
    mod = {"a1": "behavior", "a2": "behavior", "a3": "behavior", "b1": "image"}
    assert select_citations(scores, mod, quota_per_modality=2, max_total=10) == ["a1", "a2", "b1"]


def test_envelope_requires_timezone():
    import pytest

    with pytest.raises(ValueError):
        EvidenceEnvelope("x", "u", SemanticType.BEHAVIOR, EvidenceKind.EVENT_DELTA, datetime(2026, 1, 1), at(0), "v", "l", id_source=IdSource.UPSTREAM)
