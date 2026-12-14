import json
import sys
from datetime import date, datetime, timezone

import pytest

from omnirisk.label_builder import ResolvedLabel
from omnirisk.posttrain import launch_sft
from omnirisk.posttrain.sft_data import build_sft_example
from omnirisk.schema import DayPacket, EvidenceEnvelope, EvidenceKind, ImageItem, LabelSource, LabelStrength, SemanticType, TextItem

UTC = timezone.utc
T = datetime(2026, 9, 1, 12, tzinfo=UTC)


def _packet():
    text = TextItem("t1", "u1", "buy followers here", "en", T, T)
    img = ImageItem("i1", "u1", "imgs/i1.png", T, T, "h1")
    return DayPacket(
        "u1",
        date(2026, 9, 1),
        T,
        texts=[EvidenceEnvelope("t1", "u1", SemanticType.CONTENT, EvidenceKind.EVENT_DELTA, T, T, "v", "l", payload=text)],
        images=[EvidenceEnvelope("i1", "u1", SemanticType.IMAGE, EvidenceKind.EVENT_DELTA, T, T, "v", "l", payload=img)],
    )


def _label(strength=LabelStrength.STRONG, conflict=False):
    return ResolvedLabel("u1", date(2026, 9, 1), "p1", 1.0, 1.0, strength, (LabelSource.REVIEW,), conflict)


def test_sft_example_matches_official_format():
    s = build_sft_example([_packet()], _label(), "no fake engagement", cited_evidence=["t1"])
    human, gpt = s["conversations"]
    assert (human["from"], gpt["from"]) == ("human", "gpt")
    assert human["value"].count("<image>") == len(s["image"]) == 1
    assert "[t1]" in human["value"]
    assert json.loads(gpt["value"]) == {"risk": 1, "evidence_ids": ["t1"]}


def test_sft_skips_weak_and_conflicting_labels():
    assert build_sft_example([_packet()], _label(LabelStrength.WEAK), "p") is None
    assert build_sft_example([_packet()], _label(conflict=True), "p") is None


def test_dpo_pair_uses_review_label_for_chosen_and_flip_for_rejected():
    from omnirisk.posttrain.dpo_data import build_dpo_example

    s = build_dpo_example([_packet()], _label(), "no fake engagement", cited_evidence=["t1", "missing"], image_root="/data")
    user, chosen = s["messages"]
    assert (user["role"], chosen["role"]) == ("user", "assistant")
    assert json.loads(chosen["content"]) == {"risk": 1, "evidence_ids": ["t1"]}
    assert json.loads(s["rejected_response"]) == {"risk": 0, "evidence_ids": []}
    assert s["images"] == ["/data/imgs/i1.png"] and user["content"].count("<image>") == 1
    sft = build_sft_example([_packet()], _label(), "no fake engagement")
    assert sft["conversations"][0]["value"] == user["content"]
    assert build_dpo_example([_packet()], _label(LabelStrength.MEDIUM), "p") is None


def test_launcher_registers_datasets_and_calls_official_train(tmp_path, monkeypatch):
    root = tmp_path / "qwen-vl-finetune"
    (root / "qwenvl" / "train").mkdir(parents=True)
    (root / "qwenvl" / "__init__.py").write_text("")
    (root / "qwenvl" / "data").mkdir()
    (root / "qwenvl" / "data" / "__init__.py").write_text("data_dict = {'upstream': {}}\n")
    (root / "qwenvl" / "train" / "__init__.py").write_text("")
    (root / "qwenvl" / "train" / "train_qwen.py").write_text(
        "import qwenvl.data as d\nCALLS = []\n"
        "def train(attn_implementation):\n    CALLS.append((attn_implementation, sorted(d.data_dict)))\n"
    )
    reg = tmp_path / "datasets.json"
    reg.write_text(json.dumps({"omnirisk_sft_train": {"annotation_path": "a.jsonl", "data_path": ""}}))
    monkeypatch.setenv("QWEN_VL_FINETUNE_DIR", str(root))
    monkeypatch.setenv("OMNIRISK_QWEN_DATASETS", str(reg))
    monkeypatch.setenv("ATTN_IMPL", "sdpa")
    monkeypatch.setattr(sys, "path", list(sys.path))
    for mod in [m for m in sys.modules if m == "qwenvl" or m.startswith("qwenvl.")]:
        monkeypatch.delitem(sys.modules, mod)

    launch_sft.main()
    from qwenvl.train.train_qwen import CALLS

    assert CALLS == [("sdpa", ["omnirisk_sft_train", "upstream"])]

    reg.write_text(json.dumps({"upstream": {}}))
    with pytest.raises(ValueError):
        launch_sft.main()
