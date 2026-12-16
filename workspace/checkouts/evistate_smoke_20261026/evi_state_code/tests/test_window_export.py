"""One-anchor export boundaries; fixtures are synthetic, not production receipts."""

import copy
import hashlib
import json

import pytest

from evi_state.training import window_export


@pytest.fixture
def supplies(tmp_path):
    common = {
        "date": "20261004", "business_type": "COMMENT",
        "user_id": "6985468311510647814", "as_of_time": 1791141077,
        "data_version": "evistate_timefix_v1", "export_row_count": 7,
    }
    payloads = {
        "ANCHOR": {"anchor": True},
        "BEHAVIOR_SEQUENCE": {
            "event_ids": ["event-a"], "event_names": ["comment"],
            "event_times": [1791072000], "available_times": [1791075599],
            "request_counts": [2], "raw_event_count": 1,
            "selected_event_count": 1, "is_truncated": False,
        },
        "STATISTICS": {
            "feature_snapshot_date": "20261003", "behavior_missing_flag": 0,
            "vv_1d": 2, "comment_cnt_1d": 3, "publish_cnt_1d": 4, "like_cnt_click_1d": 5,
        },
        "CONTENT_TEXT": {
            "report_content_ids": ["content-a"], "post_content_ids": [],
            "report_comment_texts": ["hello"], "post_comment_texts": [],
            "report_title_texts": [], "post_title_texts": [],
            "report_video_ocr_texts": [], "post_video_ocr_texts": [],
            "report_video_asr_texts": [], "post_video_asr_texts": [],
            "raw_content_count": 1, "selected_content_count": 1, "is_truncated": False,
        },
        "CONTENT_IMAGE": {
            "report_comment_id_list": ["content-a"], "post_comment_id_list": [],
            "report_comment_pic_url_list": [["https://example.test/image"]],
            "post_comment_pic_url_list": [],
            "raw_content_count": 1, "selected_content_count": 1,
            "selected_image_count": 1, "is_truncated": False,
        },
    }
    raw = [dict(common, feature=feature, payload_json=json.dumps(payload))
           for feature, payload in payloads.items()]
    content = {
        "source_date": "20261003", "content_domain": "COMMENT", "content_type": "COMMENT",
        "dwd_data_version": "20261003_run_001", "source_content_id": "content-a",
        "source_type": "HUMAN_REVIEW", "source_group": "REPORT",
        "source_record_id": "report-a", "evidence_id": "evidence-a",
        "record_version": 1, "record_status": "ACTIVE",
        "content_time": 1791072000, "available_time": 1791072000,
        "version_rank": 1, "representative_rank": 1, "version_tie_count": 1,
        "comment_text": "hello", "title": None, "ocr_text": None, "asr_text": None,
        "images": [{"image_id": "image-a", "image_url": "https://example.test/image",
                    "image_hash": "upstream-url-hash", "content_time": 1791072000,
                    "available_time": 1791072000}],
    }
    for modality in ("content_text", "content_image"):
        raw.append(dict(common, feature="RAW_MEDIA", payload_json=json.dumps(
            dict(content, modality=modality))))
    sidecar = dict(
        common, modality="statistics", evidence_id="stats-a",
        locator="hive://statistics/20261003/stats-a", origin="user_verified_snapshot",
        available_time=1791072000, provenance="receipt: source publication time",
    )
    image = tmp_path / "image.bin"
    image.write_bytes(b"local-image")
    index = {"image-a": "image.bin"}
    return raw, [sidecar], {"comment": 0, "publish": 1}, index, tmp_path


def convert(supplies):
    raw, sidecar, vocabulary, index, root = supplies
    return window_export.convert_rows(
        raw, sidecar, vocabulary, image_index=index, image_root=root,
    )


def change_payload(supplies, feature, **changes):
    row = next(row for row in supplies[0] if row["feature"] == feature)
    payload = json.loads(row["payload_json"])
    payload.update(changes)
    row["payload_json"] = json.dumps(payload)


def encoded(media):
    return [dict(row, values=[0.2, 0.3], encoder_version="qwen-pinned",
                 model_digest="model-sha256", input_digest="encoder-input-sha256")
            for row in media]


def test_convert_and_merge_preserve_citations_and_raw_payloads(supplies):
    base, media = convert(supplies)
    assert [row["modality"] for row in base[1:]] == ["behavior", "statistics"]
    assert base[1]["values"][:2] == [1.0, 0.0]
    assert base[2]["values"] == [2, 3, 4, 5]
    assert base[2]["coverage_start_time"] == 1790985600
    assert base[2]["coverage_end_time"] == 1791072000
    assert media[0]["text"] == "comment_text: hello"
    assert media[0]["evidence_id"] == "evidence-a/text"
    assert media[1]["evidence_id"] == "evidence-a/image"
    assert media[1]["images"][0]["image_path"] == str(supplies[4] / "image.bin")
    assert media[1]["selected_raw_payload_digest"] != hashlib.sha256(b"local-image").hexdigest()
    merged = window_export.merge_rows(base, media, encoded(media))
    assert len(merged) == 5
    assert all("policy" not in row and "labels" not in row for row in merged)


@pytest.mark.parametrize("feature,changes", [
    ("BEHAVIOR_SEQUENCE", {"available_times": []}),
    ("BEHAVIOR_SEQUENCE", {"selected_event_count": 2}),
    ("BEHAVIOR_SEQUENCE", {"is_truncated": True}),
    ("BEHAVIOR_SEQUENCE", {"event_names": ["unknown"]}),
    ("BEHAVIOR_SEQUENCE", {"event_times": [1790467199]}),
    ("CONTENT_TEXT", {"selected_content_count": 2}),
    ("CONTENT_TEXT", {"report_comment_texts": ["wrong"]}),
    ("CONTENT_IMAGE", {"report_comment_pic_url_list": []}),
    ("CONTENT_IMAGE", {"selected_image_count": 2}),
    ("STATISTICS", {"feature_snapshot_date": "20261002"}),
    ("STATISTICS", {"behavior_missing_flag": 1}),
])
def test_invalid_supply_fails(supplies, feature, changes):
    change_payload(supplies, feature, **changes)
    with pytest.raises(ValueError):
        convert(supplies)


@pytest.mark.parametrize("field,value", [
    ("dwd_data_version", "old"), ("record_status", "RETRACTED"),
    ("version_rank", 2), ("version_tie_count", 2),
    ("content_time", 1790467199), ("available_time", 1791141078),
    ("source_group", "POST"), ("source_content_id", "unselected"),
])
def test_bad_media_source_fails(supplies, field, value):
    change_payload(supplies, "RAW_MEDIA", **{field: value})
    with pytest.raises(ValueError):
        convert(supplies)


def test_old_or_missing_sample_never_falls_back(supplies):
    for row in supplies[0]:
        row["data_version"] = "legacy"
    with pytest.raises(ValueError, match="version"):
        convert(supplies)
    with pytest.raises(ValueError, match="empty"):
        window_export.convert_rows([], [], {"comment": 0}, image_index={}, image_root=".")


def test_missing_supply_and_duplicate_anchor_fail(supplies):
    raw = supplies[0]
    raw.pop(1)
    with pytest.raises(ValueError):
        convert(supplies)
    raw.append(copy.deepcopy(raw[0]))
    with pytest.raises(ValueError):
        convert(supplies)


def test_statistics_never_invent_availability(supplies):
    del supplies[1][0]["available_time"]
    with pytest.raises(ValueError, match="available_time"):
        convert(supplies)


def test_statistics_requires_provenance(supplies):
    del supplies[1][0]["provenance"]
    with pytest.raises(ValueError, match="provenance"):
        convert(supplies)


@pytest.mark.parametrize("path", ["../outside.bin", "https://example.test/image", "/tmp/a"])
def test_unsafe_local_image_index_fails(supplies, path):
    supplies[3]["image-a"] = path
    with pytest.raises(ValueError, match="local"):
        convert(supplies)


def test_missing_local_image_remains_reference(supplies):
    supplies[3].clear()
    _, media = convert(supplies)
    assert "image_path" not in media[1]["images"][0]


def test_symlink_escape_fails(supplies, tmp_path_factory):
    outside = tmp_path_factory.mktemp("outside") / "outside.bin"
    outside.write_bytes(b"outside")
    (supplies[4] / "escape").symlink_to(outside)
    supplies[3]["image-a"] = "escape"
    with pytest.raises(ValueError, match="local"):
        convert(supplies)


@pytest.mark.parametrize("field,value", [
    ("evidence_id", "changed"), ("available_time", 1791072001),
    ("origin", "changed"), ("content_time", 1791072001),
    ("selected_raw_payload_digest", "changed"), ("text", "changed"),
])
def test_merge_rejects_changed_metadata(supplies, field, value):
    base, media = convert(supplies)
    rows = encoded(media)
    rows[0][field] = value
    with pytest.raises(ValueError):
        window_export.merge_rows(base, media, rows)


def test_merge_requires_all_and_validates_numeric_vectors(supplies):
    base, media = convert(supplies)
    with pytest.raises(ValueError):
        window_export.merge_rows(base, media, encoded(media)[:1])
    rows = encoded(media)
    rows[0]["values"] = [float("nan")]
    with pytest.raises(ValueError):
        window_export.merge_rows(base, media, rows)


def test_export_count_detects_truncation(supplies):
    for row in supplies[0]:
        row["export_row_count"] = 54
    with pytest.raises(ValueError, match="truncat"):
        convert(supplies)


def test_cli_publishes_separate_files_and_refuses_overwrite(supplies):
    raw, sidecar, vocabulary, index, root = supplies
    for name, rows in (("raw", raw), ("sidecar", sidecar)):
        (root / f"{name}.jsonl").write_text(
            "".join(json.dumps(row) + "\n" for row in rows))
    (root / "vocabulary.json").write_text(json.dumps(vocabulary))
    (root / "index.json").write_text(json.dumps(index))
    args = [
        "export", "--raw", str(root / "raw.jsonl"),
        "--statistics-provenance", str(root / "sidecar.jsonl"),
        "--event-vocabulary", str(root / "vocabulary.json"),
        "--image-index", str(root / "index.json"), "--image-root", str(root),
        "--output-dir", str(root / "output"),
    ]
    window_export.main(args)
    base = [json.loads(line) for line in (root / "output/evidence_base.jsonl")
            .read_text().splitlines()]
    assert len(base) == 3
    assert (root / "output/media_raw.jsonl").is_file()
    with pytest.raises(FileExistsError):
        window_export.main(args)


def test_export_qwen_merge_and_pretrain_integration(supplies, tmp_path):
    from test_qwen_media import FakeBackend, checkpoint

    from evi_state.training.qwen_media import encode_jsonl
    from evi_state.training.window_run import run_window

    base, media = convert(supplies)
    source, destination = tmp_path / "media.jsonl", tmp_path / "encoded.jsonl"
    source.write_text("".join(json.dumps(row) + "\n" for row in media))
    model = checkpoint.__wrapped__(tmp_path)
    count = encode_jsonl(
        input_path=source, output_path=destination, model_path=model,
        encoder_version="synthetic-qwen-interface-only", device="cpu", max_records=2,
        backend_factory=lambda path, device: FakeBackend(),
    )
    assert count == 2
    rows = [json.loads(line) for line in destination.read_text().splitlines()]
    merged = window_export.merge_rows(base, media, rows)
    result = run_window(merged, stage="pretrain")
    assert result["optimizer_steps"] == 1
    assert result["statistics_encoder"].startswith("rtdl-revisiting-models==0.0.2")
    assert result["tibmllm_contrastive_pretraining_connected"] is False
    assert result["changed_parameters_by_modality"]["statistics"] > 0


def test_authorized_source_cap_is_reconciled_without_requiring_new_approval():
    window_export._counts({
        "raw_event_count": 600, "selected_event_count": 512, "is_truncated": True,
    }, 512, 512, "event")
