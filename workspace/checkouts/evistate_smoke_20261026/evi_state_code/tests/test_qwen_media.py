"""Mechanics tests use injected fakes, never pretend they are pretrained features."""

import hashlib
import importlib
import importlib.util
import json

import pytest


def module():
    assert importlib.util.find_spec("evi_state.training.qwen_media"), (
        "bounded local Qwen media implementation is missing"
    )
    return importlib.import_module("evi_state.training.qwen_media")


def row(**updates):
    result = {
        "kind": "evidence", "user_id": "u1", "business_type": "COMMENT",
        "date": "20261020", "modality": "content_text", "evidence_id": "text1",
        "locator": "ledger://text/1", "origin": "comment",
        "content_time": 1792454400, "available_time": 1792454401,
        "source_version": "evistate_timefix_v1", "record_version": 1,
        "record_status": "active", "text": "hello", "custom_metadata": {"frame": 2},
    }
    result.update(updates)
    return result


@pytest.fixture
def checkpoint(tmp_path):
    path = tmp_path / "qwen"
    path.mkdir()
    # Official 4B structural dimensions, but intentionally FAKE test weights.
    config = {
        "model_type": "qwen3_vl", "architectures": ["Qwen3VLForConditionalGeneration"],
        "text_config": {
            "model_type": "qwen3_vl_text", "hidden_size": 2560,
            "intermediate_size": 9728, "num_hidden_layers": 36,
            "num_attention_heads": 32, "num_key_value_heads": 8,
            "head_dim": 128, "vocab_size": 151936,
        },
        "vision_config": {
            "model_type": "qwen3_vl", "depth": 24, "hidden_size": 1024,
            "out_hidden_size": 2560, "intermediate_size": 4096, "num_heads": 16,
            "patch_size": 16, "spatial_merge_size": 2, "temporal_patch_size": 2,
            "in_channels": 3, "deepstack_visual_indexes": [5, 11, 17],
        },
    }
    (path / "config.json").write_text(json.dumps(config))
    for name in ("preprocessor_config.json", "tokenizer_config.json", "tokenizer.json"):
        (path / name).write_text("{}")
    (path / "model.safetensors").write_bytes(b"fake, not real weights")
    return path


class FakeBackend:
    dimension = 2560

    def __init__(self):
        self.calls = []

    def prepare(self, payload, modality):
        if isinstance(payload, str) and len(payload.split()) > 512:
            raise ValueError("text token overflow")
        return payload

    def encode(self, prepared, modality):
        self.calls.append(modality)
        return [2.0 if modality == "content_text" else 3.0] * self.dimension


def encode(checkpoint, tmp_path, rows, **kwargs):
    source = tmp_path / "media_raw.jsonl"
    source.write_text("".join(json.dumps(item) + "\n" for item in rows))
    return module().encode_jsonl(
        input_path=source, output_path=tmp_path / "encoded.jsonl",
        model_path=checkpoint, encoder_version="qwen-4b-v1", device="cpu",
        backend_factory=lambda path, device: FakeBackend(), **kwargs,
    )


def test_preserves_all_metadata_and_raw_content_digest(checkpoint, tmp_path):
    image = tmp_path / "local.png"
    image.write_bytes(b"test-only fake image")
    raw = row(modality="content_image", image_path=str(image), evidence_id="img1")
    raw.pop("text")
    assert encode(checkpoint, tmp_path, [row(), raw], max_records=2) == 2
    outputs = [json.loads(line) for line in (tmp_path / "encoded.jsonl").read_text().splitlines()]
    for original, output in zip([row(), raw], outputs, strict=True):
        for key, value in original.items():
            assert output[key] == value
        assert len(output["values"]) == 2560
        assert output["encoder_version"] == "qwen-4b-v1"
        assert len(output["model_digest"]) == 64
        assert all(output[key] == value for key, value in original.items())
    assert outputs[0]["values"] == [2.0] * 2560
    assert outputs[1]["values"] == [3.0] * 2560
    assert outputs[0]["input_digest"] == hashlib.sha256(b"hello").hexdigest()
    assert outputs[1]["input_digest"] == hashlib.sha256(image.read_bytes()).hexdigest()


@pytest.mark.parametrize("field", [
    "kind", "content_time", "available_time", "record_version", "source_version",
    "record_status", "origin", "evidence_id", "locator", "user_id", "date", "business_type",
])
def test_no_synthesized_metadata(checkpoint, tmp_path, field):
    raw = row()
    del raw[field]
    with pytest.raises(ValueError):
        encode(checkpoint, tmp_path, [raw])
    assert not (tmp_path / "encoded.jsonl").exists()


@pytest.mark.parametrize("updates", [
    {"kind": "anchor"}, {"content_time": True}, {"available_time": "1792454401"},
    {"available_time": 1792454399}, {"available_time": 1792454401000},
    {"record_version": True}, {"record_version": 0}, {"record_status": "retracted"},
    {"source_version": "old"}, {"date": "20260230"}, {"business_type": "comment"},
    {"image_path": "/tmp/x"}, {"text": ""}, {"modality": "behavior"},
    {"values": [1]}, {"encoder_version": "clip-v1"},
])
def test_invalid_raw_rows_fail_before_output(checkpoint, tmp_path, updates):
    with pytest.raises(ValueError):
        encode(checkpoint, tmp_path, [row(**updates)])
    assert not (tmp_path / "encoded.jsonl").exists()


@pytest.mark.parametrize("count,limit", [(0, 1), (2, 1), (65, 64), (1, 0), (1, 65)])
def test_row_overflow_is_not_silent_truncation(checkpoint, tmp_path, count, limit):
    with pytest.raises(ValueError):
        encode(checkpoint, tmp_path, [row(evidence_id=str(i)) for i in range(count)],
               max_records=limit)
    assert not (tmp_path / "encoded.jsonl").exists()


def test_64_rows_allowed(checkpoint, tmp_path):
    assert encode(checkpoint, tmp_path, [row(evidence_id=str(i)) for i in range(64)],
                  max_records=64) == 64


def test_preflight_checks_all_rows_without_forward_or_output(checkpoint, tmp_path):
    backend = FakeBackend()
    source = tmp_path / "raw.jsonl"
    source.write_text(json.dumps(row()) + "\n")
    assert module().encode_jsonl(
        input_path=source, output_path=tmp_path / "encoded.jsonl",
        model_path=checkpoint, encoder_version="v1", device="cpu", preflight=True,
        backend_factory=lambda path, device: backend,
    ) == 1
    assert backend.calls == []
    assert not (tmp_path / "encoded.jsonl").exists()


def test_preflight_rejects_text_overflow(checkpoint, tmp_path):
    with pytest.raises(ValueError, match="overflow"):
        encode(checkpoint, tmp_path, [row(text="word " * 513)], preflight=True)


@pytest.mark.parametrize("mutation", ["clip", "layers", "vision", "missing_weights",
                                    "missing_processor", "missing_shard", "remote_code"])
def test_checkpoint_preflight_rejects_wrong_or_incomplete_assets(checkpoint, tmp_path, mutation):
    config = json.loads((checkpoint / "config.json").read_text())
    if mutation == "clip":
        config["model_type"] = "clip"
    if mutation == "layers":
        config["text_config"]["num_hidden_layers"] = 32
    if mutation == "vision":
        config["vision_config"]["out_hidden_size"] = 2048
    if mutation == "remote_code":
        config["auto_map"] = {"AutoModel": "custom.Model"}
    (checkpoint / "config.json").write_text(json.dumps(config))
    if mutation == "missing_weights":
        (checkpoint / "model.safetensors").unlink()
    if mutation == "missing_processor":
        (checkpoint / "preprocessor_config.json").unlink()
    if mutation == "missing_shard":
        (checkpoint / "model.safetensors").unlink()
        (checkpoint / "model.safetensors.index.json").write_text(json.dumps({
            "weight_map": {"model.visual.weight": "missing.safetensors"},
        }))
    with pytest.raises((ValueError, FileNotFoundError)):
        encode(checkpoint, tmp_path, [row()], preflight=True)


def test_digest_changes_with_weights_and_preprocessing(checkpoint):
    first = module().checkpoint_digest(checkpoint)
    (checkpoint / "tokenizer.json").write_text('{"changed": true}')
    second = module().checkpoint_digest(checkpoint)
    assert second != first
    (checkpoint / "model.safetensors").write_bytes(b"other fake weights")
    assert module().checkpoint_digest(checkpoint) != second


@pytest.mark.parametrize("vector", [[], [1], [float("nan")] * 2560, [True] * 2560,
                                   [0.0] * 2560, [1e40] * 2560])
def test_invalid_backend_features_are_not_published(checkpoint, tmp_path, vector):
    source = tmp_path / "raw.jsonl"
    source.write_text(json.dumps(row()) + "\n")
    backend = FakeBackend()
    backend.encode = lambda prepared, modality: vector
    with pytest.raises(ValueError):
        module().encode_jsonl(
            input_path=source, output_path=tmp_path / "encoded.jsonl",
            model_path=checkpoint, encoder_version="v1", device="cpu",
            backend_factory=lambda path, device: backend,
        )
    assert not (tmp_path / "encoded.jsonl").exists()
    assert not list(tmp_path.glob(".qwen-media-*"))


def test_existing_output_and_model_directory_output_are_refused(checkpoint, tmp_path):
    output = tmp_path / "encoded.jsonl"
    output.write_text("keep")
    with pytest.raises(FileExistsError):
        encode(checkpoint, tmp_path, [row()])
    assert output.read_text() == "keep"
    with pytest.raises(ValueError):
        module().encode_jsonl(
            input_path=tmp_path / "media_raw.jsonl", output_path=checkpoint / "output.jsonl",
            model_path=checkpoint, encoder_version="v1", device="cpu",
            backend_factory=lambda path, device: FakeBackend(),
        )


def test_pooling_uses_postmerger_tuple_and_masked_language_hidden_state():
    torch = pytest.importorskip("torch")
    adapter = module().LocalQwenBackend.__new__(module().LocalQwenBackend)
    adapter._torch = torch
    adapter._device = torch.device("cpu")

    class BaseModel:
        def __call__(self, **kwargs):
            assert kwargs["use_cache"] is False and kwargs["return_dict"] is True
            assert torch.is_inference_mode_enabled()
            from types import SimpleNamespace
            return SimpleNamespace(last_hidden_state=torch.tensor(
                [[[1., 2.], [3., 6.], [100., 200.]]],
            ))

        def get_image_features(self, **kwargs):
            assert "pixel_values" in kwargs and "image_grid_thw" in kwargs
            return (torch.tensor([[2., 4.], [6., 8.]]),), [torch.full((2, 2), 999.)]

    adapter._model = BaseModel()
    adapter.dimension = 2
    assert adapter.encode({
        "input_ids": torch.tensor([[1, 2, 0]]),
        "attention_mask": torch.tensor([[1, 1, 0]]),
    }, "content_text") == [2., 4.]
    assert adapter.encode({
        "pixel_values": torch.ones(4, 6), "image_grid_thw": torch.tensor([[1, 2, 2]]),
    }, "content_image") == [4., 6.]


def test_real_tiny_random_qwen_adapter_without_checkpoint_claim():
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    if transformers.__version__ != "4.57.6":
        pytest.skip("API test requires transformers==4.57.6")
    from transformers import Qwen3VLConfig, Qwen3VLModel

    torch.manual_seed(3)
    config = Qwen3VLConfig(
        text_config={
            "vocab_size": 32, "hidden_size": 16, "intermediate_size": 32,
            "num_hidden_layers": 1, "num_attention_heads": 2,
            "num_key_value_heads": 1, "head_dim": 8,
            "rope_scaling": {"rope_type": "default", "mrope_section": [1, 1, 2]},
        },
        vision_config={
            "depth": 1, "hidden_size": 16, "intermediate_size": 32,
            "num_heads": 2, "out_hidden_size": 16, "patch_size": 2,
            "spatial_merge_size": 2, "temporal_patch_size": 2,
            "num_position_embeddings": 16, "deepstack_visual_indexes": [],
        },
        image_token_id=28, video_token_id=29,
        vision_start_token_id=30, vision_end_token_id=31,
    )
    model = Qwen3VLModel(config).eval().requires_grad_(False)
    adapter = module().LocalQwenBackend.__new__(module().LocalQwenBackend)
    adapter._torch, adapter._device, adapter._model = torch, torch.device("cpu"), model
    adapter.dimension = 16
    text = {"input_ids": torch.tensor([[1, 2, 3]]), "attention_mask": torch.ones(1, 3)}
    image = {"pixel_values": torch.randn(16, 24),
             "image_grid_thw": torch.tensor([[1, 4, 4]])}
    with torch.inference_mode():
        expected_text = model(**text, use_cache=False).last_hidden_state.mean(1)[0].tolist()
        merged, deepstack = model.get_image_features(**image)
        assert merged[0].shape == (4, 16) and deepstack == []
        expected_image = merged[0].mean(0).tolist()
    assert adapter.encode(text, "content_text") == pytest.approx(expected_text)
    assert adapter.encode(image, "content_image") == pytest.approx(expected_image)


def test_group_images_are_encoded_individually_then_pooled(checkpoint, tmp_path):
    paths = [tmp_path / "first.png", tmp_path / "second.png"]
    for path, data in zip(paths, (b"first", b"second"), strict=True):
        path.write_bytes(data)
    raw = row(modality="content_image", images=[
        {"image_path": str(path), "image_bytes_sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
        for path in paths
    ])
    raw.pop("text")
    source = tmp_path / "raw.jsonl"
    source.write_text(json.dumps(raw) + "\n")
    backend = FakeBackend()
    backend.encode = lambda data, modality: [2.0 if data == b"first" else 4.0] * 2560
    module().encode_jsonl(
        input_path=source, output_path=tmp_path / "group.jsonl", model_path=checkpoint,
        encoder_version="fixture", device="cpu",
        backend_factory=lambda path, device: backend,
    )
    result = json.loads((tmp_path / "group.jsonl").read_text())
    assert result["values"] == [3.0] * 2560
    assert result["images"] == raw["images"]
    paths[0].write_bytes(b"changed")
    with pytest.raises(ValueError, match="changed"):
        module()._payload(raw)


@pytest.mark.parametrize("count", [17, 64, 65])
def test_local_image_count_bound_is_distinct_from_content_supply_cap(
    checkpoint, tmp_path, count,
):
    image = tmp_path / "image.png"
    image.write_bytes(b"fixture image")
    raw = row(modality="content_image", images=[{"image_path": str(image)}] * count)
    raw.pop("text")
    if count <= 64:
        assert encode(checkpoint, tmp_path, [raw], preflight=True) == 1
    else:
        with pytest.raises(ValueError, match="1..64"):
            encode(checkpoint, tmp_path, [raw], preflight=True)
