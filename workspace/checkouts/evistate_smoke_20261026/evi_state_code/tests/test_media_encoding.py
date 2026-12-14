"""Contract tests with fake vectors; these do not validate a real CLIP model."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest


class FakeBackend:
    dimension = 3

    def encode_text(self, text):
        return [len(text), 2.0, 3.0]

    def encode_image(self, image_bytes):
        return [len(image_bytes), 4.0, 5.0]


@pytest.fixture
def model_path(tmp_path):
    model = tmp_path / "clip"
    model.mkdir()
    (model / "config.json").write_text('{"model_type": "clip", "projection_dim": 3}')
    (model / "model.safetensors").write_bytes(b"fake weights, not a real model")
    return model


def record(**updates):
    result = {
        "user_id": "user-1",
        "business_type": "COMMENT",
        "date": "20261026",
        "modality": "content_text",
        "evidence_id": "text-1",
        "locator": "ledger://text/1",
        "available_time": 1792972800,
        "source_version": "source-v2",
        "record_version": 2,
        "record_status": "active",
        "origin": "comment",
        "text": "hello",
    }
    result.update(updates)
    return result


def module():
    # An explicit assertion gives the initial TDD run a feature-missing failure.
    import importlib.util

    assert importlib.util.find_spec("evi_state.training.media_encoding"), (
        "local media encoding implementation is missing"
    )
    return importlib.import_module("evi_state.training.media_encoding")


def encoder(model_path, backend=None, version="clip-test-v1"):
    return module().MediaEncoder(
        model_path=model_path,
        encoder_version=version,
        device="cpu",
        backend_factory=lambda path, device: backend or FakeBackend(),
    )


def write_input(tmp_path, rows):
    path = tmp_path / "input.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    return path


def test_preserves_identity_order_versions_and_time(model_path, tmp_path):
    image = tmp_path / "image.png"
    image.write_bytes(b"image bytes")
    rows = [
        record(policy_version="private", risk_target=1),
        record(
            modality="content_image", evidence_id="image-2", image_path=str(image),
            record_status="retracted", record_version=3, available_time=1792972801,
        ),
    ]
    rows[1].pop("text")
    media = encoder(model_path)
    outputs = [media.encode(row) for row in rows]
    for raw, output in zip(rows, outputs, strict=True):
        for key in (
            "user_id", "business_type", "date", "modality", "evidence_id", "locator",
            "available_time", "source_version", "record_version", "record_status", "origin",
        ):
            assert output[key] == raw[key]
        assert len(output["values"]) == 3
        assert output["encoder_version"] == "clip-test-v1"
        assert len(output["input_digest"]) == 64
        assert "text" not in output and "image_path" not in output
        assert "policy_version" not in output and "risk_target" not in output
    assert outputs[0]["values"] == [5.0, 2.0, 3.0]
    assert outputs[1]["values"] == [11.0, 4.0, 5.0]


def test_cache_binds_content_version_and_model_assets(model_path, tmp_path):
    class CountingBackend(FakeBackend):
        calls = 0

        def encode_text(self, text):
            self.calls += 1
            return super().encode_text(text)

    backend = CountingBackend()
    media = encoder(model_path, backend)
    first = media.encode(record())
    repeated = media.encode(record(evidence_id="other", user_id="other"))
    assert backend.calls == 1
    assert repeated["evidence_id"] == "other"
    assert first["cache_key"] == repeated["cache_key"]
    repeated["values"][0] = -99
    assert media.encode(record())["values"][0] == 5
    assert media.encode(record(text="changed"))["cache_key"] != first["cache_key"]
    assert encoder(model_path, version="clip-test-v2").encode(record())["cache_key"] != (
        first["cache_key"]
    )
    (model_path / "model.safetensors").write_bytes(b"changed weights")
    assert encoder(model_path).encode(record())["cache_key"] != first["cache_key"]
    image = tmp_path / "local.png"
    image.write_bytes(b"first")
    row = record(modality="content_image", image_path=str(image))
    row.pop("text")
    before = media.encode(row)
    image.write_bytes(b"second")
    assert media.encode(row)["input_digest"] != before["input_digest"]


@pytest.mark.parametrize("updates", [
    {"user_id": ""}, {"business_type": "VIDEO"}, {"date": "20260230"},
    {"available_time": True}, {"available_time": 1792972800000},
    {"record_version": 0}, {"record_version": True}, {"record_status": "deleted"},
    {"source_version": ""}, {"origin": ""}, {"modality": "behavior"},
    {"text": ""}, {"text": 5}, {"locator": "https://host/file?signature=secret"},
])
def test_invalid_record_is_rejected(model_path, updates):
    with pytest.raises(ValueError):
        encoder(model_path).encode(record(**updates))


@pytest.mark.parametrize("field", [
    "evidence_id", "locator", "available_time", "source_version", "record_version",
    "record_status", "origin", "text",
])
def test_required_fields_have_no_fabricated_defaults(model_path, field):
    row = record()
    del row[field]
    with pytest.raises(ValueError):
        encoder(model_path).encode(row)


@pytest.mark.parametrize("path", [
    "https://host/image.png?token=secret", "s3://bucket/image", "file:///tmp/image",
    "missing.png",
])
def test_image_must_be_an_existing_plain_local_path(model_path, path):
    row = record(modality="content_image", image_path=path)
    row.pop("text")
    with pytest.raises((ValueError, FileNotFoundError)):
        encoder(model_path).encode(row)


@pytest.mark.parametrize("vector", [
    [], [1, 2], [[1, 2, 3]], [1, float("nan"), 3], [1, float("inf"), 3],
    [True, 2, 3], [0, 0, 0],
])
def test_invalid_vectors_fail_without_fallback(model_path, vector):
    class BadBackend(FakeBackend):
        def encode_text(self, text):
            return vector

    with pytest.raises(ValueError):
        encoder(model_path, BadBackend()).encode(record())


@pytest.mark.parametrize("version,device", [("", "cpu"), ("latest", "cpu"), ("v1", "auto")])
def test_explicit_pinned_version_and_device_required(model_path, version, device):
    with pytest.raises(ValueError):
        module().MediaEncoder(
            model_path=model_path, encoder_version=version, device=device,
            backend_factory=lambda path, device: FakeBackend(),
        )


def test_model_preflight_before_backend_load(model_path):
    (model_path / "config.json").write_text('{"model_type": "qwen"}')
    with pytest.raises(ValueError):
        encoder(model_path)
    (model_path / "config.json").write_text('{"model_type": "clip"}')
    (model_path / "model.safetensors").unlink()
    with pytest.raises(ValueError):
        encoder(model_path)


def test_jsonl_default_bound_and_explicit_expansion(model_path, tmp_path):
    path = write_input(tmp_path, [record(), record(evidence_id="second")])
    output = tmp_path / "output.jsonl"
    count = module().encode_jsonl(
        input_path=path, output_path=output, model_path=model_path,
        encoder_version="v1", device="cpu",
        backend_factory=lambda path, device: FakeBackend(),
    )
    assert count == 1
    assert len(output.read_text().splitlines()) == 1
    second_output = tmp_path / "expanded.jsonl"
    assert module().encode_jsonl(
        input_path=path, output_path=second_output, model_path=model_path,
        encoder_version="v1", device="cpu", max_records=2,
        backend_factory=lambda path, device: FakeBackend(),
    ) == 2
    assert [json.loads(line)["evidence_id"] for line in second_output.read_text().splitlines()] == (
        ["text-1", "second"]
    )


@pytest.mark.parametrize("case", ["existing", "invalid", "backend_failure", "empty", "limit"])
def test_atomic_failures_leave_no_partial_output(model_path, tmp_path, case):
    rows = [] if case == "empty" else [record(), record(text="" if case == "invalid" else "ok")]
    path = write_input(tmp_path, rows)
    output = tmp_path / "output.jsonl"
    if case == "existing":
        output.write_text("keep this")

    class FailingBackend(FakeBackend):
        def encode_text(self, text):
            raise RuntimeError("backend failed")

    with pytest.raises((ValueError, FileExistsError, RuntimeError)):
        module().encode_jsonl(
            input_path=path, output_path=output, model_path=model_path,
            encoder_version="v1", device="cpu", max_records=0 if case == "limit" else 2,
            backend_factory=lambda path, device: (
                FailingBackend() if case == "backend_failure" else FakeBackend()
            ),
        )
    assert output.read_text() == "keep this" if case == "existing" else not output.exists()
    assert sorted(p.name for p in tmp_path.iterdir()) == (
        ["clip", "input.jsonl", "output.jsonl"] if case == "existing" else ["clip", "input.jsonl"]
    )


def test_cli_routes_explicit_arguments_and_default_bound(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(module(), "encode_jsonl", lambda **kwargs: calls.append(kwargs) or 1)
    assert module().main([
        "--input", str(tmp_path / "raw"), "--output", str(tmp_path / "features"),
        "--model-path", str(tmp_path / "clip"), "--encoder-version", "v1", "--device", "cpu",
    ]) == 0
    assert calls[0]["max_records"] == 1
    assert calls[0]["device"] == "cpu"
    assert Path(calls[0]["model_path"]) == tmp_path / "clip"


def test_dangling_output_symlink_is_not_followed_or_overwritten(model_path, tmp_path):
    source = write_input(tmp_path, [record()])
    output = tmp_path / "output.jsonl"
    target = tmp_path / "absent.jsonl"
    output.symlink_to(target)
    with pytest.raises(FileExistsError):
        module().encode_jsonl(
            input_path=source, output_path=output, model_path=model_path,
            encoder_version="v1", device="cpu",
            backend_factory=lambda path, device: FakeBackend(),
        )
    assert output.is_symlink() and not target.exists()


@pytest.mark.parametrize("text", ["not JSON\n", "[]\n", "\n"])
def test_invalid_jsonl_does_not_load_backend(model_path, tmp_path, text):
    source = tmp_path / "input.jsonl"
    source.write_text(text)
    output = tmp_path / "output.jsonl"

    def forbidden_factory(path, device):
        pytest.fail("invalid input must fail before loading backend")

    with pytest.raises(ValueError):
        module().encode_jsonl(
            input_path=source, output_path=output, model_path=model_path,
            encoder_version="v1", device="cpu", backend_factory=forbidden_factory,
        )
    assert not output.exists()


def test_racing_writer_is_preserved(model_path, tmp_path):
    source = write_input(tmp_path, [record()])
    output = tmp_path / "output.jsonl"

    class RacingBackend(FakeBackend):
        def encode_text(self, text):
            output.write_text("other writer")
            return super().encode_text(text)

    with pytest.raises(FileExistsError):
        module().encode_jsonl(
            input_path=source, output_path=output, model_path=model_path,
            encoder_version="v1", device="cpu",
            backend_factory=lambda path, device: RacingBackend(),
        )
    assert output.read_text() == "other writer"
    assert not list(tmp_path.glob(".media-*"))


def test_clip_adapter_local_frozen_eval_and_projected_vectors(monkeypatch, model_path):
    """Stub HF/Pillow; CPU tensors only, no real model, image decode, or downloads."""
    import sys

    import torch

    loads = []
    preprocess = []

    class StubModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.ones(3))
            self.config = SimpleNamespace(
                projection_dim=3, text_config=SimpleNamespace(max_position_embeddings=77),
            )

        @classmethod
        def from_pretrained(cls, path, **kwargs):
            loads.append(("model", path, kwargs))
            return cls()

        def text_model(self, **inputs):
            assert not self.training and not self.weight.requires_grad
            assert torch.is_inference_mode_enabled()
            return SimpleNamespace(pooler_output=torch.tensor([[3.0, 4.0, 0.0]]))

        def vision_model(self, **inputs):
            return SimpleNamespace(pooler_output=torch.tensor([[0.0, 0.0, 2.0]]))

        def text_projection(self, tensor):
            return tensor * self.weight

        def visual_projection(self, tensor):
            return tensor * self.weight

    class StubProcessor:
        @classmethod
        def from_pretrained(cls, path, **kwargs):
            loads.append(("processor", path, kwargs))
            return cls()

        def __call__(self, **kwargs):
            preprocess.append(kwargs)
            return {"pixel_values" if "images" in kwargs else "input_ids": torch.ones(1, 1)}

    class StubImage:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def convert(self, mode):
            assert mode == "RGB"
            return "rgb image"

    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(
        CLIPModel=StubModel, CLIPProcessor=StubProcessor,
    ))
    monkeypatch.setitem(sys.modules, "PIL", SimpleNamespace(
        Image=SimpleNamespace(open=lambda stream: StubImage()),
    ))
    backend = module().LocalCLIPBackend(model_path, "cpu")
    assert backend.encode_text("hello") == pytest.approx([0.6, 0.8, 0])
    assert backend.encode_image(b"stub image") == [0, 0, 1]
    assert backend.dimension == 3
    assert all(kwargs == {"local_files_only": True} for _, _, kwargs in loads)
    assert all(path == str(model_path) for _, path, _ in loads)
    assert preprocess[0]["max_length"] == 77 and preprocess[0]["truncation"] is True
    assert preprocess[1]["images"] == "rgb image"


def test_missing_optional_dependency_fails_explicitly(monkeypatch, model_path):
    import sys

    monkeypatch.setitem(sys.modules, "transformers", None)
    with pytest.raises(RuntimeError, match="optional transformers and Pillow"):
        module().LocalCLIPBackend(model_path, "cpu")
