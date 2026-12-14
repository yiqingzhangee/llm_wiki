"""Bounded local Qwen3-VL-4B hidden features, never generation or LM logits."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import os
import tempfile
from collections.abc import Callable, Mapping, Sequence
from datetime import date
from pathlib import Path
from typing import Protocol

MAX_TEXT_TOKENS = 512
MAX_IMAGE_PIXELS = 1024 * 1024
MAX_PAYLOAD_BYTES = 16 * 1024 * 1024
MAX_IMAGES_PER_CONTENT = 64
DIMENSION = 2560
FORMAT = "qwen3-vl-4b-postmerger-language-mean-v1"

# Structural values from Qwen/Qwen3-VL-4B-Instruct's official config.json.
_TEXT_CONFIG = {
    "model_type": "qwen3_vl_text", "hidden_size": 2560, "intermediate_size": 9728,
    "num_hidden_layers": 36, "num_attention_heads": 32, "num_key_value_heads": 8,
    "head_dim": 128, "vocab_size": 151936,
}
_VISION_CONFIG = {
    "model_type": "qwen3_vl", "depth": 24, "hidden_size": 1024,
    "out_hidden_size": 2560, "intermediate_size": 4096, "num_heads": 16,
    "patch_size": 16, "spatial_merge_size": 2, "temporal_patch_size": 2,
    "in_channels": 3, "deepstack_visual_indexes": [5, 11, 17],
}
_STRINGS = (
    "kind", "user_id", "business_type", "date", "modality", "evidence_id",
    "locator", "origin", "source_version", "record_status",
)
_GENERATED = {"values", "encoder_version", "model_digest", "input_digest", "feature_format"}


class QwenBackend(Protocol):
    dimension: int

    def prepare(self, payload: str | bytes, modality: str) -> object: ...

    def encode(self, prepared: object, modality: str) -> Sequence[float]: ...


BackendFactory = Callable[[Path, str], QwenBackend]


def _local_path(value: str | Path) -> Path:
    raw = str(value)
    if not raw.strip() or "://" in raw or "?" in raw or "#" in raw:
        raise ValueError("only plain local filesystem paths are accepted")
    return Path(os.path.abspath(Path(raw).expanduser()))


def _json_object(text: str) -> dict:
    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"duplicate JSON key: {key}")
            result[key] = value
        return result

    result = json.loads(text, object_pairs_hook=unique)
    if not isinstance(result, dict) or not result:
        raise ValueError("JSON must be a nonempty object")
    return result


def _read_json(path: Path) -> dict:
    if path.stat().st_size > MAX_PAYLOAD_BYTES:
        raise ValueError("checkpoint metadata file exceeds byte bound")
    return _json_object(path.read_text(encoding="utf-8"))


def _checkpoint_files(path: Path) -> list[Path]:
    if not path.is_dir():
        raise FileNotFoundError(f"local checkpoint directory not found: {path}")
    config = _read_json(path / "config.json")
    if (
        config.get("model_type") != "qwen3_vl"
        or config.get("architectures") != ["Qwen3VLForConditionalGeneration"]
        or "auto_map" in config or "quantization_config" in config
    ):
        raise ValueError("requires an unquantized official Qwen3-VL-4B checkpoint")
    for name, expected in (("text_config", _TEXT_CONFIG), ("vision_config", _VISION_CONFIG)):
        actual = config.get(name)
        if not isinstance(actual, dict) or any(
            type(actual.get(key)) is not type(value) or actual[key] != value
            for key, value in expected.items()
        ):
            raise ValueError(f"{name} does not match official Qwen3-VL-4B dimensions")
        if "auto_map" in actual:
            raise ValueError("custom checkpoint code is not accepted")
    required = ["config.json", "preprocessor_config.json", "tokenizer_config.json"]
    if (path / "tokenizer.json").is_file():
        required.append("tokenizer.json")
    else:
        required.extend(["vocab.json", "merges.txt"])
    for name in required:
        if not (path / name).is_file():
            raise FileNotFoundError(f"required local checkpoint asset missing: {name}")
    index = path / "model.safetensors.index.json"
    if index.is_file():
        mapping = _read_json(index).get("weight_map")
        if not isinstance(mapping, dict) or not mapping:
            raise ValueError("safetensors index requires a nonempty weight_map")
        names = set(mapping.values())
        if any(
            not isinstance(name, str) or Path(name).name != name
            or not name.endswith(".safetensors")
            for name in names
        ):
            raise ValueError("weight shards must be plain local safetensors filenames")
        required.extend(["model.safetensors.index.json", *sorted(names)])
    else:
        required.append("model.safetensors")
    for name in required:
        file = path / name
        if not file.is_file() or file.stat().st_size == 0:
            raise FileNotFoundError(f"missing or empty checkpoint asset: {name}")
    # Include local tokenizer/preprocessor auxiliaries, not just config and weights.
    extras = [
        "added_tokens.json", "special_tokens_map.json", "chat_template.json",
        "chat_template.jinja", "processor_config.json", "video_preprocessor_config.json",
        "vocab.json", "merges.txt",
    ]
    files = [path / name for name in sorted(set(required + [
        name for name in extras if (path / name).is_file()
    ]))]
    if sum(file.stat().st_size for file in files) > 32 * 1024**3:
        raise ValueError("checkpoint exceeds the 32 GiB local read bound")
    return files


def checkpoint_digest(model_path: str | Path) -> str:
    """SHA256 over named local weight, tokenizer, and preprocessing file digests."""
    path = _local_path(model_path)
    manifest = []
    for file in _checkpoint_files(path):
        digest = hashlib.sha256()
        with file.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        manifest.append([file.name, digest.hexdigest()])
    return hashlib.sha256(
        json.dumps(manifest, separators=(",", ":")).encode("utf-8"),
    ).hexdigest()


def _validate_row(row: Mapping[str, object]) -> None:
    if _GENERATED & row.keys():
        raise ValueError("raw rows must not contain precomputed features or encoder provenance")
    for key in _STRINGS:
        if not isinstance(row.get(key), str) or not row[key].strip():
            raise ValueError(f"{key} must be an explicit nonempty string")
    if (
        row["kind"] != "evidence" or row["record_status"] != "active"
        or row["source_version"] != "evistate_timefix_v1"
        or row["business_type"] not in {"COMMENT", "FEED"}
        or row["modality"] not in {"content_text", "content_image"}
    ):
        raise ValueError("unsupported kind, status, source version, business, or modality")
    day = row["date"]
    compact = day.replace("-", "")
    if (
        len(compact) != 8 or not compact.isascii() or not compact.isdigit()
        or day not in {compact, f"{compact[:4]}-{compact[4:6]}-{compact[6:]}"}
    ):
        raise ValueError("date must be YYYYMMDD or YYYY-MM-DD")
    date(int(compact[:4]), int(compact[4:6]), int(compact[6:]))
    for key in ("available_time", "content_time"):
        if type(row.get(key)) is not int or not 0 <= row[key] < 4102444800:
            raise ValueError(f"{key} must be explicit Unix seconds, before year 2100")
    if row["available_time"] < row["content_time"]:
        raise ValueError("available_time precedes content_time")
    if type(row.get("record_version")) is not int or row["record_version"] < 1:
        raise ValueError("record_version must be an explicit positive integer")
    if "data_version" in row and row["data_version"] != "evistate_timefix_v1":
        raise ValueError("unsupported data_version")
    if "as_of_time" in row:
        if type(row["as_of_time"]) is not int or not 0 <= row["as_of_time"] < 4102444800:
            raise ValueError("as_of_time must be explicit Unix seconds")
        if row["available_time"] > row["as_of_time"]:
            raise ValueError("evidence is unavailable at the supplied cutoff")
    locator = row["locator"]
    if locator.lower().startswith(("http:", "https:")) or "?" in locator or "#" in locator:
        raise ValueError("remote or signed locators are not accepted")
    # Reject non-JSON and nonfinite metadata instead of dropping unknown fields.
    json.dumps(dict(row), allow_nan=False)


def _image_bytes(path: str, expected_digest: str | None = None) -> bytes:
    image = _local_path(path)
    with image.open("rb") as stream:
        data = stream.read(MAX_PAYLOAD_BYTES + 1)
    if not data or len(data) > MAX_PAYLOAD_BYTES:
        raise ValueError("image is empty or exceeds byte bound")
    if expected_digest is not None and hashlib.sha256(data).hexdigest() != expected_digest:
        raise ValueError("image bytes changed after export")
    return data


def _payload(row: Mapping[str, object]) -> list[str | bytes]:
    if row["modality"] == "content_text":
        text = row.get("text")
        if not isinstance(text, str) or not text.strip() or "image_path" in row:
            raise ValueError("content_text requires text only")
        if len(text.encode("utf-8")) > MAX_PAYLOAD_BYTES:
            raise ValueError("text exceeds byte bound")
        return [text]
    if "text" in row:
        raise ValueError("content_image requires local images only")
    if "images" in row:
        images = row["images"]
        if (
            "image_path" in row or not isinstance(images, list)
            or not 1 <= len(images) <= MAX_IMAGES_PER_CONTENT
        ):
            raise ValueError("local encoding supports 1..64 images per content; no truncation")
        if any(not isinstance(image, dict) or not isinstance(image.get("image_path"), str)
               for image in images):
            raise ValueError("every selected image requires a local image_path")
        return [_image_bytes(image["image_path"], image.get("image_bytes_sha256"))
                for image in images]
    if not isinstance(row.get("image_path"), str):
        raise ValueError("content_image requires image_path or images")  # noqa: TRY004
    return [_image_bytes(row["image_path"])]


class LocalQwenBackend:
    """Official 4.57.6 base model and local tokenizer/image-processor components."""

    def __init__(self, model_path: Path, device: str) -> None:
        try:
            import torch
            import transformers
            from PIL import Image
            from transformers import Qwen2TokenizerFast, Qwen2VLImageProcessor, Qwen3VLModel
        except ImportError as exc:
            raise RuntimeError(
                "Qwen media requires torch, transformers==4.57.6 and Pillow; "
                "no installation or download is performed"
            ) from exc
        if transformers.__version__ != "4.57.6":
            raise RuntimeError("Qwen media requires transformers==4.57.6 exactly")
        if device not in {"cpu", "cuda", "mps"}:
            raise ValueError("device must be cpu, cuda, or mps")
        if device == "cuda" and not torch.cuda.is_available():
            raise ValueError("cuda is unavailable")
        if device == "mps" and not torch.backends.mps.is_available():
            raise ValueError("mps is unavailable")
        self._torch, self._image = torch, Image
        self._device = torch.device(device)
        self._model_path, self._model_class = model_path, Qwen3VLModel
        self._model = None
        self.dimension = DIMENSION
        self._tokenizer = Qwen2TokenizerFast.from_pretrained(
            str(model_path), local_files_only=True, trust_remote_code=False,
        )
        # Load the slow official component to avoid an optional torchvision/video dependency.
        self._image_processor = Qwen2VLImageProcessor.from_pretrained(
            str(model_path), local_files_only=True,
        )
        processor = self._image_processor
        if (processor.patch_size, processor.merge_size, processor.temporal_patch_size) != (16, 2, 2):
            raise ValueError("image preprocessor patch geometry must match Qwen3-VL-4B")

    def prepare(self, payload: str | bytes, modality: str) -> dict:
        if modality == "content_text":
            inputs = self._tokenizer(
                payload, return_tensors="pt", padding=False, truncation=False,
                return_attention_mask=True, return_token_type_ids=False,
            )
            if not 1 <= inputs["input_ids"].shape[1] <= MAX_TEXT_TOKENS:
                raise ValueError("text token overflow: must contain 1..512 tokens")
            return dict(inputs)
        with self._image.open(io.BytesIO(payload)) as image:
            width, height = image.size
            if width * height > MAX_IMAGE_PIXELS or getattr(image, "n_frames", 1) != 1:
                raise ValueError("image pixel overflow or multi-frame input")
            inputs = self._image_processor(
                images=image.convert("RGB"), return_tensors="pt",
                min_pixels=65536, max_pixels=MAX_IMAGE_PIXELS,
            )
        grid = inputs["image_grid_thw"]
        if (
            tuple(grid.shape) != (1, 3) or int(grid[0, 0]) != 1
            or int(grid.prod()) * 16**2 > MAX_IMAGE_PIXELS
        ):
            raise ValueError("processed image exceeds single-image pixel bound")
        return dict(inputs)

    def _load_model(self) -> None:
        if self._model is not None:
            return
        model, info = self._model_class.from_pretrained(
            str(self._model_path), local_files_only=True, trust_remote_code=False,
            use_safetensors=True, output_loading_info=True, attn_implementation="eager",
            dtype=self._torch.float32 if self._device.type == "cpu" else self._torch.float16,
        )
        # The conditional checkpoint's unused LM head is the only permitted extra.
        if (
            info.get("missing_keys") or info.get("mismatched_keys") or info.get("error_msgs")
            or set(info.get("unexpected_keys", [])) - {"lm_head.weight"}
        ):
            raise ValueError(f"checkpoint did not fully load the base model: {info}")
        self._model = model.to(self._device).eval().requires_grad_(False)

    def encode(self, prepared: Mapping[str, object], modality: str) -> list[float]:
        self._load_model()
        inputs = {key: tensor.to(self._device) for key, tensor in prepared.items()}
        with self._torch.inference_mode():
            if modality == "content_image":
                # 4.57.6 returns (per-image post-merger tuple, DeepStack list).
                merged, _deepstack = self._model.get_image_features(
                    pixel_values=inputs["pixel_values"], image_grid_thw=inputs["image_grid_thw"],
                )
                if len(merged) != 1 or merged[0].ndim != 2 or merged[0].shape[0] == 0:
                    raise ValueError("expected one nonempty post-merger image token tensor")
                vector = merged[0].float().mean(dim=0)
            else:
                output = self._model(**inputs, use_cache=False, return_dict=True)
                hidden = output.last_hidden_state.float()
                mask = inputs["attention_mask"].unsqueeze(-1).float()
                if hidden.shape[:2] != mask.shape[:2] or not bool(mask.sum() > 0):
                    raise ValueError("invalid language hidden states or attention mask")
                vector = ((hidden * mask).sum(dim=1) / mask.sum(dim=1))[0]
        return vector.cpu().tolist()


def encode_jsonl(
    *, input_path: str | Path, output_path: str | Path, model_path: str | Path,
    encoder_version: str, device: str, max_records: int = 1, preflight: bool = False,
    backend_factory: BackendFactory | None = None,
) -> int:
    """Validate the entire bounded input, then atomically publish a new feature file."""
    if type(max_records) is not int or not 1 <= max_records <= 64:
        raise ValueError("max_records must be 1..64")
    if (
        not isinstance(encoder_version, str) or not encoder_version.strip()
        or encoder_version.lower() in {"main", "master", "latest"}
    ):
        raise ValueError("encoder_version must be an explicit pinned version")
    if device not in {"cpu", "cuda", "mps"}:
        raise ValueError("device must be cpu, cuda, or mps")
    source, model = _local_path(input_path), _local_path(model_path).resolve()
    destination = _local_path(output_path)
    output = destination.parent.resolve() / destination.name
    if output.is_relative_to(model):
        raise ValueError("output must be outside the pinned checkpoint directory")
    if os.path.lexists(output):
        raise FileExistsError(f"refusing to overwrite output: {output}")
    if not output.parent.is_dir():
        raise FileNotFoundError("output parent directory does not exist")
    rows = []
    identities = set()
    with source.open(encoding="utf-8") as stream:
        for _ in range(max_records + 1):
            line = stream.readline(MAX_PAYLOAD_BYTES + 1)
            if not line:
                break
            if len(line.encode("utf-8")) > MAX_PAYLOAD_BYTES:
                raise ValueError("JSONL row exceeds byte bound")
            if len(rows) == max_records:
                raise ValueError("row overflow: input exceeds max_records; no truncation")
            row = _json_object(line)
            _validate_row(row)
            identity = tuple(row[key] for key in (
                "user_id", "business_type", "date", "evidence_id", "record_version",
            ))
            if identity in identities:
                raise ValueError("duplicate evidence identity/version")
            identities.add(identity)
            rows.append((row, _payload(row)))
    if not rows:
        raise ValueError("input must contain 1..64 raw media rows")
    digest = checkpoint_digest(model)
    backend = (backend_factory or LocalQwenBackend)(model, device)
    prepared = [[backend.prepare(item, row["modality"]) for item in payload]
                for row, payload in rows]
    if preflight:
        return len(rows)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=output.parent, prefix=".qwen-media-", delete=False,
        ) as stream:
            temporary = Path(stream.name)
            for (row, payload), inputs in zip(rows, prepared, strict=True):
                vectors = [backend.encode(item, row["modality"]) for item in inputs]
                if backend.dimension != DIMENSION or any(
                    len(vector) != DIMENSION
                    or any(
                        type(value) not in (int, float) or not math.isfinite(value)
                        or abs(value) > 3.4028234663852886e38
                        for value in vector
                    ) or not any(vector)
                    for vector in vectors
                ):
                    raise ValueError("backend must return a finite nonzero float32 feature vector")
                vector = [sum(item[i] / len(vectors) for item in vectors)
                          for i in range(DIMENSION)]
                if not any(vector):
                    raise ValueError("pooled image features are zero")
                raw_parts = [item.encode("utf-8") if isinstance(item, str) else item
                             for item in payload]
                raw = raw_parts[0] if len(raw_parts) == 1 else json.dumps(
                    [hashlib.sha256(item).hexdigest() for item in raw_parts],
                    separators=(",", ":"),
                ).encode()
                result = dict(row)
                result.update(
                    values=[float(value) for value in vector], model_digest=digest,
                    input_digest=hashlib.sha256(raw).hexdigest(),
                    encoder_version=encoder_version, feature_format=FORMAT,
                )
                stream.write(json.dumps(result, allow_nan=False) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.link(temporary, output)
    finally:
        if temporary is not None:
            temporary.unlink()
    return len(rows)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", dest="input_path", required=True)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--encoder-version", required=True)
    parser.add_argument("--output", dest="output_path", required=True)
    parser.add_argument("--device", choices=["cpu", "cuda", "mps"], required=True)
    parser.add_argument("--max-records", type=int, default=1)
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args(argv)
    try:
        count = encode_jsonl(**vars(args))
    except (ValueError, OSError, RuntimeError, TypeError) as exc:
        parser.exit(1, f"Qwen media failed: {exc}\n")
    print(json.dumps({
        "status": "preflight_only" if args.preflight else "encoded",
        "records": count, "output": None if args.preflight else args.output_path,
        "weights_loaded": not args.preflight,
    }))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
