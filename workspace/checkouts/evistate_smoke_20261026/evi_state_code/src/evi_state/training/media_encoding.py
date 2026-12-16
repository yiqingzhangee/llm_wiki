"""Frozen local CLIP features, not Qwen pooling or end-to-end encoder training."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import os
import re
import tempfile
from collections.abc import Callable, Mapping, Sequence
from datetime import date
from numbers import Real
from pathlib import Path
from typing import Protocol

from .contracts import EvidenceRecord

_METADATA = (
    "user_id", "business_type", "date", "modality", "evidence_id", "locator",
    "available_time", "source_version", "record_version", "record_status", "origin",
)


class MediaBackend(Protocol):
    """Return one projected feature vector with the declared shared dimension."""

    dimension: int

    def encode_text(self, text: str) -> Sequence[float]: ...

    def encode_image(self, image_bytes: bytes) -> Sequence[float]: ...


BackendFactory = Callable[[Path, str], MediaBackend]


def _local_path(value: str | Path) -> Path:
    raw = str(value)
    if not raw.strip() or "://" in raw or "?" in raw or "#" in raw:
        raise ValueError("paths must be plain local filesystem paths, not URLs")
    return Path(os.path.abspath(Path(raw).expanduser()))


def _digest(value: object) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode()
    ).hexdigest()


def _model_digest(path: Path) -> str:
    """Bind the caller's version to all local weights and preprocessing assets."""
    files = sorted(file for file in path.rglob("*") if file.is_file())
    manifest = []
    for file in files:
        digest = hashlib.sha256()
        with file.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        manifest.append((file.relative_to(path).as_posix(), digest.hexdigest()))
    return _digest(manifest)


def _validate_record(record: Mapping[str, object]) -> dict[str, object]:
    missing = set(_METADATA) - record.keys()
    if missing:
        raise ValueError(f"missing required metadata: {sorted(missing)}")
    metadata = {key: record[key] for key in _METADATA}
    for key in set(_METADATA) - {"available_time", "record_version"}:
        if not isinstance(metadata[key], str) or not metadata[key].strip():
            raise ValueError(f"{key} must be a nonempty string")
    for key in ("available_time", "record_version"):
        if type(metadata[key]) is not int:
            raise ValueError(f"{key} must be an integer")
    if metadata["business_type"] not in {"COMMENT", "FEED"}:
        raise ValueError("business_type must be COMMENT or FEED")
    day = metadata["date"]
    if not re.fullmatch(r"[0-9]{8}", day):
        raise ValueError("date must use YYYYMMDD")
    date(int(day[:4]), int(day[4:6]), int(day[6:]))
    if metadata["modality"] not in {"content_text", "content_image"}:
        raise ValueError("only content_text and content_image are supported")
    locator = metadata["locator"]
    if locator.lower().startswith(("http:", "https:")) or "?" in locator or "#" in locator:
        raise ValueError("locator must not contain remote or signed URLs")
    EvidenceRecord(**{key: metadata[key] for key in (
        "evidence_id", "locator", "available_time", "source_version", "record_version",
        "record_status", "origin",
    )}, values=(1.0,))
    return metadata


def _payload(record: Mapping[str, object], modality: str) -> str | bytes:
    if modality == "content_text":
        text = record.get("text")
        if not isinstance(text, str) or not text.strip():
            raise ValueError("content_text requires nonempty text")
        if "image_path" in record:
            raise ValueError("text records cannot also contain image_path")
        return text
    if "text" in record:
        raise ValueError("image records cannot also contain text")
    image_path = record.get("image_path")
    if not isinstance(image_path, str) or not image_path.strip():
        raise ValueError("content_image requires a local image_path string")
    image = _local_path(image_path)
    if not image.is_file():
        raise FileNotFoundError(f"local image file not found: {image}")
    return image.read_bytes()


class LocalCLIPBackend:
    """Hugging Face CLIP projection heads with frozen local weights and RGB images."""

    def __init__(self, model_path: Path, device: str) -> None:
        try:
            import torch
            from PIL import Image
            from transformers import CLIPModel, CLIPProcessor
        except ImportError as exc:
            raise RuntimeError(
                "local CLIP requires optional transformers and Pillow plus torch; "
                "no dependency installation or download is performed"
            ) from exc
        self._torch = torch
        self._image = Image
        target = torch.device(device)
        if target.type == "cuda" and (
            not torch.cuda.is_available()
            or (target.index or 0) >= torch.cuda.device_count()
        ):
            raise ValueError(f"requested device is unavailable: {device}")
        if target.type == "mps" and not torch.backends.mps.is_available():
            raise ValueError(f"requested device is unavailable: {device}")
        self._device = target
        self._processor = CLIPProcessor.from_pretrained(
            str(model_path), local_files_only=True,
        )
        self._model = CLIPModel.from_pretrained(
            str(model_path), local_files_only=True,
        ).to(target)
        self._model.requires_grad_(False)
        self._model.eval()
        self.dimension = int(self._model.config.projection_dim)

    def _features(self, inputs: Mapping[str, object], *, image: bool) -> list[float]:
        inputs = {key: tensor.to(self._device) for key, tensor in inputs.items()}
        with self._torch.inference_mode():
            if image:
                pooled = self._model.vision_model(**inputs).pooler_output
                vector = self._model.visual_projection(pooled)
            else:
                pooled = self._model.text_model(**inputs).pooler_output
                vector = self._model.text_projection(pooled)
            # Explicit projection avoids version-dependent get_*_features return types.
            vector = self._torch.nn.functional.normalize(vector.float(), dim=-1)
        return vector[0].cpu().tolist()

    def encode_text(self, text: str) -> list[float]:
        inputs = self._processor(
            text=[text], return_tensors="pt", padding=True, truncation=True,
            max_length=self._model.config.text_config.max_position_embeddings,
        )
        return self._features(inputs, image=False)

    def encode_image(self, image_bytes: bytes) -> list[float]:
        with self._image.open(io.BytesIO(image_bytes)) as image:
            inputs = self._processor(images=image.convert("RGB"), return_tensors="pt")
        return self._features(inputs, image=True)


class MediaEncoder:
    """Extract immutable features; cache media content, never evidence metadata."""

    def __init__(
        self,
        *,
        model_path: str | Path,
        encoder_version: str,
        device: str,
        backend_factory: BackendFactory | None = None,
    ) -> None:
        if (
            not isinstance(encoder_version, str) or not encoder_version.strip()
            or encoder_version.lower() in {"main", "latest", "master"}
        ):
            raise ValueError("encoder_version must identify an explicit pinned version")
        if not re.fullmatch(r"cpu|mps|cuda(?::[0-9]+)?", device):
            raise ValueError("device must be explicit: cpu, mps, cuda, or cuda:N")
        self.model_path = _local_path(model_path)
        if not self.model_path.is_dir():
            raise FileNotFoundError(f"local model directory not found: {self.model_path}")
        config_path = self.model_path / "config.json"
        config = json.loads(config_path.read_text(encoding="utf-8"))
        if not isinstance(config, dict) or config.get("model_type") != "clip":
            raise ValueError("model directory must contain a CLIP config.json")
        if not (
            list(self.model_path.glob("*.safetensors"))
            or list(self.model_path.glob("pytorch_model*.bin"))
        ):
            raise ValueError("local model weights are required")
        self.encoder_version = encoder_version
        self.device = device
        self.model_digest = _model_digest(self.model_path)
        self._factory = backend_factory or LocalCLIPBackend
        self._backend: MediaBackend | None = None
        self._cache: dict[str, tuple[float, ...]] = {}

    def encode(self, record: Mapping[str, object]) -> dict[str, object]:
        """Preserve evidence provenance and attach values plus cache identity."""
        metadata = _validate_record(record)
        modality = metadata["modality"]
        payload = _payload(record, modality)
        raw = payload.encode("utf-8") if isinstance(payload, str) else payload
        input_digest = hashlib.sha256(raw).hexdigest()
        cache_key = _digest({
            "format": "clip-projected-l2-v1",
            "modality": modality,
            "input_digest": input_digest,
            "encoder_version": self.encoder_version,
            "model_digest": self.model_digest,
            "device": self.device,
        })
        if cache_key not in self._cache:
            if self._backend is None:
                self._backend = self._factory(self.model_path, self.device)
            backend = self._backend
            vector = (
                backend.encode_text(payload) if modality == "content_text"
                else backend.encode_image(payload)
            )
            if (
                type(backend.dimension) is not int or backend.dimension <= 0
                or len(vector) != backend.dimension
                or any(
                    isinstance(value, bool) or not isinstance(value, Real)
                    or not math.isfinite(float(value))
                    for value in vector
                )
                or not any(value != 0 for value in vector)
            ):
                raise ValueError("backend must return a finite nonzero vector of declared dimension")
            self._cache[cache_key] = tuple(float(value) for value in vector)
        return {
            **metadata,
            "values": list(self._cache[cache_key]),
            "encoder_version": self.encoder_version,
            "input_digest": input_digest,
            "model_digest": self.model_digest,
            "cache_key": cache_key,
        }


def encode_jsonl(
    *,
    input_path: str | Path,
    output_path: str | Path,
    model_path: str | Path,
    encoder_version: str,
    device: str,
    max_records: int = 1,
    backend_factory: BackendFactory | None = None,
) -> int:
    """Encode the first bounded records and atomically publish a new JSONL cache."""
    if type(max_records) is not int or max_records < 1:
        raise ValueError("max_records must be a positive integer")
    source = _local_path(input_path)
    destination = _local_path(output_path)
    output = destination.parent.resolve() / destination.name
    if not source.is_file():
        raise FileNotFoundError(f"input JSONL not found: {source}")
    if os.path.lexists(output):
        raise FileExistsError(f"refusing to overwrite: {output}")
    if not output.parent.is_dir():
        raise FileNotFoundError(f"output parent directory not found: {output.parent}")
    records = []
    with source.open(encoding="utf-8") as stream:
        for index in range(max_records):
            line = stream.readline()
            if not line:
                break
            row = json.loads(line)
            if not isinstance(row, dict) or not row:
                raise ValueError(f"JSONL record {index + 1} must be an object")
            metadata = _validate_record(row)
            _payload(row, metadata["modality"])
            records.append(row)
    if not records:
        raise ValueError("input JSONL contains no records")
    encoder = MediaEncoder(
        model_path=model_path, encoder_version=encoder_version, device=device,
        backend_factory=backend_factory,
    )
    if output.is_relative_to(encoder.model_path.resolve()):
        raise ValueError("output must be outside the pinned model directory")
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=output.parent, prefix=".media-", delete=False,
        ) as stream:
            temporary = Path(stream.name)
            for row in records:
                stream.write(json.dumps(encoder.encode(row), allow_nan=False) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        # Same-filesystem link publishes a complete file and fails even on a racing writer.
        os.link(temporary, output)
    finally:
        if temporary is not None:
            temporary.unlink()
    return len(records)


def main(argv: Sequence[str] | None = None) -> int:
    """Run explicitly bounded local feature extraction."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", dest="input_path", required=True)
    parser.add_argument("--output", dest="output_path", required=True)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--encoder-version", required=True)
    parser.add_argument("--device", required=True)
    parser.add_argument("--max-records", type=int, default=1)
    args = parser.parse_args(argv)
    try:
        count = encode_jsonl(**vars(args))
    except (ValueError, OSError, RuntimeError) as exc:
        parser.exit(1, f"media encoding failed: {exc}\n")
    print(json.dumps({"output": args.output_path, "encoded_records": count}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
