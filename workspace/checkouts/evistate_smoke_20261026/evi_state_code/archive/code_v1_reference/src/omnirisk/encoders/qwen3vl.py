"""Frozen Qwen3-VL text and vision branches, one pooled token per text / image (report §4.4).

Requires the `vl` extra. The attribute paths below (`model.model.language_model`,
`model.model.get_image_features`) follow the transformers Qwen3-VL implementation and
must be re-checked when the pinned transformers version changes.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch

from .base import EncoderOutput


class Qwen3VLEncoder:
    def __init__(
        self,
        model_name: str = "Qwen/Qwen3-VL-4B-Instruct",
        device: str = "cuda",
        dtype: torch.dtype = torch.bfloat16,
        max_text_tokens: int = 256,
    ) -> None:
        from transformers import AutoModelForImageTextToText, AutoProcessor

        self.processor = AutoProcessor.from_pretrained(model_name)
        self.model = AutoModelForImageTextToText.from_pretrained(model_name, dtype=dtype).to(device).eval()
        self.model.requires_grad_(False)
        self.device = device
        self.dtype = dtype
        self.max_text_tokens = max_text_tokens
        self.version = model_name
        self.dim = self.model.config.text_config.hidden_size

    @torch.no_grad()
    def encode_texts(self, texts: Sequence[str], evidence_ids: Sequence[str]) -> EncoderOutput:
        if not texts:
            return EncoderOutput.empty(self.dim, self.version)
        enc = self.processor.tokenizer(
            list(texts), padding=True, truncation=True, max_length=self.max_text_tokens, return_tensors="pt"
        ).to(self.device)
        h = self.model.model.language_model(**enc).last_hidden_state.float()
        m = enc["attention_mask"][..., None].float()
        pooled = (h * m).sum(1) / m.sum(1).clamp_min(1.0)
        return EncoderOutput(pooled.cpu(), list(evidence_ids), self.version)

    @torch.no_grad()
    def encode_images(self, images: Sequence, evidence_ids: Sequence[str]) -> EncoderOutput:
        """`images` are PIL images already loaded from asset_uri."""
        if not images:
            return EncoderOutput.empty(self.dim, self.version)
        inputs = self.processor.image_processor(images=list(images), return_tensors="pt")
        out = self.model.model.get_image_features(
            inputs["pixel_values"].to(self.device, self.dtype), inputs["image_grid_thw"].to(self.device)
        )
        per_image = out[0] if isinstance(out, tuple) else out  # Qwen3-VL also returns deepstack features
        pooled = torch.stack([e.float().mean(0) for e in per_image])
        return EncoderOutput(pooled.cpu(), list(evidence_ids), self.version)
