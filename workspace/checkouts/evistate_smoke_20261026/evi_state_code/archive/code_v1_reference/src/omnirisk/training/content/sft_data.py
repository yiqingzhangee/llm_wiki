"""Text-only SFT samples for Qwen3-VL-4B LoRA (launch: scripts/training/content/sft_lora_qwen3vl_4b.sh)."""

from __future__ import annotations

from collections.abc import Sequence

from ...label_builder import ResolvedLabel
from ...posttrain.sft_data import build_sft_example
from ...schema import DayPacket

INCLUDE = ("content", "profile")


def build_content_sft_example(
    packets: Sequence[DayPacket], label: ResolvedLabel, policy_text: str, cited_evidence: Sequence[str] | None = None
) -> dict | None:
    return build_sft_example(packets, label, policy_text, cited_evidence, include=INCLUDE)
