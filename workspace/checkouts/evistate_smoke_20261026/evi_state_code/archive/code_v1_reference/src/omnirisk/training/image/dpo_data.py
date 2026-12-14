"""Image-only DPO pairs for Qwen3-VL-4B (launch: scripts/training/image/dpo_lora_qwen3vl_4b.sh)."""

from __future__ import annotations

from collections.abc import Sequence

from ...label_builder import ResolvedLabel
from ...posttrain.dpo_data import build_dpo_example
from ...schema import DayPacket
from .sft_data import INCLUDE


def build_image_dpo_example(
    packets: Sequence[DayPacket],
    label: ResolvedLabel,
    policy_text: str,
    cited_evidence: Sequence[str] | None = None,
    image_root: str = "",
) -> dict | None:
    return build_dpo_example(packets, label, policy_text, cited_evidence, include=INCLUDE, image_root=image_root)
