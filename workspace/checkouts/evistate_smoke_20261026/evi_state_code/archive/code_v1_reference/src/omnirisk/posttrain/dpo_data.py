"""Build ms-swift DPO preference samples from human-review labels.

chosen   = verdict matching the review label + cited evidence
rejected = flipped verdict with no evidence
Prompts are identical to SFT (build_review_prompt), so DPO starts from the SFT distribution.
"""

from __future__ import annotations

import os
from collections.abc import Sequence

from ..label_builder import ResolvedLabel
from ..schema import DayPacket
from .sft_data import ALL_MODALITIES, build_review_prompt, render_answer


def build_dpo_example(
    packets: Sequence[DayPacket],
    label: ResolvedLabel,
    policy_text: str,
    cited_evidence: Sequence[str] | None = None,
    include: Sequence[str] = ALL_MODALITIES,
    image_root: str = "",
) -> dict | None:
    """`image_root` is joined to relative asset paths: ms-swift resolves images from the launch directory."""
    rp = build_review_prompt(packets, label, policy_text, include)
    if rp is None:
        return None
    risk = int(label.target)
    sample: dict = {
        "messages": [
            {"role": "user", "content": rp.prompt},
            {"role": "assistant", "content": render_answer(risk, cited_evidence, rp.rendered_ids)},
        ],
        "rejected_response": render_answer(1 - risk, None, rp.rendered_ids),
    }
    if rp.images:
        sample["images"] = [os.path.join(image_root, p) for p in rp.images]
    return sample
