"""Build Qwen3-VL SFT samples in the official qwen-vl-finetune JSON format.

One sample = one user-day: the 30-day evidence window rendered as text with inline
`<image>` placeholders, answered by the strong (review) label and optional cited evidence_ids.
`include` restricts the rendered evidence to some modalities (per-modality SFT under training/).
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

from ..label_builder import ResolvedLabel
from ..schema import DayPacket, LabelStrength, SemanticType

ALL_MODALITIES = ("behavior", "content", "image", "statistics", "profile")

INSTRUCTION = (
    "You are a risk reviewer. Decide whether the user violates the policy below, using only the evidence listed. "
    'Answer in JSON: {"risk": 1 or 0, "evidence_ids": [ids of the evidence supporting the decision]}.'
)


def render_evidence(
    packets: Sequence[DayPacket], include: Sequence[str] = ALL_MODALITIES, max_text_chars: int = 512
) -> tuple[list[str], list[str]]:
    """Returns (evidence lines, image_paths); one `<image>` per image path, in order."""
    lines: list[str] = []
    images: list[str] = []
    for p in packets:
        if "behavior" in include:
            for env in p.events:
                ev = env.payload
                lines.append(
                    f"[{env.evidence_id}] {p.day} event {ev.event_name}: requests={int(ev.stats.get('request_count', 0))}, "
                    f"error_rate={ev.stats.get('error_rate', 0.0):.2f}, fail_to_success={int(ev.stats.get('fail_to_success', 0))}"
                )
        if "content" in include:
            for env in p.texts:
                lines.append(f"[{env.evidence_id}] {p.day} text: {env.payload.raw_text[:max_text_chars]}")
        if "image" in include:
            for env in p.images:
                lines.append(f"[{env.evidence_id}] {p.day} image: <image>")
                images.append(env.payload.asset_uri)
    last = packets[-1].observations
    if "statistics" in include and SemanticType.STATISTICS in last:
        env = last[SemanticType.STATISTICS]
        stats = ", ".join(f"{k}={v}" for k, v in env.payload.items() if v is not None)
        lines.append(f"[{env.evidence_id}] statistics: {stats}")
    if "profile" in include and SemanticType.PROFILE in last and last[SemanticType.PROFILE].payload.get("bio"):
        env = last[SemanticType.PROFILE]
        lines.append(f"[{env.evidence_id}] profile bio: {env.payload['bio'][:max_text_chars]}")
    return lines, images


@dataclass
class ReviewPrompt:
    prompt: str
    images: list[str]
    rendered_ids: set[str]


def build_review_prompt(
    packets: Sequence[DayPacket], label: ResolvedLabel, policy_text: str, include: Sequence[str] = ALL_MODALITIES
) -> ReviewPrompt | None:
    """Shared by SFT and DPO. Only strong, non-conflicting labels with at least one included evidence line qualify."""
    if label.strength is not LabelStrength.STRONG or label.conflict:
        return None
    evidence, images = render_evidence(packets, include)
    if not evidence:
        return None
    prompt = "\n".join(
        [
            INSTRUCTION,
            f"Policy {label.policy_version}:\n{policy_text}",
            f"Evidence up to {packets[-1].cutoff.isoformat()}:",
            *evidence,
        ]
    )
    return ReviewPrompt(prompt, images, {line.split("]", 1)[0][1:] for line in evidence})


def render_answer(risk: int, cited_evidence: Sequence[str] | None, rendered_ids: set[str]) -> str:
    answer = {"risk": risk, "evidence_ids": [e for e in cited_evidence or [] if e in rendered_ids]}
    return json.dumps(answer, ensure_ascii=False)


def build_sft_example(
    packets: Sequence[DayPacket],
    label: ResolvedLabel,
    policy_text: str,
    cited_evidence: Sequence[str] | None = None,
    include: Sequence[str] = ALL_MODALITIES,
) -> dict | None:
    rp = build_review_prompt(packets, label, policy_text, include)
    if rp is None:
        return None
    sample: dict = {
        "conversations": [
            {"from": "human", "value": rp.prompt},
            {"from": "gpt", "value": render_answer(int(label.target), cited_evidence, rp.rendered_ids)},
        ],
    }
    if rp.images:
        sample["image"] = rp.images
    return sample


def write_jsonl(samples: Iterable[dict], path: str | Path) -> int:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with path.open("w", encoding="utf-8") as f:
        for s in samples:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")
            n += 1
    return n
