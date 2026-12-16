"""Text/image near-duplicate grouping with repeat features (report §4.3, §6.3).

Thresholds are startup values to be calibrated in E0. Items whose context, result,
OCR, QR or person flags differ are never merged.
"""

from __future__ import annotations

import hashlib
import math
import re
import unicodedata
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from typing import Generic, TypeVar

from .schema import ImageItem, TextItem

T = TypeVar("T", TextItem, ImageItem)


def normalize_text(s: str) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", s)).strip().lower()


def text_hash(s: str) -> str:
    return hashlib.sha1(normalize_text(s).encode()).hexdigest()


def hamming(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def cosine(a: Sequence[float], b: Sequence[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


@dataclass
class DedupGroup(Generic[T]):
    group_id: str
    members: list[T] = field(default_factory=list)

    @property
    def representative(self) -> T:
        return self.members[0]

    @property
    def latest(self) -> T:
        return self.members[-1]

    def kept(self) -> list[T]:
        return [self.representative] if len(self.members) == 1 else [self.representative, self.latest]

    def repeat_features(self) -> dict[str, object]:
        return {
            "repeat_count": len(self.members),
            "first_time": self.representative.available_time,
            "last_time": self.latest.available_time,
            "context_count": len({m.context for m in self.members}),
        }


def _group(items: Sequence[T], cutoff: datetime, mergeable: Callable[[T, T], bool], item_id) -> list[DedupGroup[T]]:
    visible = sorted((i for i in items if i.available_time <= cutoff), key=lambda i: (i.available_time, item_id(i)))
    groups: list[DedupGroup[T]] = []
    for it in visible:
        for g in groups:
            if mergeable(g.representative, it):
                g.members.append(it)
                break
        else:
            groups.append(DedupGroup(group_id=f"dup:{item_id(it)}", members=[it]))
    return groups


def dedup_texts(
    texts: Sequence[TextItem],
    cutoff: datetime,
    embeddings: Mapping[str, Sequence[float]] | None = None,
    cos_threshold: float = 0.95,
) -> list[DedupGroup[TextItem]]:
    def mergeable(a: TextItem, b: TextItem) -> bool:
        if (a.context, a.result) != (b.context, b.result):
            return False
        if text_hash(a.raw_text) == text_hash(b.raw_text):
            return True
        if embeddings and a.text_id in embeddings and b.text_id in embeddings:
            return cosine(embeddings[a.text_id], embeddings[b.text_id]) >= cos_threshold
        return False

    return _group(texts, cutoff, mergeable, lambda t: t.text_id)


def dedup_images(
    images: Sequence[ImageItem],
    cutoff: datetime,
    embeddings: Mapping[str, Sequence[float]] | None = None,
    phash_max_hamming: int = 6,
    cos_threshold: float = 0.97,
) -> list[DedupGroup[ImageItem]]:
    def mergeable(a: ImageItem, b: ImageItem) -> bool:
        guard = lambda i: (i.context, i.result, normalize_text(i.ocr_text), i.has_qr, i.has_person)  # noqa: E731
        if guard(a) != guard(b):
            return False
        if a.content_hash == b.content_hash:
            return True
        if a.phash is not None and b.phash is not None and hamming(a.phash, b.phash) <= phash_max_hamming:
            return True
        if embeddings and a.image_id in embeddings and b.image_id in embeddings:
            return cosine(embeddings[a.image_id], embeddings[b.image_id]) >= cos_threshold
        return False

    return _group(images, cutoff, mergeable, lambda i: i.image_id)
