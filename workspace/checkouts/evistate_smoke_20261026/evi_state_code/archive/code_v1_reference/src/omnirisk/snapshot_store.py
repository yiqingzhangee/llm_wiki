"""Daily state snapshots for online inference and audit only (report §4.5). Never read by the trainer."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import torch

from .state_updater import StateCarry


@dataclass
class Snapshot:
    user_id: str
    day: date
    model_version: str
    state_version: str
    prefix_hash: str
    carry: StateCarry
    state: torch.Tensor  # [1, K, H]
    risk_score: float
    pools: dict[int, dict[str, float]]
    modality_of: dict[str, str]


class SnapshotStore:
    def __init__(self) -> None:
        self._data: dict[tuple[str, date], Snapshot] = {}

    def put(self, snap: Snapshot) -> None:
        self._data[(snap.user_id, snap.day)] = snap

    def get_compatible(
        self, user_id: str, day: date, model_version: str, state_version: str, prefix_hash: str
    ) -> Snapshot | None:
        """Reuse only when model version, state version and evidence prefix all match exactly."""
        snap = self._data.get((user_id, day))
        if snap is None:
            return None
        if (snap.model_version, snap.state_version, snap.prefix_hash) != (model_version, state_version, prefix_hash):
            return None
        return snap
