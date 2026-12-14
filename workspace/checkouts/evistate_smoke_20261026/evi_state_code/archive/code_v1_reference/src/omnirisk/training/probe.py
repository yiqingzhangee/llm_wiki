"""Shared E1 trainer for structured-modality encoders (report §4.4, §7.4 E1).

Each candidate encoder is trained with the same linear risk probe, data, steps and
output dim, so candidates within a modality are comparable. Runs on GPU with AMP.
"""

from __future__ import annotations

import argparse
import contextlib
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch import nn

from ..config import TrainConfig
from ..device import amp_dtype, resolve_device
from ..label_builder import ResolvedLabel
from ..losses import risk_loss
from ..schema import DayPacket

Pool = Callable[[nn.Module, Any], torch.Tensor]


@dataclass
class ProbeSample:
    input: Any
    target: float
    weight: float


def build_samples(
    windows: Iterable[tuple[Sequence[DayPacket], ResolvedLabel]], extract: Callable[[Sequence[DayPacket]], Any]
) -> list[ProbeSample]:
    """Skip user-days whose modality is missing or whose label carries no weight; missing is never zero-filled."""
    out = []
    for packets, label in windows:
        x = extract(packets)
        if x is not None and label.weight > 0:
            out.append(ProbeSample(x, label.target, label.weight))
    return out


class ProbeTrainer:
    def __init__(self, encoder: nn.Module, pool: Pool, dim: int, cfg: TrainConfig) -> None:
        self.cfg = cfg
        self.device = resolve_device(cfg.device)
        self.encoder = encoder.to(self.device)
        self.head = nn.Linear(dim, 1).to(self.device)
        self.pool = pool
        self.amp = amp_dtype(cfg.amp_dtype) if self.device.type == "cuda" else None
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.amp is torch.float16)
        self.params = [*self.encoder.parameters(), *self.head.parameters()]
        self.optimizer = torch.optim.AdamW(self.params, lr=cfg.lr, weight_decay=cfg.weight_decay)

    def _autocast(self):
        if self.amp is None:
            return contextlib.nullcontext()
        return torch.autocast(device_type=self.device.type, dtype=self.amp)

    def _logits(self, inputs: Sequence[Any]) -> torch.Tensor:
        with self._autocast():
            z = torch.stack([self.pool(self.encoder, x) for x in inputs])
            return self.head(z).squeeze(-1).float()

    def step(self, batch: Sequence[ProbeSample]) -> float:
        self.encoder.train()
        target = torch.tensor([s.target for s in batch], device=self.device)
        weight = torch.tensor([s.weight for s in batch], device=self.device)
        loss = risk_loss(self._logits([s.input for s in batch]), target, weight)
        self.optimizer.zero_grad(set_to_none=True)
        self.scaler.scale(loss).backward()
        self.scaler.unscale_(self.optimizer)
        torch.nn.utils.clip_grad_norm_(self.params, self.cfg.grad_clip)
        self.scaler.step(self.optimizer)
        self.scaler.update()
        return float(loss.detach())

    @torch.no_grad()
    def predict(self, inputs: Sequence[Any]) -> torch.Tensor:
        self.encoder.eval()
        return torch.sigmoid(self._logits(inputs)).cpu()

    def fit(self, samples: Sequence[ProbeSample]) -> list[float]:
        g = torch.Generator().manual_seed(self.cfg.seed)
        losses = []
        for _ in range(self.cfg.epochs):
            order = torch.randperm(len(samples), generator=g).tolist()
            for i in range(0, len(order), self.cfg.batch_size):
                losses.append(self.step([samples[j] for j in order[i : i + self.cfg.batch_size]]))
        return losses


def run_cli(description: str, build_encoder: Callable[[list[ProbeSample]], nn.Module], pool: Pool) -> None:
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--samples", required=True, help="torch.save'd list[ProbeSample] from build_samples()")
    p.add_argument("--out", required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--amp-dtype", default="bfloat16")
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()

    samples: list[ProbeSample] = torch.load(a.samples, weights_only=False)
    encoder = build_encoder(samples)
    cfg = TrainConfig(
        device=a.device, amp_dtype=a.amp_dtype, epochs=a.epochs, batch_size=a.batch_size, lr=a.lr, seed=a.seed
    )
    losses = ProbeTrainer(encoder, pool, encoder.dim, cfg).fit(samples)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save(encoder.cpu(), a.out)
    print(f"{encoder.version}: {len(samples)} samples, final loss {losses[-1]:.4f} -> {a.out}")
