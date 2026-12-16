"""Training loop (report §5.4, §6.5).

Every batch unrolls all 30 days from the slot prior with the current parameters.
The trainer has no snapshot-store dependency by construction.
Runs on GPU (single device, or DDP under torchrun) with bf16/fp16 autocast.
"""

from __future__ import annotations

import contextlib
from collections.abc import Iterable

import torch
from torch.nn.parallel import DistributedDataParallel

from .batching import UNLABELED, WEAK, SequenceBatch
from .config import Config
from .device import amp_dtype, init_distributed, resolve_device
from .losses import abstain_loss, aux_ce, future_loss, pu_loss, risk_loss, stable_loss
from .model import RiskModel


class Trainer:
    def __init__(self, model: RiskModel, cfg: Config, optimizer: torch.optim.Optimizer | None = None) -> None:
        self.cfg = cfg
        self.device = resolve_device(cfg.train.device)
        self.core = model.to(self.device)
        # C2 leaves the gate/decay unused and the "future" stage leaves detector heads unused.
        self.model = (
            DistributedDataParallel(self.core, device_ids=[self.device.index], find_unused_parameters=True)
            if init_distributed()
            else self.core
        )
        self.amp_dtype = amp_dtype(cfg.train.amp_dtype) if self.device.type == "cuda" else None
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.amp_dtype is torch.float16)
        self.optimizer = optimizer or torch.optim.AdamW(
            self.core.parameters(), lr=cfg.train.lr, weight_decay=cfg.train.weight_decay
        )

    def _autocast(self):
        if self.amp_dtype is None:
            return contextlib.nullcontext()
        return torch.autocast(device_type=self.device.type, dtype=self.amp_dtype)

    def compute_losses(self, batch: SequenceBatch, stage: str | None = None) -> dict[str, torch.Tensor]:
        tc = self.cfg.train
        stage = stage or tc.stage
        batch = batch.to(self.device)
        burn_in = self.cfg.data.burn_in_days
        with self._autocast():
            out = self.model(batch, tbptt_days=tc.tbptt_days)
            weights = batch.weights.clone()
            weights[:, :burn_in] = 0.0
            risk_logit = out.risk_logit.float()
            zero = risk_logit.sum() * 0.0
            losses = {
                "future": future_loss(
                    out.state, batch.tokens, batch.masks, self.core.future_heads, tc.tau, tc.future_neg_min_gap_days
                ),
                "risk": zero,
                "stable": zero,
                "abstain": zero,
                "pu": zero,
                "type": zero,
                "severity": zero,
            }
            if stage == "joint":
                losses["risk"] = risk_loss(risk_logit, batch.targets, weights)
                losses["stable"] = stable_loss(out.state.float(), out.stable_ref.float(), batch.no_change)
                losses["abstain"] = abstain_loss(out.abstain_logit.float(), risk_logit, batch.targets, weights)
                if batch.label_kind is not None and tc.lambda_pu > 0:
                    post = torch.zeros_like(batch.label_kind, dtype=torch.bool)
                    post[:, burn_in:] = True
                    losses["pu"] = pu_loss(
                        risk_logit, (batch.label_kind == WEAK) & post, (batch.label_kind == UNLABELED) & post, tc.pu_prior
                    )
                for name, logits, targets in (
                    ("type", out.type_logits, batch.type_targets),
                    ("severity", out.severity_logits, batch.severity_targets),
                ):
                    if targets is not None:
                        targets = targets.clone()
                        targets[:, :burn_in] = -1
                    value = aux_ce(logits, targets)
                    if value is not None:
                        losses[name] = value
        losses["total"] = (
            tc.lambda_risk * losses["risk"]
            + tc.lambda_future * losses["future"]
            + tc.lambda_stable * losses["stable"]
            + tc.lambda_abstain * losses["abstain"]
            + tc.lambda_pu * losses["pu"]
            + tc.lambda_type * losses["type"]
            + tc.lambda_severity * losses["severity"]
        )
        return losses

    def step(self, batch: SequenceBatch, stage: str | None = None) -> dict[str, float]:
        self.model.train()
        losses = self.compute_losses(batch, stage)
        if not torch.isfinite(losses["total"]):
            raise FloatingPointError(f"non-finite loss: { {k: float(v.detach()) for k, v in losses.items()} }")
        self.optimizer.zero_grad(set_to_none=True)
        self.scaler.scale(losses["total"]).backward()
        self.scaler.unscale_(self.optimizer)
        torch.nn.utils.clip_grad_norm_(self.core.parameters(), self.cfg.train.grad_clip)
        self.scaler.step(self.optimizer)
        self.scaler.update()
        return {k: float(v.detach()) for k, v in losses.items()}

    def fit(self, batches: Iterable[SequenceBatch], stage: str | None = None) -> list[dict[str, float]]:
        return [self.step(b, stage) for _ in range(self.cfg.train.epochs) for b in batches]
