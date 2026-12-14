"""Fixed semantic slots with daily recurrent update (P) or prefix-recomputed snapshot (C2/C1) (report §4.5, §7.2.2).

Memory groups (recurrent): BEHAVIOR, CONTENT, IMAGE and the persistent IDENTITY group.
Observation groups (overwritten daily, carried forward when absent): STATISTICS, RELATION, PROFILE.
P and C2 share every module; `mode` is the only difference. The policy never enters this module.
Ablation flags implement report §7.2.4 and are off by default.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from .batching import RECURRENT_MODALITIES

MEM_GROUPS = ("behavior", "content", "image", "identity")
OBS_GROUPS = ("statistics", "relation", "profile")
GROUPS = MEM_GROUPS + OBS_GROUPS
STATE_ABLATIONS = frozenset({"no_prev_state", "obs_recurrent", "no_time_gap"})


@dataclass
class StateCarry:
    mem: torch.Tensor  # [B, Gm, S, H]
    obs: torch.Tensor  # [B, Go, S, H]
    seen: torch.Tensor  # [B, G] bool, group has ever received evidence
    stale: torch.Tensor  # [B, G] days since the group last received evidence

    def detach(self) -> StateCarry:
        return StateCarry(self.mem.detach(), self.obs.detach(), self.seen, self.stale.detach())

    def nbytes(self) -> int:
        return sum(t.element_size() * t.nelement() for t in (self.mem, self.obs, self.seen, self.stale))


class CrossAttention(nn.Module):
    def __init__(self, hidden: int, heads: int, dropout: float) -> None:
        super().__init__()
        self.norm_q = nn.LayerNorm(hidden)
        self.norm_kv = nn.LayerNorm(hidden)
        self.attn = nn.MultiheadAttention(hidden, heads, dropout=dropout, batch_first=True)
        self.ff = nn.Sequential(
            nn.LayerNorm(hidden), nn.Linear(hidden, 2 * hidden), nn.GELU(), nn.Linear(2 * hidden, hidden)
        )

    def forward(self, q: torch.Tensor, kv: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """q [B,S,H], kv [B,L,H], mask [B,L]. Rows with no valid key return zeros."""
        has = mask.any(-1)
        safe = mask.clone()
        safe[:, 0] |= ~has
        kv = self.norm_kv(kv)
        out, w = self.attn(self.norm_q(q), kv, kv, key_padding_mask=~safe)
        out = q + out
        out = out + self.ff(out)
        keep = has[:, None, None].to(out.dtype)
        return out * keep, w * keep


class SlotState(nn.Module):
    def __init__(
        self,
        hidden: int,
        slots_per_group: int,
        heads: int,
        dropout: float,
        mode: str,
        ablations: frozenset[str] = frozenset(),
    ) -> None:
        super().__init__()
        if mode not in ("recurrent", "snapshot", "single"):
            raise ValueError(f"unknown state mode {mode!r}")
        unknown = set(ablations) - STATE_ABLATIONS
        if unknown:
            raise ValueError(f"unknown state ablations {sorted(unknown)}")
        self.mode = mode
        self.ablations = frozenset(ablations)
        self.S = slots_per_group
        self.H = hidden
        self.slot_init = nn.Parameter(torch.randn(len(GROUPS), slots_per_group, hidden) * 0.02)
        self.group_emb = nn.Parameter(torch.zeros(len(GROUPS), 1, hidden))
        self.readout = nn.ModuleDict({g: CrossAttention(hidden, heads, dropout) for g in GROUPS})
        self.time_emb = nn.Linear(1, hidden)
        self.gate = nn.Linear(3 * hidden, hidden)
        self.decay_rate = nn.Parameter(torch.zeros(len(MEM_GROUPS)))

    @property
    def n_slots(self) -> int:
        return len(GROUPS) * self.S

    def init_carry(self, batch: int, device: torch.device) -> StateCarry:
        Gm = len(MEM_GROUPS)
        return StateCarry(
            mem=self.slot_init[:Gm].expand(batch, -1, -1, -1),
            obs=self.slot_init[Gm:].expand(batch, -1, -1, -1),
            seen=torch.zeros(batch, len(GROUPS), dtype=torch.bool, device=device),
            stale=torch.zeros(batch, len(GROUPS), device=device),
        )

    def _dt(self, dt: torch.Tensor) -> torch.Tensor:
        return torch.ones_like(dt) if "no_time_gap" in self.ablations else dt

    def decay(self, mem: torch.Tensor, dt: torch.Tensor) -> torch.Tensor:
        """Deterministic decay toward the learned slot prior."""
        init = self.slot_init[: len(MEM_GROUPS)]
        f = torch.exp(-F.softplus(self.decay_rate)[None, :, None, None] * dt[:, None, None, None])
        return init + (mem - init) * f

    def decay_factor(self, group_index: int, dt: float) -> float:
        return float(torch.exp(-F.softplus(self.decay_rate[group_index]) * dt))

    def _kv(self, g: str, tok: dict[str, torch.Tensor], mask: dict[str, torch.Tensor]):
        if g == "identity":
            return (
                torch.cat([tok[m] for m in RECURRENT_MODALITIES], dim=-2),
                torch.cat([mask[m] for m in RECURRENT_MODALITIES], dim=-1),
            )
        return tok[g], mask[g]

    def _compose(self, mem: torch.Tensor, obs: torch.Tensor) -> torch.Tensor:
        s = torch.cat([mem, obs], dim=1) + self.group_emb
        return s.flatten(1, 2)  # [B, K, H]

    def _gate(self, prev, cand, phi, has):
        g = torch.sigmoid(self.gate(torch.cat([prev, cand, phi[:, None].expand_as(cand)], -1)))
        return g * has[:, None, None]  # fixed to 0 when the group has no new evidence

    def _observe(self, carry, tok, mask, phi):
        Gm = len(MEM_GROUPS)
        B = carry.obs.shape[0]
        obs, has, attn = [], [], {}
        for i, g in enumerate(OBS_GROUPS):
            kv, m = self._kv(g, tok, mask)
            out, a = self.readout[g](self.slot_init[Gm + i].expand(B, -1, -1), kv, m)
            present = m.any(-1)
            prev = carry.obs[:, i]
            if "obs_recurrent" in self.ablations:
                gate = self._gate(prev, out, phi, present)
                obs.append((1 - gate) * prev + gate * out)
            else:
                obs.append(torch.where(present[:, None, None], out, prev))
            has.append(present)
            attn[g] = a
        return torch.stack(obs, 1), torch.stack(has, 1), attn

    def _staleness(self, carry, has: torch.Tensor, dt: torch.Tensor):
        stale = torch.where(has, torch.zeros_like(carry.stale), carry.stale + dt[:, None])
        return carry.seen | has, stale

    def step(self, carry: StateCarry, tok, mask, dt: torch.Tensor):
        """One recurrent day. tok[m] [B,L,H], mask[m] [B,L], dt [B].

        Returns (new_carry, S_t [B,K,H], stable_ref [B,K,H], attn {group: [B,S,L]}, gates [B,Gm]).
        """
        raw_dt, dt = dt, self._dt(dt)
        B = dt.shape[0]
        prev_mem = carry.mem
        if "no_prev_state" in self.ablations:
            prev_mem = self.slot_init[: len(MEM_GROUPS)].expand(B, -1, -1, -1)
        decayed = self.decay(prev_mem, dt)
        phi = self.time_emb(torch.log1p(dt)[:, None])
        mem, has_mem, gates, attn = [], [], [], {}
        for i, g in enumerate(MEM_GROUPS):
            kv, m = self._kv(g, tok, mask)
            prev = prev_mem[:, i]
            cand, a = self.readout[g](prev, kv, m)
            has = m.any(-1)
            gate = self._gate(prev, cand, phi, has)
            mem.append((1 - gate) * decayed[:, i] + gate * cand)
            has_mem.append(has)
            gates.append(gate.mean((-1, -2)))
            attn[g] = a
        mem = torch.stack(mem, 1)
        obs, has_obs, attn_obs = self._observe(carry, tok, mask, phi)
        attn.update(attn_obs)
        seen, stale = self._staleness(carry, torch.cat([torch.stack(has_mem, 1), has_obs], 1), raw_dt)
        state = self._compose(mem, obs)
        stable_ref = self._compose(self.decay(prev_mem, torch.ones_like(dt)), obs)
        return StateCarry(mem, obs, seen, stale), state, stable_ref, attn, torch.stack(gates, 1)

    def _snapshot_mem(self, tok, mask, day_gap: torch.Tensor, t: int):
        """C2: slots read all tokens of days <= t with an age embedding; no previous memory."""
        c = self._dt(day_gap).cumsum(1)
        age = self.time_emb(torch.log1p(c[:, t : t + 1] - c[:, : t + 1])[..., None])  # [B, t+1, H]
        tok_t = {k: v[:, : t + 1] + age[:, :, None] for k, v in tok.items()}
        mask_t = {k: v[:, : t + 1] for k, v in mask.items()}
        B = day_gap.shape[0]
        mem, has_today = [], []
        for i, g in enumerate(MEM_GROUPS):
            kv, m = self._kv(g, tok_t, mask_t)
            q = self.slot_init[i].expand(B, -1, -1)
            out, _ = self.readout[g](q, kv.flatten(1, 2), m.flatten(1, 2))
            mem.append(torch.where(m.flatten(1, 2).any(-1)[:, None, None], out, q))
            has_today.append(m[:, t].any(-1))
        return torch.stack(mem, 1), torch.stack(has_today, 1)

    def forward(self, tok, mask, day_gap: torch.Tensor, tbptt_days: int | None = None):
        """tok[m] [B,T,L,H], mask[m] [B,T,L], day_gap [B,T]. Always starts from the prior: no cached state input.

        Returns (state [B,T,K,H], stable_ref, stale [B,T,G], gates [B,T,Gm]).
        """
        B, T = day_gap.shape
        carry = self.init_carry(B, day_gap.device)
        states, refs, stales, gates = [], [], [], []
        for t in range(T):
            tok_t = {k: v[:, t] for k, v in tok.items()}
            mask_t = {k: v[:, t] for k, v in mask.items()}
            dt = day_gap[:, t]
            if self.mode == "recurrent":
                carry, state, ref, _, gate = self.step(carry, tok_t, mask_t, dt)
                if tbptt_days and (t + 1) % tbptt_days == 0:
                    carry = carry.detach()
            else:
                mem, has_mem = self._snapshot_mem(tok, mask, day_gap, t)
                phi = self.time_emb(torch.log1p(self._dt(dt))[:, None])
                obs, has_obs, _ = self._observe(carry, tok_t, mask_t, phi)
                seen, stale = self._staleness(carry, torch.cat([has_mem, has_obs], 1), dt)
                carry = StateCarry(mem, obs, seen, stale)
                state = ref = self._compose(mem, obs)
                gate = torch.zeros(B, len(MEM_GROUPS), device=day_gap.device)
            states.append(state)
            refs.append(ref)
            stales.append(carry.stale)
            gates.append(gate)
        return torch.stack(states, 1), torch.stack(refs, 1), torch.stack(stales, 1), torch.stack(gates, 1)
