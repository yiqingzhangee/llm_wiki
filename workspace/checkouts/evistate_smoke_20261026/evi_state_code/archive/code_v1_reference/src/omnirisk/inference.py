"""Daily online inference for P (report §4.5, §4.6).

Reuses yesterday's snapshot only when model/state versions and the evidence prefix match;
otherwise rebuilds from the last 30 days of the ledger. Runs even on days with no new data,
recording staleness, and abstains when the state is too stale or evidence is insufficient.
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import date, timedelta

import torch

from .batching import RECURRENT_MODALITIES, SequenceBatch, SequenceSample, collate
from .config import Config
from .decision_trace import DecisionTrace, evidence_scores, merge_pool, select_citations
from .encoders.base import EncoderOutput
from .ledger import EvidenceLedger, cutoff_for
from .model import RiskModel
from .schema import DayPacket
from .sequence import build_day_packets, evidence_prefix_hash
from .snapshot_store import Snapshot, SnapshotStore
from .state_updater import GROUPS, MEM_GROUPS, OBS_GROUPS


class InferenceRunner:
    def __init__(
        self,
        model: RiskModel,
        cfg: Config,
        ledger: EvidenceLedger,
        store: SnapshotStore,
        encode_day: Callable[[DayPacket], dict[str, EncoderOutput]],
        policy_tokens: torch.Tensor,
        policy_mask: torch.Tensor,
        policy_index: dict[str, int],
    ) -> None:
        if cfg.model.state_mode != "recurrent":
            raise ValueError("online inference serves the recurrent model P only")
        self.model = model
        self.cfg = cfg
        self.ledger = ledger
        self.store = store
        self.encode_day = encode_day
        self.policy_tokens = policy_tokens
        self.policy_mask = policy_mask
        self.policy_index = policy_index

    @torch.no_grad()
    def run_day(self, user_id: str, day: date, policy_version: str) -> DecisionTrace:
        self.model.eval()
        mc, dc = self.cfg.model, self.cfg.data
        cutoff = cutoff_for(day, dc)
        yesterday = day - timedelta(days=1)
        prefix = evidence_prefix_hash(self.ledger, user_id, cutoff, yesterday, dc)
        snap = self.store.get_compatible(user_id, yesterday, mc.model_version, mc.state_version, prefix)

        if snap is not None:
            packets = build_day_packets(self.ledger, user_id, day, dc, knowledge_cutoff=cutoff, window_days=1)
            carry, state = snap.carry, snap.state
            pools, modality_of, prev_risk = dict(snap.pools), dict(snap.modality_of), snap.risk_score
        else:
            packets = build_day_packets(self.ledger, user_id, day, dc, knowledge_cutoff=cutoff)
            carry, state = self.model.state.init_carry(1, torch.device("cpu")), None
            pools, modality_of, prev_risk = {}, {}, None

        policy_id = self.policy_index[policy_version]
        prev_state = state
        for packet in packets:
            sample = SequenceSample(user_id, [self.encode_day(packet)], [1.0], [policy_id], [0.0], [0.0], [False])
            batch = collate([sample], mc.modality_dims, self.policy_tokens, self.policy_mask)
            tok, mask = self.model.project(batch)
            prev_state = state
            carry, state, _, attn, _ = self.model.state.step(
                carry, {k: v[:, 0] for k, v in tok.items()}, {k: v[:, 0] for k, v in mask.items()}, batch.day_gap[:, 0]
            )
            self._update_pools(pools, modality_of, attn, batch)
        if prev_state is None:
            prev_state = state

        pol, pol_mask = self.model.policy(batch)
        risk_logit, abstain_logit, slot_w, _ = self.model.detect(state, prev_state, pol[:, 0], pol_mask[:, 0])
        risk = float(torch.sigmoid(risk_logit[0]))
        citations = select_citations(
            evidence_scores(pools, slot_w[0].tolist()), modality_of, mc.citation_quota_per_modality, mc.max_citations
        )
        seen, stale = carry.seen[0], carry.stale[0]
        S = self.model.state.S
        trace = DecisionTrace(
            user_id=user_id,
            day=day,
            model_version=mc.model_version,
            state_version=mc.state_version,
            policy_version=policy_version,
            risk_score=risk,
            score_delta=None if prev_risk is None else risk - prev_risk,
            evidence_ids=citations,
            slot_deltas={g: float((state - prev_state)[0, i * S : (i + 1) * S].norm()) for i, g in enumerate(GROUPS)},
            stale_days={g: float(stale[i]) if seen[i] else None for i, g in enumerate(GROUPS)},
            abstain=False,
            abstain_reason=self._abstain_reason(seen, stale, citations, float(torch.sigmoid(abstain_logit[0]))),
        )
        trace.abstain = trace.abstain_reason is not None

        self.store.put(
            Snapshot(
                user_id=user_id,
                day=day,
                model_version=mc.model_version,
                state_version=mc.state_version,
                prefix_hash=evidence_prefix_hash(self.ledger, user_id, cutoff, day, dc),
                carry=carry,
                state=state,
                risk_score=risk,
                pools=pools,
                modality_of=modality_of,
            )
        )
        return trace

    def _update_pools(self, pools, modality_of, attn, batch: SequenceBatch) -> None:
        S = self.model.state.S
        for gi, g in enumerate(GROUPS):
            mods = RECURRENT_MODALITIES if g == "identity" else (g,)
            ids = [e for m in mods for e in batch.evidence_ids[m][0][0]]
            mod_of_pos = [m for m in mods for _ in batch.evidence_ids[m][0][0]]
            if g in OBS_GROUPS and not any(ids):
                continue  # observation carried forward: keep its pool
            decay = self.model.state.decay_factor(gi, 1.0) if g in MEM_GROUPS else 0.0
            a = attn[g][0]
            for s in range(S):
                today: dict[str, float] = {}
                for l, (e, m) in enumerate(zip(ids, mod_of_pos)):
                    if e is not None:
                        today[e] = today.get(e, 0.0) + float(a[s, l])
                        modality_of[e] = m
                k = gi * S + s
                pools[k] = merge_pool(pools.get(k, {}), today, decay, self.cfg.model.evidence_pool_size)

    def _abstain_reason(self, seen, stale, citations, abstain_prob: float) -> str | None:
        mc = self.cfg.model
        if not seen.any():
            return "no_evidence"
        if float(stale[seen].min()) > mc.max_stale_days:
            return "stale_state"
        if len(citations) < mc.min_evidence:
            return "insufficient_evidence"
        if abstain_prob > mc.abstain_threshold:
            return "model_abstain"
        return None
