import pytest
import torch

from conftest import make_batch, small_cfg
from omnirisk.evaluation.faithfulness import comprehensiveness, replay_error
from omnirisk.model import RiskModel
from omnirisk.state_updater import MEM_GROUPS
from omnirisk.trainer import Trainer


def _model(mode="recurrent", seed=0):
    torch.manual_seed(seed)
    return RiskModel(small_cfg(mode).model).eval()


@pytest.mark.parametrize("mode", ["recurrent", "snapshot"])
def test_future_days_do_not_affect_past_outputs(mode):
    model, batch = _model(mode), make_batch()
    t0 = 4
    with torch.no_grad():
        a = model(batch)
        for m in batch.tokens:
            batch.tokens[m][:, t0 + 1 :] += 5.0
        b = model(batch)
    assert torch.allclose(a.state[:, : t0 + 1], b.state[:, : t0 + 1])
    assert torch.allclose(a.risk_logit[:, : t0 + 1], b.risk_logit[:, : t0 + 1])
    assert not torch.allclose(a.state[:, t0 + 1 :], b.state[:, t0 + 1 :])


def test_gate_is_zero_without_new_events():
    model, batch = _model(), make_batch()
    st = model.state
    with torch.no_grad():
        tok, mask = model.project(batch)
        carry = st.init_carry(3, torch.device("cpu"))
        carry, *_ = st.step(carry, {k: v[:, 0] for k, v in tok.items()}, {k: v[:, 0] for k, v in mask.items()}, torch.ones(3))
        empty = {k: torch.zeros_like(v[:, 1]) for k, v in mask.items()}
        new, *_ = st.step(carry, {k: v[:, 1] for k, v in tok.items()}, empty, torch.ones(3))
    assert torch.allclose(new.mem, st.decay(carry.mem, torch.ones(3)))
    assert torch.allclose(new.obs, carry.obs)
    assert (new.stale == carry.stale + 1).all()


def test_incremental_steps_match_full_unroll():
    model, batch = _model(), make_batch()
    with torch.no_grad():
        full = model(batch).state
        tok, mask = model.project(batch)
        carry = model.state.init_carry(3, torch.device("cpu"))
        for t in range(batch.day_gap.shape[1]):
            carry, s, *_ = model.state.step(
                carry, {k: v[:, t] for k, v in tok.items()}, {k: v[:, t] for k, v in mask.items()}, batch.day_gap[:, t]
            )
            assert torch.allclose(s, full[:, t], atol=1e-6)


def test_replay_is_deterministic_and_finite_with_missing_modalities():
    model, batch = _model(), make_batch(empty_days=(2, 3))
    batch.masks["image"][:] = False
    assert replay_error(model, batch) == 0.0
    with torch.no_grad():
        out = model(batch)
    assert torch.isfinite(out.state).all() and torch.isfinite(out.risk_logit).all()


def test_p_and_c2_share_parameter_count():
    count = lambda m: sum(p.numel() for p in m.parameters())  # noqa: E731
    assert count(_model("recurrent")) == count(_model("snapshot"))


@pytest.mark.parametrize("mode", ["recurrent", "snapshot"])
def test_training_reduces_risk_loss(mode):
    cfg = small_cfg(mode)
    cfg.train.lr = 3e-3
    torch.manual_seed(0)
    trainer = Trainer(RiskModel(cfg.model), cfg)
    batch = make_batch(B=4)
    batch.no_change[:, 5] = True
    history = [trainer.step(batch) for _ in range(40)]
    assert all(torch.isfinite(torch.tensor(list(h.values()))).all() for h in history)
    assert history[-1]["risk"] < history[0]["risk"]


def test_burn_in_days_are_unsupervised():
    cfg = small_cfg()
    trainer = Trainer(_model(), cfg)
    batch = make_batch()
    batch.weights[:, cfg.data.burn_in_days :] = 0.0
    assert trainer.compute_losses(batch)["risk"].item() == 0.0


def test_comprehensiveness_runs_on_cited_sets():
    model, batch = _model(), make_batch()
    cited = [{e for e in batch.evidence_ids["behavior"][b][-1] if e} for b in range(3)]
    assert comprehensiveness(model, batch, cited).shape == (3,)


def test_decay_moves_memory_toward_prior():
    st = _model().state
    mem = st.slot_init[: len(MEM_GROUPS)].detach()[None] + 1.0
    far = st.decay(mem, torch.tensor([1000.0]))
    assert torch.allclose(far, st.slot_init[: len(MEM_GROUPS)][None], atol=1e-4)
