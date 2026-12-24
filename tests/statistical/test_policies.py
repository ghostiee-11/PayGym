import math

import numpy as np
import pytest

from paygym.core.types import ContextBatch, FeedbackBatch
from paygym.env.engine import run
from paygym.env.world import World
from paygym.policies.bandits import (
    UCB1,
    BOCPDGatedTS,
    CountWindowUCB,
    DiscountedTS,
    DiscountedUCB,
    EpsilonGreedy,
    PooledTS,
    SlidingWindowUCB,
)
from paygym.policies.contextual import GreedyGBT, LinTS, LinUCB
from paygym.policies.sr_window import SRWindow

POLICIES = [
    EpsilonGreedy, UCB1, DiscountedUCB, SlidingWindowUCB, DiscountedTS, SRWindow, PooledTS,
    BOCPDGatedTS, LinUCB, LinTS, GreedyGBT, CountWindowUCB,
]  # fmt: skip


@pytest.mark.parametrize("cls", POLICIES, ids=lambda c: c.name)
def test_converges_to_best_arm_on_stationary_two_arm_world(tiny, cls):
    if cls is GreedyGBT:
        pytest.importorskip("lightgbm")
    tiny.update(horizon_s=120.0)
    tiny["gateways"].update(n=2, base_sr=[0.95, 0.80])
    tiny["issuers"] = {"n": 1, "bd": 0.0, "td": 0.0}
    tiny["methods"] = {"weights": [0, 1, 0, 0, 0]}
    log = run(World.from_config(tiny), cls(), seed=1).log
    late = log["ts"] > 90
    assert (log["action"][late] == 0).mean() > 0.85  # every decision passed validate_decision


def test_ucb1_regret_below_auer_bound():
    p = np.array([0.9, 0.8, 0.5])
    t_n, regrets = 3000, []
    for seed in range(5):
        pol, rng = UCB1(), np.random.default_rng(seed)
        pol.reset(np.random.SeedSequence(seed), 3)
        reg = 0.0
        for t in range(t_n):
            one = np.array([t])
            ctx = ContextBatch(
                np.array([float(t)]), one, one, one * 0 + 1, one * 0, one * 0 + 1,
                np.array([1.0]), np.ones((1, 3), bool),
            )  # fmt: skip
            a = int(pol.act(ctx).action[0])
            r = rng.random() < p[a]
            ts = np.array([float(t)])
            pol.update(FeedbackBatch(one, np.array([a]), np.array([r]), one * 0, ts, ts, ts))
            reg += p.max() - p[a]
        regrets.append(reg)
    gaps = p.max() - p[p < p.max()]
    bound = sum(8 * math.log(t_n) / d + (1 + math.pi**2 / 3) * d for d in gaps)
    assert np.mean(regrets) < bound


def test_ts_propensities_are_exact_sample_shares(tiny):
    pol = DiscountedTS()
    pol.reset(np.random.SeedSequence(0), 3)
    n = 50
    ctx = ContextBatch(
        np.zeros(n), np.arange(n), np.arange(n), np.ones(n, np.int64), np.zeros(n, np.int64),
        np.ones(n, np.int64), np.ones(n), np.ones((n, 3), bool),
    )  # fmt: skip
    d = pol.act(ctx)
    assert ((d.propensity * pol.draws) % 1 == 0).all()  # shares of the group's samples
    assert np.allclose(d.propensity.sum(axis=1), 1.0)
    assert (d.propensity[np.arange(n), d.action] > 0).all()


def test_ts_uniform_mix_floors_propensities_and_matches_frequencies():
    pol = DiscountedTS(uniform_mix=0.06)
    pol.reset(np.random.SeedSequence(0), 3)
    pol._grow(1)
    pol.s[0], pol.n[0] = [900.0, 10.0, 10.0], [1000.0, 1000.0, 1000.0]  # arm 0 dominates
    n = 60_000
    ctx = ContextBatch(
        np.zeros(n), np.arange(n), np.arange(n), np.ones(n, np.int64), np.zeros(n, np.int64),
        np.zeros(n, np.int64), np.ones(n), np.ones((n, 3), bool),
    )  # fmt: skip
    d = pol.act(ctx)
    assert pol.name == "d_ts_mix0.06"
    assert (d.propensity >= 0.02 - 1e-12).all()
    freq = np.bincount(d.action, minlength=3) / n
    assert np.allclose(freq, d.propensity.mean(axis=0), atol=0.005)


def test_bocpd_gated_ts_returns_to_a_gateway_after_it_recovers():
    from paygym import scenarios
    from paygym.env.engine import run
    from paygym.policies.bandits import BOCPDGatedTS, DiscountedTS

    def g0_share(pol, a, b):  # G0 is down 300 to 330 s, its first flap
        log = run(scenarios.make("flapping-v1", horizon_s=400.0), pol, 0).log
        m = (log["attempt_no"] == 1) & (log["ts"] >= a) & (log["ts"] < b)
        return (log["action"][m] == 0).mean()

    hybrid = BOCPDGatedTS()
    assert g0_share(hybrid, 360, 390) > 0.25  # pre-outage share is about 0.43
    assert {g for _, g in hybrid.alarms} == {0}
    assert any(300 <= t <= 305 for t, _ in hybrid.alarms)  # outage
    assert any(330 <= t <= 340 for t, _ in hybrid.alarms)  # recovery
    # the same long memory without the detector still avoids G0
    assert g0_share(DiscountedTS(gamma=0.999, uniform_mix=0.02), 360, 390) < 0.1


@pytest.mark.parametrize("seed", [0, 1])
def test_pooled_ts_learns_a_new_gateway_faster_than_flat_ts(seed):
    from paygym import scenarios
    from paygym.env.engine import run
    from paygym.policies.bandits import DiscountedTS, PooledTS

    def regret(pol):  # G5 joins at 600 s; first 10k first attempts after that
        r = run(scenarios.make("cold_start-v1", horizon_s=660.0), pol, seed)
        log = r.log
        i = np.flatnonzero((log["attempt_no"] == 1) & (log["ts"] >= 600))[:10_000]
        return (r.gt["gt_p_best"][i] - r.gt["gt_p_success"][i]).mean()

    assert regret(PooledTS()) < 0.85 * regret(DiscountedTS())


def test_lin_ts_propensities_match_frequencies():
    pol = LinTS(draws=32)
    pol.reset(np.random.SeedSequence(0), 3)
    n = 30_000
    ctx = ContextBatch(
        np.zeros(n), np.arange(n), np.arange(n), np.ones(n, np.int64), np.zeros(n, np.int64),
        np.zeros(n, np.int64), np.ones(n), np.ones((n, 3), bool),
    )  # fmt: skip
    d = pol.act(ctx)  # empty model: draws spread over all three gateways
    assert np.allclose(d.propensity.sum(axis=1), 1.0)
    freq = np.bincount(d.action, minlength=3) / n
    assert np.allclose(freq, d.propensity.mean(axis=0), atol=0.01)


def test_count_window_ucb_forgets_after_window_outcomes():
    pol = CountWindowUCB(window=4)
    pol.reset(np.random.SeedSequence(0), 2)
    n = 7
    ctx = ContextBatch(
        np.zeros(n), np.arange(n), np.arange(n), np.ones(n, np.int64), np.zeros(n, np.int64),
        np.zeros(n, np.int64), np.ones(n), np.ones((n, 2), bool),
    )  # fmt: skip
    pol.act(ctx)
    z, t = np.zeros(n, np.int64), np.arange(n, dtype=np.float64)
    out = np.array([0, 0, 1, 1, 1, 1, 0], bool)  # the two failures fall out of a window of 4
    pol.update(FeedbackBatch(ctx.txn_id[:6], z[:6], out[:6], z[:6], t[:6], t[:6], t[:6]))
    assert pol.ring[0, 0].tolist() == [1.0, 1.0, 1.0, 1.0] and pol.pos[0, 0] == 6
    # the next outcome replaces the oldest one kept (outcome 3)
    pol.update(FeedbackBatch(ctx.txn_id[6:], z[6:], out[6:], z[6:], t[6:], t[6:], t[6:]))
    assert pol.ring[0, 0].tolist() == [1.0, 1.0, 0.0, 1.0]
