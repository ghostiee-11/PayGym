import numpy as np
import pytest

from paygym.core.types import USER_CAUSED, Decision, InvalidDecisionError
from paygym.env.engine import run
from paygym.env.world import World
from paygym.policies.baselines import StaticPriority, UniformRandom


@pytest.fixture
def world(tiny):
    tiny["retry"] = {"prob": 0.7}
    tiny["delay"] = {"pending_prob": [0, 0.2, 0.2, 0, 0], "pending_median_s": 5.0}
    return World.from_config(tiny)


class Spy(UniformRandom):
    name = "spy"

    def __init__(self):
        super().__init__()
        self.last_matured = -np.inf
        self.violations = 0

    def act(self, ctx):
        if len(ctx) and ctx.ts.min() < self.last_matured:
            self.violations += 1
        return super().act(ctx)

    def update(self, fb):
        self.last_matured = max(self.last_matured, fb.matured_ts.max())


def test_feedback_never_reaches_policy_early(world):
    spy = Spy()
    run(world, spy, seed=3)
    assert spy.violations == 0 and np.isfinite(spy.last_matured)


def test_retries_never_reuse_a_failed_gateway(world):
    log = run(world, UniformRandom(), seed=4).log
    order, action = log["order_id"], log["action"]
    multi = np.bincount(order) > 1
    assert multi.any()
    for o in np.flatnonzero(multi)[:500]:
        acts = action[order == o]
        assert len(set(acts.tolist())) == len(acts)


def test_order_success_at_least_attempt_success(world):
    log = run(world, UniformRandom(), seed=5).log
    order_sr = np.bincount(log["order_id"], weights=log["outcome"]).clip(0, 1).mean()
    assert order_sr >= log["outcome"].mean()


def test_crn_arrivals_and_user_failures_match_across_policies(world):
    a = run(world, UniformRandom(), seed=6).log
    b = run(world, StaticPriority(), seed=6).log
    fa, fb = a["attempt_no"] == 1, b["attempt_no"] == 1
    assert np.array_equal(a["ts"][fa], b["ts"][fb])
    ua = np.isin(a["failure_code"][fa], [int(c) for c in USER_CAUSED])
    ub = np.isin(b["failure_code"][fb], [int(c) for c in USER_CAUSED])
    assert np.array_equal(ua, ub)


def test_empirical_success_matches_ground_truth(world):
    r = run(world, UniformRandom(), seed=7)
    p = r.gt["gt_p_success"]
    assert abs(r.log["outcome"].mean() - p.mean()) < 4 * np.sqrt((p * (1 - p)).sum()) / len(p)


class Cheater(UniformRandom):
    name = "cheater"

    def act(self, ctx):
        d = super().act(ctx)
        return Decision(np.full(len(ctx), 99), d.propensity)


def test_invalid_policy_is_rejected(world):
    with pytest.raises(InvalidDecisionError):
        run(world, Cheater(), seed=8)


def test_network_fail_hits_only_its_methods_on_every_gateway(tiny):
    tiny["events"] = [{"kind": "network_fail", "methods": [1, 2], "points": [[0, 0.5], [60, 0.5]]}]
    log = run(World.from_config(tiny), UniformRandom(), seed=3).log
    code, method, action = (np.asarray(log[k]) for k in ("failure_code", "method", "action"))
    down = code == 3  # ISSUER_DOWN
    upi = np.isin(method, [1, 2])
    assert down[~upi].mean() < 0.01
    for g in range(3):
        assert abs(down[upi & (action == g)].mean() - 0.5 * 0.9) < 0.03  # after user failures
