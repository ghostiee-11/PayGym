import numpy as np

from paygym.core.types import USER_CAUSED, FailureCode
from paygym.env.outcomes import capacity_factor, draw_orders, resolve, timeout_prob
from paygym.env.world import World


def setup(tiny, n=400_000, seed=0):
    tiny["delay"] = {"timeout_s": 2.0, "pi_late": 0.3}
    tiny["gateways"]["latency"] = {"median_ms": [800, 1200, 1500], "sigma": 0.6}
    w = World.from_config(tiny)
    o = draw_orders(w, 0, n, np.random.default_rng(seed))
    pt = timeout_prob(w)
    return w, o, pt


def run(w, o, pt, g):
    n = len(o.ts)
    gw = np.full(n, g)
    p_eff = np.full(n, 1 / (1 + np.exp(-w.b_g[g])))
    pu = w.p_user[o.issuer, o.method]
    pi = w.issuer_fail_base[o.issuer]
    return resolve(w, p_eff, pi, pu, pt[gw, o.method], o.ts, o.method, gw, o.u[:, 0], o.z[:, 0])


def test_empirical_success_matches_expected(tiny):
    w, o, pt = setup(tiny)
    for g in range(3):
        r = run(w, o, pt, g)
        se = np.sqrt(r.p_success.mean() * (1 - r.p_success.mean()) / len(r.success))
        assert abs(r.success.mean() - r.p_success.mean()) < 4 * se


def test_user_and_issuer_failures_identical_across_gateways(tiny):
    w, o, pt = setup(tiny, n=50_000)
    codes = [run(w, o, pt, g).code for g in range(3)]
    fixed = [int(c) for c in USER_CAUSED] + [int(FailureCode.ISSUER_DOWN)]
    masks = [np.isin(c, fixed) for c in codes]
    assert all(np.array_equal(masks[0], m) for m in masks)
    assert all(np.array_equal(codes[0][masks[0]], c[masks[0]]) for c in codes)


def test_feedback_never_matures_before_decision(tiny):
    w, o, pt = setup(tiny, n=10_000)
    r = run(w, o, pt, 2)
    assert (r.matured_ts > o.ts).all()


def test_capacity_factor():
    k = capacity_factor(np.array([50.0, 100.0, 200.0]), np.array([100.0] * 3), kappa=1.0)
    assert k[0] == 1 and k[1] == 1 and np.isclose(k[2], np.exp(-1))
