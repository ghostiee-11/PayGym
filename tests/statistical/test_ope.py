import numpy as np
import pytest

from paygym.ope.ci import estimate, estimate_all
from paygym.ope.estimators import Feedback, ZeroPropensityError, dr, ess, ips

MU = np.array([0.9, 0.7, 0.4])  # true mean reward per arm; target always plays arm 0


def toy(n, seed, pscore_wrong=False, q_wrong=False):
    rng = np.random.default_rng(seed)
    pb = np.array([0.2, 0.3, 0.5])
    a = rng.choice(3, n, p=pb)
    r = (rng.random(n) < MU[a]).astype(float)
    target = np.zeros((n, 3))
    target[:, 0] = 1.0
    ps = pb[a] * (1.5 if pscore_wrong else 1.0)
    q = np.tile(MU if not q_wrong else np.array([0.5, 0.5, 0.5]), (n, 1))
    return Feedback(a, r, np.minimum(ps, 1.0), target, q)


def test_ips_is_unbiased():
    est = [ips(toy(2000, s)).mean() for s in range(200)]
    assert abs(np.mean(est) - MU[0]) < 3 * np.std(est) / np.sqrt(len(est))


@pytest.mark.parametrize("wrong", ["pscore", "q"])
def test_dr_is_consistent_when_either_model_is_correct(wrong):
    fb = toy(200_000, 1, pscore_wrong=wrong == "pscore", q_wrong=wrong == "q")
    assert dr(fb).mean() == pytest.approx(MU[0], abs=0.01)
    if wrong == "pscore":  # IPS alone is biased then
        assert abs(ips(fb).mean() - MU[0]) > 0.1


def test_zero_propensity_is_refused_with_actionable_error():
    fb = toy(10, 0)
    with pytest.raises(ZeroPropensityError, match="paygym ope plan"):
        Feedback(fb.action, fb.reward, np.r_[0.0, fb.pscore[1:]], fb.target)


def test_ess():
    assert ess(np.ones(50)) == pytest.approx(50)
    assert ess(np.r_[np.ones(1), np.zeros(49)]) == pytest.approx(1)


@pytest.mark.parametrize("method", ["bootstrap", "bernstein"])
def test_ci_coverage(method):
    cover = []
    for s in range(60):
        e = estimate(toy(1500, 100 + s), "dr", method)
        cover.append(e.lo <= MU[0] <= e.hi)
    assert np.mean(cover) >= 0.88


def test_estimate_all_reports_every_estimator():
    est, n_eff = estimate_all(toy(3000, 5))
    assert [e.name for e in est] == [
        "ips",
        "clipped_ips",
        "snips",
        "dm",
        "dr",
        "switch_dr",
        "dr_shrinkage",
    ]
    assert 0 < n_eff < 3000


def test_validate_against_paygym_ground_truth():
    from paygym.ope.validate import validate
    from paygym.policies.baselines import UniformRandom

    s = {"horizon_s": 120.0, "traffic": {"base_tps": 100.0}}
    rows = validate("slow_drift-v1", UniformRandom(), [{"type": "static"}], [0], s)
    by = {r["estimator"]: r for r in rows}
    assert set(by) == {"ips", "clipped_ips", "snips", "dm", "dr", "switch_dr", "dr_shrinkage"}
    for name in ("ips", "dr"):
        r = by[name]
        assert abs(r["error"]) < 2 * (r["hi"] - r["lo"])  # within two CI widths of the truth


def test_tuned_clip_keeps_rare_large_weights():
    """Epsilon-greedy log where under 1% of positive weights carry 30% of the value: a 99th
    percentile clip loses that 30%; the MSE-tuned clip must not (D-27e)."""
    from paygym.ope.estimators import clipped_ips, dr_shrinkage, switch_dr

    rng = np.random.default_rng(0)
    n, g = 200_000, 3
    mismatch = rng.random(n) < 0.3  # logger's greedy arm is 1 here; the target's is always 0
    greedy = np.where(mismatch, 1, 0)
    probs = np.full((n, g), 0.02)
    probs[np.arange(n), greedy] = 0.96
    a = (rng.random(n)[:, None] > probs.cumsum(1)).sum(1)
    r = (rng.random(n) < np.where(a == 0, 0.9, 0.5)).astype(float)
    target = np.zeros((n, g))
    target[:, 0] = 1.0
    fb = Feedback(a, r, probs[np.arange(n), a], target, np.full((n, g), 0.7))
    for f in (clipped_ips, switch_dr, dr_shrinkage):
        assert abs(f(fb).mean() - 0.9) < 0.03, f.__name__


def test_unsupported_mass_counts_target_mass_on_zero_probability_gateways():
    from paygym.ope.data import Logged
    from paygym.ope.plan import unsupported_mass

    n = 4
    pvec = np.array([[1.0, 0.0], [0.5, 0.5], [1.0, 0.0], [0.5, 0.5]])
    d = Logged(
        np.zeros(n, np.int64), np.zeros(n, np.int64), np.zeros(n, np.int64), np.ones(n),
        pvec[:, 0], np.ones((n, 2), bool), np.arange(n, dtype=float), ["a", "b"], pvec,
    )  # fmt: skip
    # target always picks gateway 1: unsupported on rows 0 and 2
    assert unsupported_mass(d, {"type": "static", "order": [1, 0]}) == 0.5
    from dataclasses import replace

    assert unsupported_mass(replace(d, pvec=None), {"type": "static", "order": [1, 0]}) is None
    det = replace(d, pvec=None, pscore=np.ones(n))  # deterministic: only gateway 0 possible
    assert unsupported_mass(det, {"type": "static", "order": [1, 0]}) == 1.0


def test_plan_cost_compares_gateways_at_the_same_time():
    from paygym.ope.data import Logged
    from paygym.ope.plan import plan

    # Gateway 0 is 10 pp better throughout. Both are tried early; then an issuer outage cuts
    # both by 50 pp while the greedy router stays on gateway 0. Plain cell means make
    # gateway 1 look better (it was only seen before the outage) and the cost negative.
    rng = np.random.default_rng(0)
    n = 200_000
    ts = np.linspace(0, 3600, n)
    a = np.where(ts < 600, rng.integers(0, 2, n), 0)
    mu = np.array([0.9, 0.8])[a] - 0.5 * (ts >= 1800)
    r = (rng.random(n) < mu).astype(float)
    z = np.zeros(n, np.int64)
    d = Logged(z, z, a, r, np.ones(n), np.ones((n, 2), bool), ts, ["a", "b"])
    cost = plan(d, {"type": "uniform"}, 0.01, (0.1,))[0]["sr_cost_pp"]
    sign = np.where(a == 0, 1, -1).mean()  # early rows that chose gateway 1 gain by exploring
    assert cost == pytest.approx(0.1 * 0.05 * 100 * sign, abs=0.03)  # eps x (q_a - mean q), pp
