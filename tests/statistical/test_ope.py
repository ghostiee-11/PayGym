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
