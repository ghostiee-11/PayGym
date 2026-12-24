import math

import numpy as np
import pytest

from paygym.detectors import BOCPD, CUSUM, PageHinkley, SRWindowDetector, lgamma, run, score

DETECTORS = [BOCPD, CUSUM, PageHinkley, SRWindowDetector]


def stream(seed, rates, length=400, n=200):
    """Binomial counts per bucket; `rates` switches at equal intervals."""
    rng = np.random.default_rng(seed)
    p = np.repeat(rates, length // len(rates))
    return rng.binomial(n, p).astype(float), np.full(len(p), float(n))


def test_lgamma_matches_math():
    x = np.array([1e-3, 0.5, 1.0, 2.5, 7.0, 150.0, 1e5])
    assert np.allclose(lgamma(x), [math.lgamma(v) for v in x], rtol=0, atol=1e-9)


@pytest.mark.parametrize("det", DETECTORS)
def test_detects_drop_and_recovery_within_a_few_buckets(det):
    # 0.9 -> 0.6 at bucket 200 (an outage), back to 0.9 at 400 (recovery)
    k, n = stream(0, [0.9, 0.6, 0.9], length=600)
    res = score(run(det(), k, n), [200, 400], horizon=600, tol=10)
    assert res["detected"] == 1.0, res
    assert max(res["delays"]) <= 3, res


def test_score_pairs_delays_with_changes_and_spares_busy_alarms():
    busy = np.zeros(100, bool)
    busy[40:60] = True
    res = score(np.array([12, 45, 80]), [10, 30, 70], horizon=100, tol=5, busy=busy)
    assert res["delays"] == [2, None, None]  # 45 is too late for 30, 80 too late for 70
    assert res["false_alarms"] == 1  # 45 is busy, 80 is not


@pytest.mark.parametrize("det", DETECTORS)
def test_default_threshold_is_quiet_on_stationary_streams(det):
    alarms = sum(len(run(det(), *stream(s, [0.9], length=1000))) for s in range(5))
    assert alarms <= 1  # at most one false alarm in 5000 stationary buckets


def test_bocpd_ignores_empty_buckets():
    d = BOCPD()
    k, n = stream(1, [0.9], length=50)
    for a, b in zip(k, n, strict=True):
        d.step(a, b)
    before = d.logp.copy()
    assert not d.step(0.0, 0.0)
    assert np.array_equal(d.logp, before)
