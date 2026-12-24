import numpy as np

from paygym.env.regimes import DEGRADED, DOWN, HEALTHY, ctmc_path, ou_path, regime_offsets


def test_ctmc_time_in_state_matches_stationary_law():
    # healthy -> degraded at 1/100 s, degraded -> healthy at 1/20 s: stationary 5/6 healthy.
    rates = np.array([[0, 0.01, 0], [0.05, 0, 0], [0, 0, 0]])
    path = ctmc_path(rates, n_buckets=2_000_000, bucket_s=0.1, rng=np.random.default_rng(0))
    assert abs((path == HEALTHY).mean() - 5 / 6) < 0.01
    assert not (path == DOWN).any()


def test_ctmc_absorbing_state_stays():
    path = ctmc_path(np.zeros((3, 3)), 1000, 0.1, np.random.default_rng(1), x0=DEGRADED)
    assert (path == DEGRADED).all()


def test_ou_stationary_variance():
    x = ou_path(
        theta=0.01,
        sigma=0.02,
        n_buckets=200_000,
        n_series=50,
        bucket_s=1.0,
        rng=np.random.default_rng(2),
    )
    assert abs(x.var() / (0.02**2 / (2 * 0.01)) - 1) < 0.05


def test_regime_offsets_down_is_minus_inf():
    s = np.array([[HEALTHY, DEGRADED, DOWN]], dtype=np.int8)
    off = regime_offsets(s, np.array([-1.0, -2.0, -3.0]))
    assert off[0, 0] == 0 and off[0, 1] == -2.0 and off[0, 2] == -np.inf


def test_lognormal_holding_keeps_mean_and_stationary_law():
    # Same rates as above, degraded holding lognormal sigma 1.8: mean 20 s, median 20*e^-1.62.
    rates = np.array([[0, 0.01, 0], [0.05, 0, 0], [0, 0, 0]])
    sig = np.array([0.0, 1.8, 0.0])
    path = ctmc_path(rates, 10_000_000, 0.1, np.random.default_rng(2), hold_sigma=sig)
    assert abs((path == HEALTHY).mean() - 5 / 6) < 0.02
    edges = np.flatnonzero(np.diff(np.r_[0, (path == DEGRADED).astype(np.int8), 0]))
    runs = (edges[1::2] - edges[::2]) * 0.1
    assert abs(runs.mean() - 20) < 3
    assert 3 < np.median(runs) < 5.5
