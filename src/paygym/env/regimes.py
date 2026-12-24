"""Time-varying world processes on the bucket grid (docs/design.md section 2)."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

HEALTHY, DEGRADED, DOWN = 0, 1, 2


def ctmc_path(
    rates: NDArray[np.float64],
    n_buckets: int,
    bucket_s: float,
    rng: np.random.Generator,
    x0: int = 0,
) -> NDArray[np.int8]:
    """State per bucket of a continuous-time Markov chain, sampled exactly by jump times.

    `rates[i, j]` is the rate (per second) of jumping from state i to j; the diagonal is ignored.
    The state of a bucket is the state at its start.
    """
    r = np.array(rates, dtype=np.float64)
    np.fill_diagonal(r, 0.0)
    out_rate = r.sum(axis=1)
    horizon = n_buckets * bucket_s
    path = np.empty(n_buckets, dtype=np.int8)
    t, x, filled = 0.0, x0, 0
    while filled < n_buckets:
        hold = rng.exponential(1.0 / out_rate[x]) if out_rate[x] > 0 else np.inf
        t_next = min(t + hold, horizon)
        upto = min(n_buckets, int(np.ceil(t_next / bucket_s)))
        path[filled:upto] = x
        filled = max(filled, upto)
        if t_next >= horizon:
            break
        t = t_next
        x = int(rng.choice(len(r), p=r[x] / out_rate[x]))
    return path


def ou_path(
    theta: float,
    sigma: float,
    n_buckets: int,
    n_series: int,
    bucket_s: float,
    rng: np.random.Generator,
) -> NDArray[np.float64]:
    """Ornstein-Uhlenbeck paths with exact discretisation, started from the stationary law.

    Returns shape (n_buckets, n_series).
    """
    out = np.zeros((n_buckets, n_series))
    if sigma == 0.0 or n_buckets == 0:
        return out
    a = np.exp(-theta * bucket_s)
    stat_sd = sigma / np.sqrt(2.0 * theta)
    step_sd = stat_sd * np.sqrt(1.0 - a * a)
    z = rng.standard_normal((n_buckets, n_series))
    out[0] = stat_sd * z[0]
    for k in range(1, n_buckets):
        out[k] = a * out[k - 1] + step_sd * z[k]
    return out


def regime_offsets(
    states: NDArray[np.int8], degraded_offset: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Logit offsets from states, shape (T, G). Down maps to -inf (success impossible)."""
    off = np.zeros(states.shape)
    deg = states == DEGRADED
    off[deg] = np.broadcast_to(degraded_offset, states.shape)[deg]
    off[states == DOWN] = -np.inf
    return off
