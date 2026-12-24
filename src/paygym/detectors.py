"""Change detectors on one gateway's outcome stream: successes k and attempts n per time
bucket, in the order outcomes mature. Each detector's `step(k, n)` returns True on an alarm.
CUSUM, Page-Hinkley and SR-window restart after an alarm (a fresh reference, so a recovery
raises a second alarm); BOCPD needs no restart, it alarms when the posterior probability of a
recent change crosses the threshold upward.

    BOCPD          Adams and MacKay (2007), arXiv:0710.3742, Beta-Bernoulli, batched updates
    CUSUM          two-sided, on standardised bucket counts against a warm-up reference
    Page-Hinkley   two-sided, on bucket success rates
    SR-window      pooled success rate of the last `window` buckets against the reference
"""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import NDArray

F = NDArray[np.float64]
_HALF_LOG_2PI = 0.5 * math.log(2 * math.pi)


def lgamma(x: F) -> F:
    """log Gamma for x > 0: shift by 6, then the Stirling series (error below 1e-10)."""
    x = np.asarray(x, np.float64)
    z = x + 6.0
    shift = np.log(x * (x + 1) * (x + 2) * (x + 3) * (x + 4) * (x + 5))
    zi = 1.0 / z
    series = zi * (1 / 12 - zi**2 * (1 / 360 - zi**2 * (1 / 1260 - zi**2 / 1680)))
    return (z - 0.5) * np.log(z) - z + _HALF_LOG_2PI + series - shift


def _lbeta(a: F, b: F) -> F:
    return lgamma(a) + lgamma(b) - lgamma(a + b)


class _Restarting:
    """Shared warm-up: the first `warmup` buckets after a (re)start fix the reference rate."""

    def __init__(self, threshold: float, warmup: int = 30) -> None:
        self.h, self.warmup = threshold, warmup
        self.restart()

    def restart(self) -> None:
        self.wk = self.wn = 0.0
        self.seen = 0
        self.p0 = math.nan

    def step(self, k: float, n: float) -> bool:
        if n <= 0:
            return False
        if self.seen < self.warmup:
            self.wk, self.wn, self.seen = self.wk + k, self.wn + n, self.seen + 1
            if self.seen == self.warmup:
                self.p0 = min(max(self.wk / self.wn, 1e-3), 1 - 1e-3)
            return False
        if self.score(k, n) > self.h:
            self.restart()
            return True
        return False

    def score(self, k: float, n: float) -> float:
        raise NotImplementedError


class CUSUM(_Restarting):
    name = "cusum"

    def __init__(self, threshold: float = 8.0, drift: float = 0.5, warmup: int = 30) -> None:
        self.drift = drift
        super().__init__(threshold, warmup)

    def restart(self) -> None:
        super().restart()
        self.up = self.down = 0.0

    def score(self, k, n):
        z = (k - n * self.p0) / math.sqrt(n * self.p0 * (1 - self.p0))
        self.up = max(0.0, self.up + z - self.drift)
        self.down = max(0.0, self.down - z - self.drift)
        return max(self.up, self.down)


class PageHinkley(_Restarting):
    name = "page_hinkley"

    def __init__(self, threshold: float = 0.5, delta: float = 0.01, warmup: int = 30) -> None:
        self.delta = delta
        super().__init__(threshold, warmup)

    def restart(self) -> None:
        super().restart()
        self.t, self.mean, self.m_up, self.m_down = 0, 0.0, 0.0, 0.0
        self.min_up = self.max_down = 0.0

    def score(self, k, n):
        x = k / n
        self.t += 1
        self.mean += (x - self.mean) / self.t
        self.m_up += x - self.mean - self.delta  # rises when the rate goes up
        self.m_down += x - self.mean + self.delta  # falls when the rate goes down
        self.min_up, self.max_down = min(self.min_up, self.m_up), max(self.max_down, self.m_down)
        return max(self.m_up - self.min_up, self.max_down - self.m_down)


class SRWindowDetector(_Restarting):
    """The industry default: alarm when the recent success rate moves `threshold` away."""

    name = "sr_window"

    def __init__(self, threshold: float = 0.05, window: int = 10, warmup: int = 30) -> None:
        self.window = window
        super().__init__(threshold, warmup)

    def restart(self) -> None:
        super().restart()
        self.buf: list[tuple[float, float]] = []

    def score(self, k, n):
        self.buf = [*self.buf[-(self.window - 1) :], (k, n)]
        if len(self.buf) < self.window:
            return 0.0
        return abs(sum(b[0] for b in self.buf) / sum(b[1] for b in self.buf) - self.p0)


class BOCPD:
    """Run-length posterior with a Beta(a0, b0) prior per run and constant hazard
    1 / `expected_run` (in buckets), truncated at `max_run`. The alarm statistic is the
    posterior probability that the current run is at most `recent` buckets long."""

    name = "bocpd"

    def __init__(
        self,
        threshold: float = 0.5,
        expected_run: float = 1000.0,
        recent: int = 3,
        max_run: int = 600,
        a0: float = 1.0,
        b0: float = 1.0,
    ) -> None:
        self.h, self.recent, self.max_run = threshold, recent, max_run
        self.log_h, self.log_1mh = math.log(1 / expected_run), math.log1p(-1 / expected_run)
        self.a0, self.b0 = a0, b0
        self.logp = np.zeros(1)  # log P(run length = r), r = 0..len-1
        self.a, self.b = np.array([a0]), np.array([b0])
        self.above = True  # all mass starts on run length 0: wait for it to fall first

    def stat(self, k: float, n: float) -> float:
        if n <= 0:
            return float(np.exp(self.logp[: self.recent + 1]).sum())
        pred = _lbeta(self.a + k, self.b + n - k) - _lbeta(self.a, self.b)
        joint = self.logp + pred
        cp = np.logaddexp.reduce(joint + self.log_h)
        grow = joint + self.log_1mh
        if len(grow) >= self.max_run:  # fold the tail into the last run length
            grow[-2] = np.logaddexp(grow[-2], grow[-1])
            grow = grow[:-1]
        logp = np.r_[cp, grow]
        self.logp = logp - np.logaddexp.reduce(logp)
        self.a = np.r_[self.a0, (self.a + k)[: len(grow)]]
        self.b = np.r_[self.b0, (self.b + n - k)[: len(grow)]]
        return float(np.exp(self.logp[: self.recent + 1]).sum())

    def step(self, k: float, n: float) -> bool:
        s = self.stat(k, n)
        fire = s > self.h and not self.above
        self.above = s > self.h
        return fire


def run(det, k: F, n: F) -> NDArray[np.int64]:
    """Bucket indices where `det` alarms over the whole stream."""
    return np.flatnonzero([det.step(float(a), float(b)) for a, b in zip(k, n, strict=True)])


def score(
    alarms: NDArray[np.int64],
    changes: list[int],
    horizon: int,
    tol: int,
    busy: NDArray[np.bool_] | None = None,
) -> dict:
    """An alarm within `tol` buckets after a change detects it (the first one counts). Other
    alarms are false, except inside `busy` buckets (a degradation in progress), where a
    restarting detector re-alarming on a slow decline is redundant, not false. `delays` has
    one entry per change, in buckets, None when missed."""
    alarms = np.asarray(alarms, np.int64)
    used = np.zeros(len(alarms), bool)
    delays: list[int | None] = []
    for c in changes:
        hit = np.flatnonzero((alarms >= c) & (alarms <= c + tol) & ~used)
        if len(hit):
            used[hit[0]] = True
        delays.append(int(alarms[hit[0]] - c) if len(hit) else None)
    near = np.zeros(horizon, bool) if busy is None else busy.copy()
    for c in changes:
        near[c : c + tol + 1] = True
    false = ~used & ~near[np.minimum(alarms, horizon - 1)]
    found = [x for x in delays if x is not None]
    return {
        "delays": delays,
        "detected": len(found) / max(len(changes), 1),
        "false_alarms": int(false.sum()),
        "false_per_bucket": float(false.sum()) / horizon,
    }
