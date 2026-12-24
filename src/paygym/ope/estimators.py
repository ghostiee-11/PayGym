"""Off-policy estimators of a target policy's mean reward from logged bandit feedback (D-25).

Inputs per logged row i: the action a_i, reward r_i, the logging propensity
pi_b(a_i | x_i), the target distribution pi_e(. | x_i) of shape (n, G) and, for the
model-based estimators, reward predictions q_hat(x_i, .) of shape (n, G).

Every estimator returns per-row terms whose mean is the estimate (SNIPS is a ratio and
returns weighted terms; ci.py bootstraps it as a ratio), so the CI code is shared.
Definitions follow the Open Bandit Pipeline (Saito et al. 2021) without positions.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

F = NDArray[np.float64]
I64 = NDArray[np.int64]


class ZeroPropensityError(ValueError):
    """Raised when a logged action has zero or missing logging propensity (D-27)."""


@dataclass(frozen=True)
class Feedback:
    action: I64
    reward: F
    pscore: F  # pi_b(a_i | x_i)
    target: F  # pi_e(. | x_i), (n, G)
    q_hat: F | None = None  # (n, G)

    def __post_init__(self) -> None:
        n = len(self.action)
        if not (len(self.reward) == len(self.pscore) == self.target.shape[0] == n):
            raise ValueError("action, reward, pscore and target must have the same length")
        bad = ~np.isfinite(self.pscore) | (self.pscore <= 0)
        if bad.any():
            raise ZeroPropensityError(
                f"{int(bad.sum())} of {n} rows have a logging propensity that is zero, "
                "negative or missing. Importance weighting cannot use them. Run "
                "`paygym ope --diagnose` to see which cells are identifiable, use the "
                "model-only (DM) estimate, or log randomised exploration "
                "(`paygym ope plan`)."
            )
        if (self.pscore > 1 + 1e-9).any():
            raise ValueError("logging propensities must be at most 1")

    @property
    def weight(self) -> F:
        """Importance weight pi_e(a_i | x_i) / pi_b(a_i | x_i)."""
        return self.target[np.arange(len(self.action)), self.action] / self.pscore

    def need_q(self) -> F:
        if self.q_hat is None:
            raise ValueError("this estimator needs reward predictions q_hat")
        return self.q_hat


def ess(w: F) -> float:
    """Kish effective sample size of importance weights."""
    return float(w.sum() ** 2 / (w @ w)) if (w @ w) > 0 else 0.0


def tune(fb: Feedback, family: Callable[[float], F], unbiased: F) -> float:
    """Threshold minimising estimated MSE: a 95% upper bound on the bias against the unbiased
    estimator, squared, plus the variance of the mean (Su et al. 2020; OBP's bias upper bound).
    The plain plug-in bias is noisy and picked thresholds that leaned on a biased reward model,
    so CIs under-covered. Candidates are quantiles of the positive weights plus infinity,
    which gives back the unbiased estimator, so it is always available. A fixed percentile
    failed when under 1% of the weights carried a large share of the value (D-27e).
    """
    pos = fb.weight[fb.weight > 0]
    if not len(pos):
        return 1.0
    n = len(unbiased)

    def mse(c: float) -> float:
        t = family(c)
        diff = t - unbiased
        bias = abs(diff.mean()) + 1.96 * diff.std() / n**0.5
        return float(bias**2 + t.var() / n)

    grid = np.unique(np.quantile(pos, np.linspace(0.5, 1.0, 21))).tolist()
    return min([*grid, np.inf], key=mse)  # inf: the unbiased estimator itself


def ips(fb: Feedback) -> F:
    return fb.weight * fb.reward


def clipped_ips(fb: Feedback, clip: float | None = None) -> F:
    def f(c: float) -> F:
        return np.minimum(fb.weight, c) * fb.reward

    return f(clip or tune(fb, f, ips(fb)))


def snips_parts(fb: Feedback) -> tuple[F, F]:
    """Numerator and denominator terms; the estimate is mean(num) / mean(den)."""
    w = fb.weight
    return w * fb.reward, w


def dm(fb: Feedback) -> F:
    return (fb.target * fb.need_q()).sum(axis=1)


def _residual(fb: Feedback) -> F:
    q = fb.need_q()
    return fb.reward - q[np.arange(len(fb.action)), fb.action]


def dr(fb: Feedback) -> F:
    return dm(fb) + fb.weight * _residual(fb)


def switch_dr(fb: Feedback, tau: float | None = None) -> F:
    """Wang, Agarwal and Dudik (2017): the DR correction only where the weight is at most tau."""
    w, base, res = fb.weight, dm(fb), _residual(fb)

    def f(t: float) -> F:
        return base + np.where(w <= t, w, 0.0) * res

    return f(tau or tune(fb, f, base + w * res))


def dr_shrinkage(fb: Feedback, lam: float | None = None) -> F:
    """Su et al. (2020), DR with optimistic shrinkage: w becomes lam w / (w^2 + lam)."""
    w, base, res = fb.weight, dm(fb), _residual(fb)

    def f(c: float) -> F:  # c is on the weight scale; lam = c^2
        return base + w / (1 + (w / c) ** 2) * res  # = lam w / (w^2 + lam); c = inf is DR

    return f(lam**0.5 if lam else tune(fb, f, base + w * res))


ESTIMATORS = {
    "ips": ips,
    "clipped_ips": clipped_ips,
    "dm": dm,
    "dr": dr,
    "switch_dr": switch_dr,
    "dr_shrinkage": dr_shrinkage,
}  # plus "snips", a ratio, handled in ci.estimate
