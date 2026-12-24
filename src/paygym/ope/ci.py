"""Confidence intervals for OPE estimates: percentile bootstrap and empirical Bernstein."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from paygym.ope.estimators import ESTIMATORS, F, Feedback, ess, snips_parts


@dataclass(frozen=True)
class Estimate:
    name: str
    value: float
    lo: float
    hi: float
    method: str  # "bootstrap" or "bernstein"


def bootstrap(terms: F, den: F | None = None, n_boot: int = 1000, alpha: float = 0.05,
              seed: int = 0) -> tuple[float, float]:  # fmt: skip
    """Percentile bootstrap of mean(terms), or of mean(terms) / mean(den) for ratios."""
    rng = np.random.default_rng(seed)
    n = len(terms)
    stats = np.empty(n_boot)
    for b in range(n_boot):
        i = rng.integers(0, n, n)
        stats[b] = terms[i].mean() / den[i].mean() if den is not None else terms[i].mean()
    lo, hi = np.quantile(stats, [alpha / 2, 1 - alpha / 2])
    return float(lo), float(hi)


def bernstein(terms: F, alpha: float = 0.05) -> tuple[float, float]:
    """Empirical Bernstein bound (Maurer and Pontil 2009), two-sided, for terms in a known
    range; the range is taken from the data, so this is a heuristic for unbounded weights."""
    n = len(terms)
    m = float(terms.mean())
    rng = float(terms.max() - terms.min())
    if n < 2:
        return m, m
    v = float(terms.var(ddof=1))
    log = math.log(4 / alpha)  # two-sided: alpha/2 per side
    h = math.sqrt(2 * v * log / n) + 7 * rng * log / (3 * (n - 1))
    return m - h, m + h


def estimate(fb: Feedback, name: str, method: str = "bootstrap", **kw: float) -> Estimate:
    if name == "snips":
        num, den = snips_parts(fb)
        value = float(num.mean() / den.mean())
        if method != "bootstrap":
            raise ValueError("SNIPS is a ratio; use the bootstrap")
        lo, hi = bootstrap(num, den)
        return Estimate(name, value, lo, hi, method)
    terms = ESTIMATORS[name](fb, **kw) if kw else ESTIMATORS[name](fb)
    lo, hi = bootstrap(terms) if method == "bootstrap" else bernstein(terms)
    return Estimate(name, float(terms.mean()), lo, hi, method)


def estimate_all(fb: Feedback, method: str = "bootstrap") -> tuple[list[Estimate], float]:
    """Every estimator that the inputs support, and the effective sample size."""
    names = ["ips", "clipped_ips", "snips"]
    if fb.q_hat is not None:
        names += ["dm", "dr", "switch_dr", "dr_shrinkage"]
    out = [estimate(fb, n, method if n != "snips" else "bootstrap") for n in names]
    return out, ess(fb.weight)
