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
    chunk = max(1, 4_000_000 // max(n, 1))  # resamples per batch, about 32 MB of indices
    for b in range(0, n_boot, chunk):
        i = rng.integers(0, n, (min(chunk, n_boot - b), n))
        num = terms[i].mean(axis=1)
        stats[b : b + len(i)] = num / den[i].mean(axis=1) if den is not None else num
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


def estimate_all(
    fb: Feedback, method: str = "bootstrap", n_boot: int = 500, seed: int = 0
) -> tuple[list[Estimate], float]:
    """Every estimator the inputs support, and the effective sample size. With the
    bootstrap, all estimators share one set of resamples (one gather), which is 7x cheaper."""
    names = ["ips", "clipped_ips"] + (
        ["dm", "dr", "switch_dr", "dr_shrinkage"] if fb.q_hat is not None else []
    )
    num, den = snips_parts(fb)
    rows = np.vstack([ESTIMATORS[n](fb) for n in names] + [num, den])  # (k + 2, n)
    k, n = len(names), rows.shape[1]
    stats = np.empty((n_boot, k + 1))
    if method == "bootstrap":
        rng = np.random.default_rng(seed)
        chunk = max(1, 2_000_000 // max(n * (k + 2), 1) * 8)
        for b in range(0, n_boot, chunk):
            i = rng.integers(0, n, (min(chunk, n_boot - b), n))
            m = rows[:, i].mean(axis=2)  # (k + 2, chunk)
            stats[b : b + i.shape[0], :k] = m[:k].T
            stats[b : b + i.shape[0], k] = m[k] / m[k + 1]
        lo, hi = np.quantile(stats, [0.025, 0.975], axis=0)
    else:
        bounds = np.array([bernstein(r) for r in rows[:k]])
        snips_ci = bootstrap(num, den, n_boot, seed=seed)
        lo, hi = np.r_[bounds[:, 0], snips_ci[0]], np.r_[bounds[:, 1], snips_ci[1]]
    values = list(rows[:k].mean(axis=1)) + [float(num.mean() / den.mean())]
    out = [
        Estimate(nm, float(v), float(a), float(b), "bootstrap" if nm == "snips" else method)
        for nm, v, a, b in zip([*names, "snips"], values, lo, hi, strict=True)
    ]
    order = ["ips", "clipped_ips", "snips", "dm", "dr", "switch_dr", "dr_shrinkage"]
    return sorted(out, key=lambda e: order.index(e.name)), ess(fb.weight)
