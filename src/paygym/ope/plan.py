"""Identifiability diagnosis and exploration planning for logs a target cannot be scored on
(D-27a). Most production routers are greedy, so their logs carry no usable propensities.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

from paygym.ope.data import Logged
from paygym.ope.models import cell_means, target_probs

F = NDArray[np.float64]
Z = 1.959964


def is_deterministic(d: Logged) -> bool:
    """No row has a logging propensity strictly between 0 and 1."""
    p = d.pscore[np.isfinite(d.pscore)]
    return len(p) == 0 or bool(((p <= 0) | (p >= 1 - 1e-12)).all())


def diagnose(d: Logged, target: dict[str, Any]) -> dict[str, Any]:
    """Cells (issuer x method) where the target puts mass on gateways never logged there.

    A target's value is identifiable from the log only where every gateway it may choose
    was actually tried in that cell (positivity). The rest needs a model or exploration.
    """
    g = d.eligible.shape[1]
    cells = int(d.cell.max()) + 1
    tried = np.zeros((cells, g), bool)
    tried[d.cell, d.action] = True
    pe = target_probs(target, d.eligible)
    untried_mass = (pe * ~tried[d.cell]).sum(axis=1)  # per row
    bad_rows = untried_mass > 1e-12
    per_cell: dict[int, float] = {}
    for c in np.unique(d.cell[bad_rows]):
        per_cell[int(c)] = float((d.cell == c).mean())
    m = int(d.method.max()) + 1
    return {
        "rows": len(d),
        "deterministic": is_deterministic(d),
        "identifiable_share": float(1 - bad_rows.mean()),
        "unidentifiable_cells": [
            {"issuer": c // m, "method": c % m, "traffic_share": s}
            for c, s in sorted(per_cell.items(), key=lambda x: -x[1])
        ],
        "cells_with_one_gateway": int((tried.sum(axis=1) == 1).sum()),
    }


def unsupported_mass(d: Logged, target: dict[str, Any]) -> float | None:
    """Mean target probability on gateways the logger could not have chosen at that moment
    (logging probability exactly zero). Importance weighting misses this share of the value,
    so IPS is biased by up to that much. Exact from propensity vectors, or from a deterministic
    log (every other gateway had probability zero); None otherwise. The per-cell check in
    `diagnose` overstates support for learning routers: a greedy log was 99% identifiable by
    cell but 75 to 81% unsupported per decision (docs/results/greedy_router.md)."""
    zero = d.pvec <= 0 if d.pvec is not None else None
    if zero is None and is_deterministic(d):
        zero = np.ones_like(d.eligible)
        zero[np.arange(len(d)), d.action] = False
    if zero is None:
        return None
    return float((target_probs(target, d.eligible) * zero).sum(axis=1).mean())


def _q_all(d: Logged, gap: float) -> F:
    """q for every (row, gateway). Pairs never tried in a cell cannot be learned from the
    log, so they are assumed `gap` below the gateway the router chose (an assumption the
    CLI prints, since a greedy log says nothing about the alternatives)."""
    table, _ = cell_means(d, np.arange(len(d)))
    q = table[d.cell]
    cells, g = table.shape
    tried = np.zeros((cells, g), bool)
    tried[d.cell, d.action] = True
    chosen = q[np.arange(len(d)), d.action][:, None]
    return np.where(tried[d.cell], q, np.clip(chosen - gap, 0.0, 1.0))


def _q_time(d: Logged, gap: float, bin_s: float = 300.0, prior: float = 20.0) -> F:
    """q from reward ~ level(cell, time bin) + offset(cell, gateway), fitted by backfitting.
    Gateway contrasts then compare gateways at the same times. Plain cell means do not: a
    greedy log tries the alternatives only early, so a shock after that (an issuer outage)
    lands on the chosen gateway alone and flips the sign of the exploration cost (D-27h).
    Untried pairs get the chosen gateway's value minus `gap`, as in `_q_all`."""
    cells, g = int(d.cell.max()) + 1, d.eligible.shape[1]
    b = ((d.ts - d.ts.min()) // bin_s).astype(np.int64)
    cb = d.cell * (int(b.max()) + 1) + b
    n_cb = np.bincount(cb)
    n_cg = np.zeros((cells, g))
    np.add.at(n_cg, (d.cell, d.action), 1.0)
    off, lvl = np.zeros((cells, g)), np.zeros(len(n_cb))
    for _ in range(30):
        lvl = np.bincount(cb, d.reward - off[d.cell, d.action]) / np.maximum(n_cb, 1)
        s = np.zeros((cells, g))
        np.add.at(s, (d.cell, d.action), d.reward - lvl[cb])
        cell_mean = s.sum(axis=1, keepdims=True) / np.maximum(n_cg.sum(axis=1, keepdims=True), 1)
        off = (s + prior * cell_mean) / (n_cg + prior)
        off -= off.mean(axis=1, keepdims=True)
    q = np.clip(off[d.cell] + lvl[cb][:, None], 0.0, 1.0)
    chosen = q[np.arange(len(d)), d.action][:, None]
    return np.where(n_cg[d.cell] > 0, q, np.clip(chosen - gap, 0.0, 1.0))


def plan(
    d: Logged,
    target: dict[str, Any],
    ci_width: float,
    eps_grid: tuple[float, ...] = (0.01, 0.02, 0.05, 0.1, 0.2),
    gap: float = 0.01,
) -> list[dict[str, float]]:
    """For each exploration rate eps (log (1 - eps) greedy + eps uniform over eligible), the
    rows and days needed for a 95% DR interval of full width `ci_width`, and the success
    rate the exploration costs (from `_q_time`; instantaneous, so it ignores that exploring
    also helps the router notice changes). Assumes the reward model is right, and that
    gateways the log never tried are `gap` worse than the chosen one (predicted, not exact).
    """
    q = _q_all(d, gap)
    q_t = _q_time(d, gap)
    e = d.eligible.astype(np.float64)
    k = e.sum(axis=1, keepdims=True)
    greedy = np.zeros_like(q)
    greedy[np.arange(len(d)), d.action] = 1.0  # what the router chose
    pe = target_probs(target, d.eligible)
    v_row = (pe * q).sum(axis=1)
    span_days = max((d.ts.max() - d.ts.min()) / 86400, 1e-9)
    rows_per_day = len(d) / span_days
    out = []
    for eps in eps_grid:
        pb = (1 - eps) * greedy + eps * e / k
        with np.errstate(divide="ignore", invalid="ignore"):
            var_ips = np.where(pe > 0, pe**2 / pb * q * (1 - q), 0.0).sum(axis=1)
        sigma2 = float(var_ips.mean() + v_row.var())
        n = (2 * Z) ** 2 * sigma2 / ci_width**2
        cost = eps * float(((greedy - e / k) * q_t).sum(axis=1).mean())
        out.append({
            "eps": eps, "rows_needed": n, "days_needed": n / rows_per_day,
            "sr_cost_pp": cost * 100, "predicted_sd_per_row": sigma2**0.5,
        })  # fmt: skip
    return out


def predicted_width(
    d: Logged, target: dict[str, Any], eps: float, n: int, gap: float = 0.01
) -> float:
    """Predicted full 95% CI width of DR after n rows logged with exploration eps."""
    p = plan(d, target, 1.0, (eps,), gap)[0]
    return 2 * Z * p["predicted_sd_per_row"] / n**0.5
