"""Reward model for DM and DR, and fixed target policies for OPE."""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

from paygym.ope.data import Logged

F = NDArray[np.float64]


def cell_means(d: Logged, rows: NDArray[np.int64], prior: float = 20.0) -> tuple[F, F]:
    """Success mean per (cell, gateway), shrunk toward the gateway mean by `prior`
    pseudo-attempts; the gateway means themselves shrink toward the overall mean."""
    g = d.eligible.shape[1]
    cells = int(d.cell.max()) + 1
    s, n = np.zeros((cells, g)), np.zeros((cells, g))
    np.add.at(s, (d.cell[rows], d.action[rows]), d.reward[rows])
    np.add.at(n, (d.cell[rows], d.action[rows]), 1.0)
    overall = d.reward[rows].mean() if len(rows) else 0.5
    gs, gn = s.sum(axis=0), n.sum(axis=0)
    g_mean = (gs + prior * overall) / (gn + prior)
    return (s + prior * g_mean) / (n + prior), g_mean


def fit_q(d: Logged, folds: int = 2, seed: int = 0, prior: float = 20.0) -> F:
    """Cross-fitted predictions q_hat (n, G): each row is predicted by a model fitted
    without its fold, so DR's correction term is not fitted to its own noise."""
    rng = np.random.default_rng(seed)
    fold = rng.integers(0, folds, len(d))
    q = np.empty(d.eligible.shape)
    for k in range(folds):
        test = np.flatnonzero(fold == k)
        table, _ = cell_means(d, np.flatnonzero(fold != k), prior)
        q[test] = table[d.cell[test]]
    return q


def target_probs(spec: dict[str, Any], eligible: NDArray[np.bool_]) -> F:
    """pi_e(. | x) for a fixed target policy, restricted to eligible gateways.

    Specs: {"type": "static", "order": [2, 0, 1]} (first eligible in order),
    {"type": "uniform"}, {"type": "weights", "weights": [...]} (renormalised over eligible),
    {"type": "mix", "eps": 0.1, "base": <spec>} (eps uniform plus 1 - eps base).
    """
    n, g = eligible.shape
    e = eligible.astype(np.float64)
    kind = spec["type"]
    if kind == "uniform":
        return e / e.sum(axis=1, keepdims=True)
    if kind == "weights":
        w = e * np.asarray(spec["weights"], dtype=np.float64)[None, :g]
        if (w.sum(axis=1) <= 0).any():
            raise ValueError("weights give zero mass to every eligible gateway for some rows")
        return w / w.sum(axis=1, keepdims=True)
    if kind == "static":
        order = list(spec.get("order", range(g)))
        ranked = eligible[:, order]
        pick = np.asarray(order, dtype=np.int64)[ranked.argmax(axis=1)]
        p = np.zeros((n, g))
        p[np.arange(n), pick] = 1.0
        return p
    if kind == "mix":
        eps = float(spec["eps"])
        return eps * e / e.sum(axis=1, keepdims=True) + (1 - eps) * target_probs(
            spec["base"], eligible
        )
    raise ValueError(f"unknown target policy type {kind!r}")
