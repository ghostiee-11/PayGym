"""Per-run metrics (docs/design.md section 9). Aggregation over seeds is in evaluate.py.

Regret compares expected successes of first attempts, which are identical across policies
under common random numbers; retries depend on the policy and are covered by the order SR.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

from paygym.core.types import USER_CAUSED
from paygym.env.engine import RunResult
from paygym.env.outcomes import gateway_logit, timeout_prob
from paygym.env.regimes import HEALTHY
from paygym.policies.bandits import cell_of

F = NDArray[np.float64]
DEGRADED_LOGIT = -1.0  # a gateway this far below its base counts as degraded


def first_attempt_curve(r: RunResult) -> F:
    """Expected first-attempt successes per bucket."""
    first = r.log["attempt_no"] == 1
    return np.bincount(
        r.log["bucket"][first], r.gt["gt_p_success"][first], minlength=r.world.n_buckets
    )


def degraded_buckets(r: RunResult) -> NDArray[np.bool_]:
    p = r.paths
    return ((p.gw_state != HEALTHY) | (p.gw_offset <= DEGRADED_LOGIT)).any(axis=1)


def static_best(r: RunResult, rows: int = 1_000_000) -> float:
    """Expected first-attempt successes of the best fixed gateway per (issuer x method) cell,
    in hindsight and without the capacity penalty, so it is optimistic under load."""
    w, p, log = r.world, r.paths, r.log
    first = np.flatnonzero(log["attempt_no"] == 1)
    pt = timeout_prob(w)
    cells = cell_of(log["issuer"][first], log["method"][first])
    n_cells = int(cells.max()) + 1
    tot = np.zeros((n_cells, w.n_gateways))
    best_each = np.zeros(n_cells)
    for lo in range(0, len(first), rows):
        i = first[lo : lo + rows]
        b, iss, m = log["bucket"][i], log["issuer"][i], log["method"][i]
        q = gateway_logit(w, p.season[b], p.gw_offset[b], iss, m, log["amount"][i])
        with np.errstate(over="ignore"):
            route = 1.0 / (1.0 + np.exp(-q))
        keep = (1 - w.p_user[iss, m]) * (1 - p.issuer_fail[b, iss]) * (1 - p.network_fail[b, m])
        v = keep[:, None] * route * (1 - pt[:, m].T * (1 - w.pi_late))
        v = np.where(log["eligible_mask"][i], v, -np.inf) if "eligible_mask" in log else v
        c = cells[lo : lo + rows]
        np.add.at(tot, c, v)
        np.add.at(best_each, c, np.where(np.isfinite(v), v, -np.inf).max(axis=1))
    per_cell = tot.max(axis=1)
    return float(np.where(np.isfinite(per_cell), per_cell, best_each).sum())


def summarize(r: RunResult, oracle_curve: F) -> dict[str, Any]:
    log, w = r.log, r.world
    first = log["attempt_no"] == 1
    ok = log["outcome"].astype(bool)
    user = np.isin(log["failure_code"], [int(c) for c in USER_CAUSED])
    order_ok = np.bincount(log["order_id"], ok) > 0
    orders = np.bincount(log["order_id"]) > 0
    curve = first_attempt_curve(r)
    regret_b = oracle_curve - curve
    deg = degraded_buckets(r)
    in_deg = deg[log["bucket"]] & ~user
    n_first = int(first.sum())
    per_s = round(1.0 / w.bucket_s)
    minute = (log["ts"] // 60).astype(np.int64)
    counts = np.zeros((int(minute.max()) + 1, w.n_gateways))
    np.add.at(counts, (minute, log["action"]), 1.0)
    shares = counts[counts.sum(axis=1) > 0]
    shares /= shares.sum(axis=1, keepdims=True)
    return {
        "sr_attempt": float(ok.mean()),
        "sr_order": float(order_ok[orders].mean()),
        "sr_excl_user": float(ok[~user].mean()),
        "sr_degraded": float(ok[in_deg].mean()) if in_deg.any() else float("nan"),
        "expected_first": float(curve.sum() / n_first),
        "regret_pp": float(regret_b.sum() / n_first * 100),
        "regret_static_pp": float((static_best(r) - curve.sum()) / n_first * 100),
        "exploration_cost_pp": float(regret_b[~deg].sum() / n_first * 100),
        "fee_value": float((log["amount"] - log["fee"])[ok].sum()),
        "hhi": float((shares**2).sum(axis=1).mean()),
        "latency_p99_ms": float(np.quantile(log["latency_ms"], 0.99)),
        "attempts": len(ok),
        # cumulative regret in expected successes, one point per second
        "regret_curve": np.cumsum(regret_b)[per_s - 1 :: per_s],
    }
