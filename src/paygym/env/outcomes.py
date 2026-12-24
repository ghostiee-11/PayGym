"""Traffic, per-order random blocks, and attempt outcomes (docs/design.md sections 3 to 5)."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from paygym.core.types import FailureCode
from paygym.env.world import World

F = NDArray[np.float64]
I64 = NDArray[np.int64]

# Uniform columns of one attempt's block.
U_USER, U_USERCODE, U_ISSUER, U_ROUTE, U_LATE, U_PEND, U_RETRY = range(7)
N_U = 7
# Standard normal columns of one attempt's block.
Z_LAT, Z_PEND, Z_RETRY = range(3)
N_Z = 3

USER_CODES = np.array(
    [
        FailureCode.INSUFFICIENT_FUNDS,
        FailureCode.USER_ABANDON,
        FailureCode.WRONG_PIN,
        FailureCode.RISK_DECLINE,
    ],
    dtype=np.int64,
)
USER_CODE_CUM = np.cumsum([0.4, 0.3, 0.2, 0.1])


@dataclass
class Orders:
    """New orders arriving in one bucket, with their random blocks for every attempt."""

    ts: F
    issuer: I64
    method: I64
    amount: F
    u: F  # (n, max_attempts, N_U)
    z: F  # (n, max_attempts, N_Z)


def arrival_counts(world: World, rng: np.random.Generator) -> I64:
    t = (np.arange(world.n_buckets) + 0.5) * world.bucket_s
    mult = np.interp(t, world.surge[:, 0], world.surge[:, 1])
    return rng.poisson(world.base_tps * mult * world.bucket_s).astype(np.int64)


def draw_orders(world: World, bucket: int, n: int, rng: np.random.Generator) -> Orders:
    a = world.max_attempts
    return Orders(
        ts=(bucket + rng.random(n)) * world.bucket_s,
        issuer=rng.choice(world.n_issuers, n, p=world.issuer_weights).astype(np.int64),
        method=rng.choice(world.n_methods, n, p=world.method_weights).astype(np.int64),
        amount=world.amount_median * np.exp(world.amount_sigma * rng.standard_normal(n)),
        u=rng.random((n, a, N_U)),
        z=rng.standard_normal((n, a, N_Z)),
    )


def capacity_factor(load_tps: F, capacity_tps: F, kappa: float) -> F:
    """k(rho): 1 up to capacity, exp(-kappa (rho - 1)) above it (D-07a)."""
    rho = load_tps / capacity_tps
    return np.where(rho <= 1.0, 1.0, np.exp(-kappa * (rho - 1.0)))


def timeout_prob(world: World) -> F:
    """P(latency > timeout) per (gateway, method) for log-normal latency, shape (G, M)."""
    x = np.log(world.timeout_s[None, :] * 1000.0 / world.lat_median_ms[:, None]) / world.lat_sigma
    return np.vectorize(lambda v: 0.5 * math.erfc(v / math.sqrt(2.0)))(x)


def gateway_logit(
    world: World, season: float | F, gw_offset: F, issuer: I64, method: I64, amount: F
) -> F:
    """Logit of the gateway-leg success for every (transaction, gateway), shape (n, G)."""
    ab = np.searchsorted(world.amount_edges, amount)
    row = world.b_issuer[issuer] + world.b_method[method] + world.amount_effect[ab] + season
    # season may be per row (n,) and gw_offset per row (n, G), for offline evaluation.
    return world.b_g[None, :] + world.b_int[:, issuer].T + row[:, None] + np.atleast_2d(gw_offset)


@dataclass
class Resolved:
    success: NDArray[np.bool_]
    code: I64
    latency_ms: F
    matured_ts: F
    p_success: F  # expected success of the chosen attempt, for regret (section 6)


def resolve(
    world: World,
    p_eff: F,
    issuer_fail: F,
    p_user: F,
    p_timeout: F,
    ts: F,
    method: I64,
    gateway: I64,
    u: F,
    z: F,
) -> Resolved:
    """Outcome of n attempts from their pre-drawn blocks (section 3)."""
    n = len(ts)
    user = u[:, U_USER] < p_user
    issuer = ~user & (u[:, U_ISSUER] < issuer_fail)
    route_ok = ~user & ~issuer & (u[:, U_ROUTE] < p_eff)

    lat = world.lat_median_ms[gateway] * np.exp(world.lat_sigma * z[:, Z_LAT])
    timeout_ms = world.timeout_s[method] * 1000.0
    timed_out = ~user & ~issuer & (lat > timeout_ms)
    late_ok = timed_out & route_ok & (u[:, U_LATE] < world.pi_late)
    success = (route_ok & ~timed_out) | late_ok

    code = np.full(n, FailureCode.GATEWAY_ERROR, dtype=np.int64)
    k = np.searchsorted(USER_CODE_CUM, u[:, U_USERCODE], side="right").clip(0, 3)
    code[user] = USER_CODES[k[user]]
    code[issuer] = FailureCode.ISSUER_DOWN
    code[timed_out & ~late_ok] = FailureCode.TIMEOUT
    code[success] = FailureCode.SUCCESS

    latency = np.minimum(lat, timeout_ms)
    pending = u[:, U_PEND] < world.pending_prob[method]
    pend_s = world.pending_median_s * np.exp(world.pending_sigma * z[:, Z_PEND])
    matured = ts + latency / 1000.0 + np.where(pending | late_ok, pend_s, 0.0)

    p_success = (1 - p_user) * (1 - issuer_fail) * p_eff * (1 - p_timeout * (1 - world.pi_late))
    return Resolved(success, code, latency, matured, p_success)
