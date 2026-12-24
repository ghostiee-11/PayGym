"""Solve scenario parameters that reproduce published incident shapes (D-13m).

The target metric is first-attempt success rate excluding user-caused failures, for
static routing (every order on one gateway), below capacity. It is computed in
expectation over a large order sample, so solved values are smooth in the inputs.
"""

from __future__ import annotations

import numpy as np

from paygym.env.outcomes import draw_orders, gateway_logit, timeout_prob
from paygym.env.world import World


def static_sr_excl_user(world: World, gateway: int, offset: float, n: int = 400_000) -> float:
    o = draw_orders(world, 0, n, np.random.default_rng(0))
    q = gateway_logit(world, 0.0, np.zeros(world.n_gateways), o.issuer, o.method, o.amount)
    p = 1 / (1 + np.exp(-(q[:, gateway] + offset)))
    keep = 1 - world.p_user[o.issuer, o.method]
    pt = timeout_prob(world)[gateway, o.method]
    s = keep * (1 - world.issuer_fail_base[o.issuer]) * p * (1 - pt * (1 - world.pi_late))
    return float(s.sum() / keep.sum())


def bisect(f, target: float, lo: float, hi: float, tol: float = 1e-6) -> float:
    """Root of f(x) = target for f increasing on [lo, hi]."""
    if not f(lo) <= target <= f(hi):
        raise ValueError(f"target {target} outside [{f(lo)}, {f(hi)}]")
    while hi - lo > tol:
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if f(mid) < target else (lo, mid)
    return (lo + hi) / 2


def solve_ipl(cfg: dict, levels: tuple[float, float, float] = (0.985, 0.95, 0.92)) -> dict:
    """G0 base SR for the baseline level, then G0 offsets for the two degraded levels."""
    cfg = {**cfg, "events": []}

    def world_with(b0: float) -> World:
        gw = {**cfg["gateways"], "base_sr": [b0, *cfg["gateways"]["base_sr"][1:]]}
        return World.from_config({**cfg, "gateways": gw})

    b0 = bisect(lambda b: static_sr_excl_user(world_with(b), 0, 0.0), levels[0], 0.9, 0.99999)
    w = world_with(b0)
    d = [bisect(lambda x: static_sr_excl_user(w, 0, x), lv, -10.0, 0.0) for lv in levels[1:]]
    return {"base_sr_0": round(b0, 6), "offset_95": round(d[0], 6), "offset_92": round(d[1], 6)}
