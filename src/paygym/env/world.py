"""Static world parameters and per-run world paths (docs/design.md sections 1 and 2).

A scenario fixes the world through its own `world_seed`, so a versioned scenario always
describes the same gateways and issuers. The run seed only changes the stochastic paths.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray

from paygym.env.regimes import ctmc_path, ou_path, regime_offsets

F = NDArray[np.float64]
METHODS = ("card", "upi_intent", "upi_collect", "netbanking", "wallet")
UPI_METHODS = (1, 2)
STATES = {"healthy": 0, "degraded": 1, "down": 2}


def _logit(p: Any) -> F:
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-9, 1 - 1e-9)
    return np.log(p / (1 - p))


def _vec(x: Any, n: int) -> F:
    a = np.asarray(x, dtype=np.float64)
    out = np.full(n, float(a)) if a.ndim == 0 else a.astype(np.float64)
    if out.shape != (n,):
        raise ValueError(f"expected {n} values, got {out.shape[0]}")
    return out


def _weights(x: Any, n: int) -> F:
    w = _vec(x, n)
    return w / w.sum()


@dataclass
class World:
    """Everything that is fixed for a scenario version."""

    n_gateways: int
    n_issuers: int
    horizon_s: float
    bucket_s: float
    # Logit components (section 2).
    b_g: F
    b_issuer: F
    b_method: F
    b_int: F  # (G, I)
    amount_edges: F  # upper edges of amount buckets, last is +inf
    amount_effect: F
    season_coef: F  # a1, b1, a2, b2 for hour-of-day Fourier terms
    start_hour: float
    # Gateway regimes and drift.
    gw_rates: F  # (3, 3) per second
    gw_hold_sigma: F  # (3,) lognormal holding-time sigma per regime state, 0 = exponential
    degraded_offset: F  # (G,)
    drift_theta: float
    drift_sigma: float
    # Issuer failures (D-13b) and user failures (NPCI BD).
    p_user: F  # (I, M)
    issuer_fail_base: F  # (I,)
    issuer_rates: F  # (2,) up->down, down->up per second
    issuer_fail_down: float
    # Capacity coupling (D-07a).
    capacity_tps: F  # (G,)
    kappa: float
    load_window_s: float
    # Fees, latency, delay, retries.
    fee_pct: F  # (G, M)
    fee_fixed: F  # (G, M)
    lat_median_ms: F  # (G,)
    lat_sigma: float
    timeout_s: F  # (M,)
    pi_late: float
    pending_prob: F  # (M,)
    pending_median_s: float
    pending_sigma: float
    retry_prob: float
    retry_median_s: float
    failover: bool
    max_attempts: int
    eligible: NDArray[np.bool_]  # (G, I, M)
    # Traffic.
    base_tps: float
    surge: F  # (k, 2) points (t, multiplier), linear in between
    issuer_weights: F
    method_weights: F
    amount_median: float
    amount_sigma: float
    events: list[dict[str, Any]] = field(default_factory=list)

    @property
    def n_buckets(self) -> int:
        return int(round(self.horizon_s / self.bucket_s))

    @property
    def n_methods(self) -> int:
        return len(METHODS)

    @classmethod
    def from_config(cls, cfg: dict[str, Any]) -> World:
        rng = np.random.default_rng(int(cfg["world_seed"]))
        gw, iss, m = cfg["gateways"], cfg["issuers"], cfg.get("methods", {})
        n_g, n_i, n_m = int(gw["n"]), int(iss["n"]), len(METHODS)

        b_g = _logit(_vec(gw["base_sr"], n_g))
        b_int = rng.normal(0.0, float(cfg.get("interaction_sd", 0.0)), (n_g, n_i))

        bd = _vec(iss.get("bd", 0.08), n_i)
        p_user = np.empty((n_i, n_m))
        p_user[:] = _vec(m.get("user_fail", [0.05, 0.0, 0.0, 0.08, 0.03]), n_m)
        p_user[:, UPI_METHODS] = bd[:, None]
        td = _vec(iss.get("td", 0.002), n_i)
        issuer_fail_base = td / np.maximum(1.0 - bd, 1e-9)

        rates = gw.get("regime_rates", {})
        q = np.zeros((3, 3))
        for key, val in rates.items():
            a, b = key.split("_to_")
            q[STATES[a], STATES[b]] = float(val)

        lat = gw.get("latency", {})
        fees = gw.get("fees", {})
        traffic, delay, retry = cfg["traffic"], cfg.get("delay", {}), cfg.get("retry", {})
        amount = cfg.get("amount", {})
        edges = list(amount.get("edges", []))
        elig = np.ones((n_g, n_i, n_m), dtype=bool)
        for rule in cfg.get("ineligible", []):
            elig[
                rule.get("gateway", slice(None)),
                rule.get("issuer", slice(None)),
                rule.get("method", slice(None)),
            ] = False

        return cls(
            n_gateways=n_g,
            n_issuers=n_i,
            horizon_s=float(cfg["horizon_s"]),
            bucket_s=float(cfg.get("bucket_s", 0.1)),
            b_g=b_g,
            b_issuer=_vec(iss.get("logit_offset", 0.0), n_i),
            b_method=_vec(m.get("logit_offset", 0.0), n_m),
            b_int=b_int,
            amount_edges=np.append(np.asarray(edges, dtype=np.float64), np.inf),
            amount_effect=_vec(amount.get("effect", [0.0] * (len(edges) + 1)), len(edges) + 1),
            season_coef=_vec(cfg.get("seasonality", [0, 0, 0, 0]), 4),
            start_hour=float(cfg.get("start_hour", 19.0)),
            gw_rates=q,
            gw_hold_sigma=_vec(gw.get("regime_hold_sigma", 0.0), 3),
            degraded_offset=_vec(gw.get("degraded_offset", -1.5), n_g),
            drift_theta=float(gw.get("drift", {}).get("theta", 1e-3)),
            drift_sigma=float(gw.get("drift", {}).get("sigma", 0.0)),
            p_user=p_user,
            issuer_fail_base=issuer_fail_base,
            issuer_rates=_vec(iss.get("regime_rates", [0.0, 0.0]), 2),
            issuer_fail_down=float(iss.get("fail_when_down", 0.95)),
            capacity_tps=_vec(gw.get("capacity_tps", np.inf), n_g),
            kappa=float(gw.get("kappa", 1.0)),
            load_window_s=float(gw.get("load_window_s", 1.0)),
            fee_pct=np.broadcast_to(_vec(fees.get("pct", 0.02), n_g)[:, None], (n_g, n_m)).copy(),
            fee_fixed=np.broadcast_to(
                _vec(fees.get("fixed", 0.0), n_g)[:, None], (n_g, n_m)
            ).copy(),
            lat_median_ms=_vec(lat.get("median_ms", 800.0), n_g),
            lat_sigma=float(lat.get("sigma", 0.6)),
            timeout_s=_vec(delay.get("timeout_s", [30, 120, 120, 60, 30]), n_m),
            pi_late=float(delay.get("pi_late", 0.3)),
            pending_prob=_vec(delay.get("pending_prob", [0, 0.02, 0.02, 0, 0]), n_m),
            pending_median_s=float(delay.get("pending_median_s", 60.0)),
            pending_sigma=float(delay.get("pending_sigma", 1.0)),
            retry_prob=float(retry.get("prob", 0.5)),
            retry_median_s=float(retry.get("median_s", 8.0)),
            failover=bool(retry.get("failover", True)),
            max_attempts=int(retry.get("max_attempts", 3)),
            eligible=elig,
            base_tps=float(traffic["base_tps"]),
            surge=np.asarray(traffic.get("surge", [[0, 1.0]]), dtype=np.float64).reshape(-1, 2),
            issuer_weights=_weights(iss.get("weights", 1.0), n_i),
            method_weights=_weights(m.get("weights", [0.15, 0.6, 0.2, 0.03, 0.02]), n_m),
            amount_median=float(amount.get("median", 500.0)),
            amount_sigma=float(amount.get("sigma", 1.0)),
            events=list(cfg.get("events", [])),
        )


@dataclass
class Paths:
    """Per-bucket world state for one run. Independent of the policy (D-10a)."""

    gw_state: NDArray[np.int8]  # (T, G)
    gw_offset: F  # (T, G): regime offset + drift + scripted offsets
    issuer_fail: F  # (T, I)
    season: F  # (T,)
    network_fail: F  # (T, M): network-wide technical failure per method, e.g. UPI switch


def _bucket(world: World, t: float) -> int:
    return int(np.clip(round(t / world.bucket_s), 0, world.n_buckets))


def _ramp(world: World, points: list[list[float]]) -> tuple[int, int, F]:
    pts = np.asarray(points, dtype=np.float64)
    lo, hi = _bucket(world, pts[0, 0]), _bucket(world, pts[-1, 0])
    t = (np.arange(lo, hi) + 0.5) * world.bucket_s
    return lo, hi, np.interp(t, pts[:, 0], pts[:, 1])


def sample_paths(world: World, streams: dict[str, np.random.Generator]) -> Paths:
    t_n, g_n, i_n = world.n_buckets, world.n_gateways, world.n_issuers
    gw_state = np.stack(
        [
            ctmc_path(
                world.gw_rates, t_n, world.bucket_s, streams["regimes"], 0, world.gw_hold_sigma
            )
            for _ in range(g_n)
        ],
        axis=1,
    )
    up_down, down_up = world.issuer_rates
    iq = np.array([[0.0, up_down, 0.0], [down_up, 0.0, 0.0], [0.0, 0.0, 0.0]])
    iss_state = np.stack(
        [ctmc_path(iq, t_n, world.bucket_s, streams["issuer_regimes"]) for _ in range(i_n)],
        axis=1,
    )
    scripted = np.zeros((t_n, g_n))
    network = np.zeros((t_n, world.n_methods))
    for ev in world.events:
        if ev["kind"] == "gateway_state":
            lo, hi = _bucket(world, ev["start"]), _bucket(world, ev["end"])
            gw_state[lo:hi, ev["gateway"]] = STATES[ev["state"]]
        elif ev["kind"] == "gateway_offset":
            lo, hi, vals = _ramp(world, ev["points"])
            scripted[lo:hi, ev["gateway"]] += vals
        elif ev["kind"] == "issuer_state":
            lo, hi = _bucket(world, ev["start"]), _bucket(world, ev["end"])
            iss_state[lo:hi, ev["issuer"]] = 1 if ev["state"] == "down" else 0
        elif ev["kind"] == "network_fail":
            lo, hi, vals = _ramp(world, ev["points"])
            for m in ev["methods"]:
                network[lo:hi, m] = vals
    drift = ou_path(
        world.drift_theta, world.drift_sigma, t_n, g_n, world.bucket_s, streams["drift"]
    )
    gw_offset = regime_offsets(gw_state, world.degraded_offset) + drift + scripted
    issuer_fail = np.where(iss_state == 1, world.issuer_fail_down, world.issuer_fail_base[None, :])
    hours = world.start_hour + np.arange(t_n) * world.bucket_s / 3600.0
    w = 2 * np.pi * hours / 24.0
    a1, b1, a2, b2 = world.season_coef
    season = a1 * np.sin(w) + b1 * np.cos(w) + a2 * np.sin(2 * w) + b2 * np.cos(2 * w)
    return Paths(gw_state, gw_offset, issuer_fail, season, network)
