"""The Rust router's HTTP API served by FastAPI over the simulator's own Python policies
(D-37a): the same-hardware comparison for the load test, and a fallback.

Each request becomes a ContextBatch or FeedbackBatch, so the policies are the ones that
passed the parity test, unchanged. Handlers are async: they all run on the event loop's
one thread, so policy state needs no lock. One process; more workers would split state.

    uv run --extra serve python router-py/app.py --policy d_ts --gateways 5 --port 8081
"""

import argparse
import math
from collections import deque

import numpy as np
import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from paygym.core.types import ContextBatch, FeedbackBatch
from paygym.env.world import METHODS
from paygym.policies.bandits import DiscountedTS, SlidingWindowUCB
from paygym.policies.sr_window import SRWindow


class RouteReq(BaseModel):
    ts: float
    issuer: int
    method: int
    eligible: list[bool] | None = None


class Feedback(BaseModel):
    txn_id: str
    ts: float
    issuer: int
    method: int
    gateway: int
    success: bool


def make_app(
    policy: str, gateways: int, issuers: int, seed: int = 0, tick_s: float = 0.1, **params
) -> FastAPI:
    cls = {"sr_window": SRWindow, "d_ts": DiscountedTS, "sw_ucb": SlidingWindowUCB}[policy]
    pol = cls(**params)
    pol.reset(np.random.SeedSequence(seed), gateways)
    seen: set[str] = set()
    order: deque[str] = deque()
    cap = 100_000  # txn ids remembered, as in Rust
    draws: dict[tuple[int, bytes], tuple[int, np.ndarray, list[float]]] = {}
    app = FastAPI()

    def shared_draws(r: RouteReq, el: np.ndarray) -> dict:
        """D-TS draws shared by a cell's requests within one tick, as in Rust (D-37b)."""
        assert isinstance(pol, DiscountedTS)
        cell = r.issuer * len(METHODS) + r.method
        pol._grow(cell + 1)
        pol._decay(r.ts)
        key, tick = (cell, el.tobytes()), math.floor(r.ts / tick_s)
        hit = draws.get(key)
        if hit is None or hit[0] != tick:
            a, b = pol._ab(np.array([cell]))
            win = np.where(el, pol._draw(a, b)[:, 0, :], -np.inf).argmax(axis=1)
            hit = (tick, win, (np.bincount(win, minlength=gateways) / pol.draws).tolist())
            if len(draws) > 10_000:  # bounded: eligibility patterns come from clients
                draws.clear()
            draws[key] = hit
        return {"gateway": int(hit[1][pol.rng.integers(pol.draws)]), "propensity": hit[2]}

    clock = 0.0  # latest event time of an accepted request, as in Rust

    def check(ts: float, issuer: int, method: int) -> None:
        if not math.isfinite(ts) or ts < 0 or not 0 <= issuer < issuers:
            raise HTTPException(400, f"bad ts {ts} or issuer {issuer}")
        if not 0 <= method < len(METHODS):
            raise HTTPException(400, f"method {method} >= {len(METHODS)}")

    @app.post("/v1/route")
    async def route(body: RouteReq | list[RouteReq]):
        reqs = body if isinstance(body, list) else [body]
        for r in reqs:
            check(r.ts, r.issuer, r.method)
            if r.eligible is not None and (len(r.eligible) != gateways or not any(r.eligible)):
                raise HTTPException(400, "eligible needs one entry per gateway and one true")
        nonlocal clock
        clock = max([clock, *(r.ts for r in reqs)])
        if isinstance(pol, DiscountedTS) and tick_s > 0:
            out = [shared_draws(r, np.array(r.eligible or [True] * gateways, bool)) for r in reqs]
            return out if isinstance(body, list) else out[0]
        n = len(reqs)
        ids = np.arange(n)  # per-call ids: the policies' txn bookkeeping stays this small
        el = np.array([r.eligible or [True] * gateways for r in reqs], bool)
        ctx = ContextBatch(
            np.array([r.ts for r in reqs]), ids, ids, np.ones(n, np.int64),
            np.array([r.issuer for r in reqs]), np.array([r.method for r in reqs]),
            np.ones(n), el,
        )  # fmt: skip
        d = pol.act(ctx)
        out = [
            {"gateway": int(a), "propensity": p}
            for a, p in zip(d.action, d.propensity.tolist(), strict=True)
        ]
        return out if isinstance(body, list) else out[0]

    @app.post("/v1/feedback")
    async def feedback(body: Feedback | list[Feedback]):
        fbs = body if isinstance(body, list) else [body]
        for f in fbs:
            check(f.ts, f.issuer, f.method)
            if not 0 <= f.gateway < gateways:
                raise HTTPException(400, f"gateway {f.gateway} >= {gateways}")
        nonlocal clock
        clock = max([clock, *(f.ts for f in fbs)])
        new = []
        for f in fbs:
            if f.txn_id not in seen:
                seen.add(f.txn_id)
                order.append(f.txn_id)
                if len(order) > cap:
                    seen.discard(order.popleft())
                new.append(f)
        if new:
            n = len(new)
            ids = np.arange(n)
            iss, met = np.array([f.issuer for f in new]), np.array([f.method for f in new])
            # point the per-call ids at their cell (or method) before the policy reads them
            if isinstance(pol, SRWindow):
                pol.txn_method = np.resize(pol.txn_method, max(n, len(pol.txn_method)))
                pol.txn_method[ids] = met
            else:
                pol._grow(int((iss * len(METHODS) + met).max()) + 1)
                pol.txn_cell = np.resize(pol.txn_cell, max(n, len(pol.txn_cell)))
                pol.txn_cell[ids] = iss * len(METHODS) + met
            ts = np.array([f.ts for f in new])
            pol.update(FeedbackBatch(
                ids, np.array([f.gateway for f in new]), np.array([f.success for f in new]),
                np.zeros(n, np.int64), np.zeros(n), ts, ts,
            ))  # fmt: skip
        return {"applied": len(new), "duplicates": len(fbs) - len(new)}

    @app.get("/v1/health/gateways")
    async def health():
        if isinstance(pol, SRWindow):
            closed = np.array(
                [[np.sum(list(q) or [(0, 0)], axis=0) for q in r] for r in pol.closed]
            )
            tot = pol.cur.sum(0) + closed.sum(0)  # (gateway, successes and attempts)
            s, n = tot[:, 0], tot[:, 1]
        else:
            s, n = pol.s.sum(0), pol.n.sum(0)
        return {"policy": policy, "clock": clock, "gateways": [
            {"gateway": g, "successes": float(s[g]), "attempts": float(n[g])}
            for g in range(gateways)
        ]}  # fmt: skip

    return app


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--policy", default="d_ts", choices=["sr_window", "d_ts", "sw_ucb"])
    a.add_argument("--gateways", type=int, default=5)
    a.add_argument("--issuers", type=int, default=1000)
    a.add_argument("--port", type=int, default=8081)
    a.add_argument("--seed", type=int, default=0)
    a.add_argument("--tick-s", type=float, default=0.1)  # d_ts draw sharing; 0 turns it off
    policy_flags = {"gamma": float, "draws": int, "window_s": float, "xi": float,
                    "bucket_size": int, "max_buckets": int, "hedging": float}  # fmt: skip
    for k, t in policy_flags.items():  # as in Rust; unset ones keep the Python defaults
        a.add_argument(f"--{k.replace('_', '-')}", type=t)
    args = vars(a.parse_args())
    params = {k: args[k] for k in policy_flags if args[k] is not None}
    app = make_app(
        args["policy"], args["gateways"], args["issuers"], args["seed"], args["tick_s"], **params
    )
    uvicorn.run(app, host="127.0.0.1", port=args["port"], log_level="warning")
