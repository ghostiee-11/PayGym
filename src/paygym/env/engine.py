"""Time-bucketed engine with delay queue and retries (docs/design.md section 8)."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Generator
from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np
from numpy.typing import NDArray

from paygym.core.types import ContextBatch, Decision, FeedbackBatch, validate_decision
from paygym.env.outcomes import (
    U_RETRY,
    Z_RETRY,
    arrival_counts,
    capacity_factor,
    draw_orders,
    gateway_logit,
    resolve,
    timeout_prob,
)
from paygym.env.world import Paths, World, sample_paths

STREAMS = ("arrivals", "regimes", "issuer_regimes", "drift", "attempt", "policy")
LOG_VECTORS_MAX_G = 32  # propensity and eligibility vectors are logged only for small G
RETRY_DELAY_SIGMA = 0.5

F = NDArray[np.float64]
I64 = NDArray[np.int64]


class Policy(Protocol):
    name: str

    def reset(self, seed: np.random.SeedSequence, n_gateways: int) -> None: ...
    def act(self, ctx: ContextBatch) -> Decision: ...
    def update(self, fb: FeedbackBatch) -> None: ...


@dataclass
class RunResult:
    seed: int
    policy: str
    world: World
    paths: Paths
    load_tps: F  # (T, G) realised load per bucket
    log: dict[str, np.ndarray]  # attempt log columns (docs/design.md section 10)
    gt: dict[str, np.ndarray] = field(default_factory=dict)  # per-attempt expected success


@dataclass
class _Pending:
    """Attempts waiting in the context queue (new orders or due retries)."""

    ts: F
    order_id: I64
    attempt_no: I64
    issuer: I64
    method: I64
    amount: F
    u: F  # (n, A, N_U)
    z: F  # (n, A, N_Z)
    eligible: NDArray[np.bool_]  # (n, G)

    @staticmethod
    def concat(parts: list[_Pending]) -> _Pending:
        return _Pending(*(np.concatenate([getattr(p, f) for p in parts]) for f in _FIELDS))


_FIELDS = ("ts", "order_id", "attempt_no", "issuer", "method", "amount", "u", "z", "eligible")


def _sigmoid(x: F) -> F:
    with np.errstate(over="ignore"):
        return 1.0 / (1.0 + np.exp(-x))


def run(world: World, policy: Policy, seed: int, log_vectors: bool | None = None) -> RunResult:
    """Run one episode, with the engine calling the policy.

    log_vectors=False drops the per-row propensity and eligibility vectors (saves n x G x 9
    bytes); None logs them when G is 32 or less (D-41a).
    """
    sim = simulate(world, seed, policy.name, log_vectors)
    msg = next(sim)
    try:
        while True:
            kind, x = msg
            if kind == "act":
                msg = sim.send(policy.act(x))
            elif kind == "update":
                policy.update(x)
                msg = sim.send(None)
            else:
                policy.reset(x, world.n_gateways)
                msg = sim.send(None)
    except StopIteration as stop:
        return stop.value


# ("reset", SeedSequence), ("act", ContextBatch) or ("update", FeedbackBatch)
Request = tuple[str, Any]


def _streams(seed: int) -> tuple[dict[str, np.random.SeedSequence], dict[str, np.random.Generator]]:
    ss = np.random.SeedSequence(seed).spawn(len(STREAMS))
    seqs: dict[str, np.random.SeedSequence] = dict(zip(STREAMS, ss, strict=True))
    return seqs, {k: np.random.default_rng(v) for k, v in seqs.items()}


def paths_for(world: World, seed: int) -> Paths:
    """The world paths a run with this seed will see, for privileged policies (the oracle)."""
    return sample_paths(world, _streams(seed)[1])


def simulate(
    world: World, seed: int, policy_name: str = "", log_vectors: bool | None = None
) -> Generator[Request, Decision | None, RunResult]:
    """The engine loop as a generator, so a caller (run, or the Gymnasium wrapper) can drive it.

    It yields requests; "act" must be answered with a Decision, the others with None.
    """
    seqs, rngs = _streams(seed)
    paths = sample_paths(world, rngs)
    counts = arrival_counts(world, rngs["arrivals"])
    yield ("reset", seqs["policy"])

    t_n, g_n, dt = world.n_buckets, world.n_gateways, world.bucket_s
    window = max(1, round(world.load_window_s / dt))
    ring = np.zeros((window, g_n))
    load = np.zeros((t_n, g_n))
    p_timeout = timeout_prob(world)
    eligible = world.eligible.copy()
    fee_pct, fee_fixed = world.fee_pct.copy(), world.fee_fixed.copy()
    starts: dict[int, list[dict]] = defaultdict(list)
    ends: dict[int, list[dict]] = defaultdict(list)
    for ev in world.events:
        if ev["kind"] in ("eligibility", "fee"):
            starts[round(ev["start"] / dt)].append(ev)
            if "end" in ev:
                ends[round(ev["end"] / dt)].append(ev)

    chunks: list[dict[str, np.ndarray]] = []
    feedback: dict[int, list[tuple[int, I64]]] = defaultdict(list)
    retries: dict[int, list[_Pending]] = defaultdict(list)
    next_order = next_txn = 0
    if log_vectors is None:
        log_vectors = g_n <= LOG_VECTORS_MAX_G

    for b in range(t_n):
        for ev in ends.pop(b, []):
            _apply(ev, eligible, fee_pct, fee_fixed, world, undo=True)
        for ev in starts.pop(b, []):
            _apply(ev, eligible, fee_pct, fee_fixed, world, undo=False)

        items = feedback.pop(b, None)
        if items:
            yield ("update", _feedback(chunks, items))

        parts = retries.pop(b, [])
        n_new = int(counts[b])
        if n_new:
            o = draw_orders(world, b, n_new, rngs["attempt"])
            parts.append(
                _Pending(
                    o.ts,
                    np.arange(next_order, next_order + n_new),
                    np.ones(n_new, np.int64),
                    o.issuer,
                    o.method,
                    o.amount,
                    o.u,
                    o.z,
                    eligible[:, o.issuer, o.method].T.copy(),
                )
            )
            next_order += n_new
        if not parts:
            ring[b % window] = 0.0
            load[b] = ring.sum(axis=0) / (window * dt)
            continue
        q = _Pending.concat(parts) if len(parts) > 1 else parts[0]
        n = len(q.ts)
        if not q.eligible.any(axis=1).all():
            raise ValueError(f"bucket {b}: a transaction has no eligible gateway")
        txn_id = np.arange(next_txn, next_txn + n)
        next_txn += n
        ctx = ContextBatch(
            q.ts, txn_id, q.order_id, q.attempt_no, q.issuer, q.method, q.amount, q.eligible
        )
        d = yield ("act", ctx)
        if d is None:
            raise TypeError("an act request needs a Decision")
        validate_decision(ctx, d)
        a = d.action.astype(np.int64)

        ring[b % window] = np.bincount(a, minlength=g_n)
        load[b] = ring.sum(axis=0) / (window * dt)
        k = capacity_factor(load[b], world.capacity_tps, world.kappa)
        p_all = (
            _sigmoid(
                gateway_logit(
                    world, paths.season[b], paths.gw_offset[b], q.issuer, q.method, q.amount
                )
            )
            * k[None, :]
        )
        rows = np.arange(n)
        att = q.attempt_no - 1
        u, z = q.u[rows, att], q.z[rows, att]
        p_user = world.p_user[q.issuer, q.method]
        # Issuer and network failures are both non-routable technical declines (ISSUER_DOWN).
        p_iss = 1 - (1 - paths.issuer_fail[b, q.issuer]) * (1 - paths.network_fail[b, q.method])
        r = resolve(
            world, p_all[rows, a], p_iss, p_user, p_timeout[a, q.method], q.ts, q.method, a, u, z
        )
        base = (1 - p_user) * (1 - p_iss)
        p_arm = base[:, None] * p_all * (1 - p_timeout[:, q.method].T * (1 - world.pi_late))
        p_best = np.where(q.eligible, p_arm, -1.0).max(axis=1)

        chunk = {
            "bucket": np.full(n, b, np.int64),
            "ts": q.ts,
            "txn_id": txn_id,
            "order_id": q.order_id,
            "attempt_no": q.attempt_no,
            "issuer": q.issuer,
            "method": q.method,
            "amount": q.amount,
            "action": a,
            "propensity": d.propensity[rows, a],
            "outcome": r.success,
            "failure_code": r.code,
            "latency_ms": r.latency_ms,
            "fee": np.where(
                r.success, q.amount * fee_pct[a, q.method] + fee_fixed[a, q.method], 0.0
            ),
            "matured_ts": r.matured_ts,
            "gt_p_success": r.p_success,
            "gt_p_best": p_best,
        }
        if log_vectors:
            chunk["propensity_vec"] = d.propensity
            chunk["eligible_mask"] = q.eligible
        chunks.append(chunk)
        ci = len(chunks) - 1

        mb = np.ceil(r.matured_ts / dt).astype(np.int64)
        for mbu in np.unique(mb[mb < t_n]):
            feedback[int(mbu)].append((ci, np.flatnonzero(mb == mbu)))

        want = ~r.success & (q.attempt_no < world.max_attempts) & (u[:, U_RETRY] < world.retry_prob)
        if want.any():
            idx = np.flatnonzero(want)
            elig = q.eligible[idx].copy()
            if world.failover:
                elig[np.arange(len(idx)), a[idx]] = False
            idx, elig = idx[elig.any(axis=1)], elig[elig.any(axis=1)]
            rts = r.matured_ts[idx] + world.retry_median_s * np.exp(
                RETRY_DELAY_SIGMA * z[idx, Z_RETRY]
            )
            rb = np.floor(rts / dt).astype(np.int64)
            for rbu in np.unique(rb[rb < t_n]):
                m = rb == rbu
                j = idx[m]
                retries[int(rbu)].append(
                    _Pending(
                        rts[m],
                        q.order_id[j],
                        q.attempt_no[j] + 1,
                        q.issuer[j],
                        q.method[j],
                        q.amount[j],
                        q.u[j],
                        q.z[j],
                        elig[m],
                    )
                )

    # One column at a time, freeing each chunk's copy, so the log is never held twice.
    log = {k: np.concatenate([c.pop(k) for c in chunks]) for k in list(chunks[0])} if chunks else {}
    gt = {k: log.pop(k) for k in ("gt_p_success", "gt_p_best") if k in log}
    return RunResult(seed, policy_name, world, paths, load, log, gt)


def _feedback(chunks: list[dict[str, np.ndarray]], items: list[tuple[int, I64]]) -> FeedbackBatch:
    def col(k: str) -> np.ndarray:
        return np.concatenate([chunks[c][k][rows] for c, rows in items])

    return FeedbackBatch(
        col("txn_id"),
        col("action"),
        col("outcome"),
        col("failure_code"),
        col("latency_ms"),
        col("ts"),
        col("matured_ts"),
    )


def _apply(
    ev: dict, eligible: NDArray[np.bool_], fee_pct: F, fee_fixed: F, world: World, undo: bool
) -> None:
    sel = (
        ev.get("gateway", slice(None)),
        ev.get("issuer", slice(None)),
        ev.get("method", slice(None)),
    )
    if ev["kind"] == "eligibility":
        eligible[sel] = world.eligible[sel] if undo else bool(ev["value"])
    elif ev["kind"] == "fee":
        g, m = sel[0], sel[2]
        fee_pct[g, m] = world.fee_pct[g, m] if undo else ev.get("pct", world.fee_pct[g, m])
        fee_fixed[g, m] = world.fee_fixed[g, m] if undo else ev.get("fixed", world.fee_fixed[g, m])
