"""Dynamic oracle (docs/design.md section 6, D-11a): a privileged policy that sees true `p`.

In each bucket it allocates the transactions to maximise expected successes given the
capacity penalty, taking its own load from earlier buckets as given. Below capacity this is
the best gateway per transaction. When that would overload a gateway it fills greedily by
marginal gain in `steps` chunks per bucket (exact greedy: steps >= transactions). It is myopic
across buckets, so it is a strong reference, not a proven upper bound.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from paygym.core.types import ContextBatch, Decision, FeedbackBatch
from paygym.env.engine import paths_for
from paygym.env.outcomes import capacity_factor, gateway_logit, timeout_prob
from paygym.env.world import World
from paygym.policies.bandits import one_hot

F = NDArray[np.float64]


class Oracle:
    name = "oracle"

    def __init__(self, world: World, seed: int, steps: int = 32) -> None:
        self.world, self.steps = world, steps
        self.paths = paths_for(world, seed)
        self.p_timeout = timeout_prob(world)

    def reset(self, seed: np.random.SeedSequence, n_gateways: int) -> None:
        w = self.world
        self.window = max(1, round(w.load_window_s / w.bucket_s))
        self.ring = np.zeros((self.window, n_gateways))
        self.last = -1

    def update(self, fb: FeedbackBatch) -> None:
        pass

    def value(self, ctx: ContextBatch, b: int) -> F:
        """Expected success of each (transaction, gateway) before the capacity penalty."""
        w, p = self.world, self.paths
        q = gateway_logit(w, p.season[b], p.gw_offset[b], ctx.issuer, ctx.method, ctx.amount)
        with np.errstate(over="ignore"):
            route = 1.0 / (1.0 + np.exp(-q))
        keep = (1 - w.p_user[ctx.issuer, ctx.method]) * (1 - p.issuer_fail[b, ctx.issuer])
        keep = keep * (1 - p.network_fail[b, ctx.method])
        v = keep[:, None] * route * (1 - self.p_timeout[:, ctx.method].T * (1 - w.pi_late))
        return np.where(ctx.eligible, v, -np.inf)

    def act(self, ctx: ContextBatch) -> Decision:
        w = self.world
        b = int(ctx.ts[0] // w.bucket_s)
        for k in range(self.last + 1, min(b, self.last + self.window) + 1):
            self.ring[k % self.window] = 0.0  # buckets with no traffic, and this one
        self.last = b
        prev = self.ring.sum(axis=0)
        span = self.window * w.bucket_s
        v = self.value(ctx, b)
        g = v.shape[1]

        def k_of(n: F) -> F:
            return capacity_factor((prev + n) / span, w.capacity_tps, w.kappa)

        action = v.argmax(axis=1)
        n = np.bincount(action, minlength=g).astype(np.float64)
        if (k_of(n) < 1.0).any():
            vz = np.where(np.isfinite(v), v, 0.0)
            srt = np.sort(v, axis=1)
            order = np.argsort(-(srt[:, -1] - np.where(np.isfinite(srt[:, -2]), srt[:, -2], 0)))
            n, s = np.zeros(g), np.zeros(g)
            step = -(-len(order) // self.steps)
            for i in range(0, len(order), step):
                idx = order[i : i + step]
                k0, k1 = k_of(n), k_of(n + 1.0)
                gain = k1 * (s + v[idx]) - k0 * s
                a = gain.argmax(axis=1)
                action[idx] = a
                n += np.bincount(a, minlength=g)
                s += np.bincount(a, weights=vz[idx, a], minlength=g)
        self.ring[b % self.window] = np.bincount(action, minlength=g)
        return Decision(action.astype(np.int64), one_hot(action.astype(np.int64), g))
