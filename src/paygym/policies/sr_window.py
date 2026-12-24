"""Juspay-style success-rate window routing with hedging (D-20). Not Juspay's code.

Re-implemented from public docs only (Hyperswitch auth-rate routing and Autopilot pages,
juspay/decision-engine configuration docs, read 2026-12-24):

- documented: a FIFO of count-based buckets per (segment, gateway); scores use the last
  `max_buckets` buckets once `min_buckets` exist; a default score of 1.0 for gateways with
  no history (decision-engine "SR v3"); a hedging share of traffic sent to alternate
  eligible gateways; segments by payment method (and finer keys PayGym does not model).
- assumed, because the docs do not say: score = successes / attempts over the window;
  the head is the highest score; hedged traffic is split evenly over the other eligible
  gateways; elimination drops a gateway from hedging when its score is below a threshold
  (off by default); bucket_size 100 (Autopilot's lower bound), max_buckets 10.
"""

from __future__ import annotations

from collections import deque

import numpy as np

from paygym.core.types import ContextBatch, Decision, FeedbackBatch
from paygym.env.world import METHODS


class SRWindow:
    name = "sr_window"

    def __init__(
        self,
        bucket_size: int = 100,
        max_buckets: int = 10,
        min_buckets: int = 1,
        hedging: float = 0.05,
        elimination: float | None = None,
        default_score: float = 1.0,
    ) -> None:
        self.bucket_size, self.max_buckets, self.min_buckets = bucket_size, max_buckets, min_buckets
        self.hedging, self.elimination, self.default_score = hedging, elimination, default_score

    def reset(self, seed: np.random.SeedSequence, n_gateways: int) -> None:
        self.rng = np.random.default_rng(seed)
        self.g = n_gateways
        m = len(METHODS)
        self.closed = [
            [deque(maxlen=self.max_buckets) for _ in range(n_gateways)] for _ in range(m)
        ]
        self.cur = np.zeros((m, n_gateways, 2), np.int64)  # open bucket: successes, attempts
        self.score = np.full((m, n_gateways), self.default_score)
        self.txn_method = np.zeros(0, np.int64)

    def act(self, ctx: ContextBatch) -> Decision:
        need = int(ctx.txn_id.max()) + 1
        if need > len(self.txn_method):
            self.txn_method = np.resize(self.txn_method, max(need, 2 * len(self.txn_method)))
        self.txn_method[ctx.txn_id] = ctx.method
        e = ctx.eligible
        sc = np.where(e, self.score[ctx.method], -np.inf)
        head = sc.argmax(axis=1)
        alt = e.copy()
        alt[np.arange(len(ctx)), head] = False
        if self.elimination is not None:
            alt &= self.score[ctx.method] >= self.elimination
        n_alt = alt.sum(axis=1, keepdims=True)
        h = np.where(n_alt[:, 0] > 0, self.hedging, 0.0)
        prop = h[:, None] * alt / np.maximum(n_alt, 1)
        prop[np.arange(len(ctx)), head] = 1.0 - h
        u = self.rng.random(len(ctx))[:, None]
        action = (u >= prop.cumsum(axis=1)).sum(axis=1).clip(0, self.g - 1)
        return Decision(action.astype(np.int64), prop)

    def update(self, fb: FeedbackBatch) -> None:
        if len(fb) == 0:
            return
        order = np.argsort(fb.matured_ts, kind="stable")
        method = self.txn_method[fb.txn_id[order]]
        act, out = fb.action[order], fb.outcome[order].astype(np.int64)
        key = method * self.g + act
        for k in np.unique(key):
            m, g = divmod(int(k), self.g)
            o = out[key == k]
            s, n = self.cur[m, g]
            i = 0
            while i < len(o):
                take = min(len(o) - i, self.bucket_size - n)
                s, n = s + int(o[i : i + take].sum()), n + take
                i += take
                if n == self.bucket_size:
                    self.closed[m][g].append((s, n))
                    s = n = 0
            self.cur[m, g] = (s, n)
            q = self.closed[m][g]
            if len(q) >= self.min_buckets:
                self.score[m, g] = sum(x[0] for x in q) / sum(x[1] for x in q)
