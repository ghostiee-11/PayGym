"""Bandit policies over (issuer x method) cells, one arm per gateway (docs/design.md section 7).

Statistics are kept per (cell, gateway). Feedback is delayed, so each policy remembers the
cell of every transaction it routed and updates when the outcome matures. Non-stationary
policies forget in event time (per second), not per pull, because pulls arrive in batches.
Default hyperparameters are the literature's; every policy is tuned on the same budget in P4.
"""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import NDArray

from paygym.core.types import USER_CAUSED, ContextBatch, Decision, FeedbackBatch
from paygym.detectors import BOCPD
from paygym.env.world import METHODS

F = NDArray[np.float64]


def cell_of(ctx_issuer: NDArray[np.int64], method: NDArray[np.int64]) -> NDArray[np.int64]:
    return ctx_issuer * len(METHODS) + method


def one_hot(action: NDArray[np.int64], g: int) -> F:
    p = np.zeros((len(action), g))
    p[np.arange(len(action)), action] = 1.0
    return p


class CellBandit:
    """Shared bookkeeping: per-cell success and pull counts, discounted at `gamma` per second."""

    name = "cell_bandit"
    gamma = 1.0  # 1 = stationary

    def reset(self, seed: np.random.SeedSequence, n_gateways: int) -> None:
        self.rng = np.random.default_rng(seed)
        self.g = n_gateways
        self.s = np.zeros((0, n_gateways))  # discounted successes
        self.n = np.zeros((0, n_gateways))  # discounted pulls
        self.t = 0.0
        self.txn_cell = np.zeros(0, np.int64)

    def _grow(self, cells: int) -> None:
        if cells > len(self.s):
            extra = cells - len(self.s)
            self.s = np.vstack([self.s, np.zeros((extra, self.g))])
            self.n = np.vstack([self.n, np.zeros((extra, self.g))])

    def _decay(self, t: float) -> None:
        if t > self.t:
            if self.gamma < 1.0:
                f = self.gamma ** (t - self.t)
                self.s *= f
                self.n *= f
            self.t = t

    def act(self, ctx: ContextBatch) -> Decision:
        cell = cell_of(ctx.issuer, ctx.method)
        self._grow(int(cell.max()) + 1)
        need = int(ctx.txn_id.max()) + 1
        if need > len(self.txn_cell):
            self.txn_cell = np.resize(self.txn_cell, max(need, 2 * len(self.txn_cell)))
        self.txn_cell[ctx.txn_id] = cell
        self._decay(float(ctx.ts.min()))
        return self.choose(cell, ctx)

    def choose(self, cell: NDArray[np.int64], ctx: ContextBatch) -> Decision:
        raise NotImplementedError

    def update(self, fb: FeedbackBatch) -> None:
        if len(fb) == 0:
            return
        self._decay(float(fb.matured_ts.max()))
        cell = self.txn_cell[fb.txn_id]
        np.add.at(self.s, (cell, fb.action), fb.outcome.astype(np.float64))
        np.add.at(self.n, (cell, fb.action), 1.0)

    def _argmax(self, score: F, eligible: NDArray[np.bool_]) -> NDArray[np.int64]:
        return np.where(eligible, score, -np.inf).argmax(axis=1).astype(np.int64)


class EpsilonGreedy(CellBandit):
    """Best empirical mean with probability 1 - eps, uniform over eligible otherwise."""

    name = "eps_greedy"

    def __init__(self, eps: float = 0.05) -> None:
        self.eps = eps

    def choose(self, cell, ctx):
        mean = np.where(self.n[cell] > 0, self.s[cell] / np.maximum(self.n[cell], 1e-12), 1.0)
        best = self._argmax(mean, ctx.eligible)
        e = ctx.eligible.astype(np.float64)
        prop = self.eps * e / e.sum(axis=1, keepdims=True) + (1 - self.eps) * one_hot(best, self.g)
        u = self.rng.random(len(ctx))[:, None]
        action = (u >= prop.cumsum(axis=1)).sum(axis=1).clip(0, self.g - 1)
        return Decision(action.astype(np.int64), prop)


class _UCB(CellBandit):
    """Deterministic index policies: untried arms first, ties to the lowest gateway index."""

    def bonus(self, n: F, total: F) -> F:
        raise NotImplementedError

    def choose(self, cell, ctx):
        n = self.n[cell]
        mean = self.s[cell] / np.maximum(n, 1e-12)
        total = np.maximum(n.sum(axis=1, keepdims=True), 1.0)
        score = np.where(n > 0, mean + self.bonus(np.maximum(n, 1e-12), total), np.inf)
        action = self._argmax(score, ctx.eligible)
        return Decision(action, one_hot(action, self.g))


class UCB1(_UCB):
    """Auer, Cesa-Bianchi and Fischer (2002)."""

    name = "ucb1"

    def bonus(self, n, total):
        return np.sqrt(2.0 * np.log(total) / n)


class DiscountedUCB(_UCB):
    """Garivier and Moulines (2011), discount per second; B = 1, xi = 0.6."""

    name = "d_ucb"

    def __init__(self, gamma: float = 0.99, xi: float = 0.6) -> None:
        self.gamma, self.xi = gamma, xi

    def bonus(self, n, total):
        return 2.0 * np.sqrt(self.xi * np.log(np.maximum(total, math.e)) / n)


class SlidingWindowUCB(_UCB):
    """Garivier and Moulines (2011): counts from the last `window_s` seconds of feedback."""

    name = "sw_ucb"

    def __init__(self, window_s: float = 60.0, xi: float = 0.6) -> None:
        self.window_s, self.xi = window_s, xi

    def reset(self, seed, n_gateways):
        super().reset(seed, n_gateways)
        self.k = max(1, round(self.window_s))  # one ring slot per second
        self.ring_s = np.zeros((self.k, 0, n_gateways))
        self.ring_n = np.zeros((self.k, 0, n_gateways))
        self.sec = 0

    def _grow(self, cells):
        if cells > len(self.s):
            extra = cells - len(self.s)
            pad = np.zeros((self.k, extra, self.g))
            self.ring_s = np.concatenate([self.ring_s, pad], axis=1)
            self.ring_n = np.concatenate([self.ring_n, pad.copy()], axis=1)
        super()._grow(cells)

    def _decay(self, t):
        sec = int(t)
        if sec <= self.sec:
            return
        for k in range(self.sec + 1, min(sec, self.sec + self.k) + 1):
            j = k % self.k
            self.s -= self.ring_s[j]
            self.n -= self.ring_n[j]
            self.ring_s[j] = 0.0
            self.ring_n[j] = 0.0
        self.sec = sec
        np.maximum(self.n, 0.0, out=self.n)  # float round-off
        np.maximum(self.s, 0.0, out=self.s)

    def update(self, fb):
        if len(fb) == 0:
            return
        self._decay(float(fb.matured_ts.max()))
        cell = self.txn_cell[fb.txn_id]
        o = fb.outcome.astype(np.float64)
        j = self.sec % self.k
        np.add.at(self.ring_s[j], (cell, fb.action), o)
        np.add.at(self.ring_n[j], (cell, fb.action), 1.0)
        np.add.at(self.s, (cell, fb.action), o)
        np.add.at(self.n, (cell, fb.action), 1.0)

    def bonus(self, n, total):
        return np.sqrt(self.xi * np.log(np.maximum(total, math.e)) / n)


class DiscountedTS(CellBandit):
    """Discounted Thompson sampling (Raj and Kalyani 2017), Beta(1, 1) prior, gamma per second.

    Per bucket, each (cell, eligibility) group draws `draws` posterior samples; each
    transaction takes one of them at random and routes to its best gateway. The propensity is
    then exactly the share of the group's samples won by each gateway, with no Monte Carlo
    error (D-24, revised). When both Beta parameters exceed `normal_above`, posteriors are
    sampled as Normals with the same mean and variance, which is 5x cheaper.

    Sample shares can be exactly zero, so the log has no support for some targets. With
    uniform_mix > 0, that fraction of transactions routes uniformly over eligible gateways,
    which puts every propensity at or above uniform_mix / (eligible gateways) (D-24a).
    """

    name = "d_ts"
    normal_above = 10.0

    def __init__(self, gamma: float = 0.99, draws: int = 128, uniform_mix: float = 0.0) -> None:
        self.gamma, self.draws, self.uniform_mix = gamma, draws, uniform_mix
        if uniform_mix:
            self.name = f"d_ts_mix{uniform_mix:g}"

    def _draw(self, a: F, b: F) -> F:
        """Posterior samples, shape (draws, *a.shape)."""
        mean = a / (a + b)
        sd = np.sqrt(a * b / ((a + b) ** 2 * (a + b + 1)))
        out = mean + sd * self.rng.standard_normal((self.draws, *a.shape))
        small = np.minimum(a, b) <= self.normal_above
        if small.any():
            out[:, small] = self.rng.beta(a[small], b[small], size=(self.draws, int(small.sum())))
        return out

    def _ab(self, cells: NDArray[np.int64]) -> tuple[F, F]:
        """Beta posterior parameters per (cell, gateway): a Beta(1, 1) prior."""
        return 1.0 + self.s[cells], 1.0 + self.n[cells] - self.s[cells]

    def choose(self, cell, ctx):
        key = np.concatenate([cell[:, None], ctx.eligible], axis=1)
        groups, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
        inv = inv.reshape(-1)
        k = len(groups)
        a, b = self._ab(cell[first])
        win = np.where(groups[:, 1:].astype(bool), self._draw(a, b), -np.inf).argmax(axis=2)
        counts = np.bincount((win + self.g * np.arange(k)).ravel(), minlength=k * self.g)
        prop = counts.reshape(k, self.g)[inv] / self.draws
        pick = self.rng.integers(0, self.draws, len(ctx))
        action = win[pick, inv].astype(np.int64)
        if self.uniform_mix:
            el = ctx.eligible
            uni = np.where(el, self.rng.random(el.shape), -1.0).argmax(axis=1)
            action = np.where(self.rng.random(len(ctx)) < self.uniform_mix, uni, action)
            prop = (1 - self.uniform_mix) * prop + self.uniform_mix * el / el.sum(1, keepdims=True)
        return Decision(action, prop)


def _logit(p: F) -> F:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


class PooledTS(DiscountedTS):
    """Discounted TS whose prior for each (cell, gateway) is centred on the gateway's pooled
    rate plus the cell's effect, in logit space, worth `prior` pseudo-attempts. Gateway and
    cell rates shrink toward the overall rate by `prior` too, so a gateway with no data
    starts as an average one. A new gateway or a sparse cell learns from the others."""

    name = "pooled_ts"

    def __init__(self, gamma: float = 0.99, draws: int = 128, prior: float = 20.0) -> None:
        super().__init__(gamma, draws)
        self.prior = prior

    def _ab(self, cells):
        m = self.prior
        tot_s, tot_n = self.s.sum(), self.n.sum()
        p_all = (tot_s + 1.0) / (tot_n + 2.0)
        p_g = (self.s.sum(axis=0) + m * p_all) / (self.n.sum(axis=0) + m)
        p_c = (self.s[cells].sum(axis=1) + m * p_all) / (self.n[cells].sum(axis=1) + m)
        z = _logit(p_g)[None, :] + _logit(p_c)[:, None] - _logit(np.asarray(p_all))
        mu = 1.0 / (1.0 + np.exp(-z))
        s, n = self.s[cells], self.n[cells]
        return m * mu + s, m * (1 - mu) + n - s


class BOCPDGatedTS(DiscountedTS):
    """Discounted TS with one BOCPD per gateway on its matured outcomes per second (user-caused
    failures excluded). An alarm wipes that gateway's statistics in every cell, so TS samples
    it from the prior again; a uniform floor keeps drained gateways observed, so recoveries
    raise alarms too (D-21). Long memory (gamma 0.999) in calm periods, a fast reset on change.
    """

    name = "d_ts_bocpd"

    def __init__(
        self,
        gamma: float = 0.999,
        draws: int = 128,
        uniform_mix: float = 0.02,
        threshold: float = 0.5,
        expected_run: float = 1000.0,
    ) -> None:
        super().__init__(gamma, draws, uniform_mix)
        self.name = "d_ts_bocpd"
        self.threshold, self.expected_run = threshold, expected_run

    def reset(self, seed, n_gateways):
        super().reset(seed, n_gateways)
        self.det = [BOCPD(self.threshold, self.expected_run) for _ in range(n_gateways)]
        self.sec_now = -1
        self.acc = np.zeros((2, n_gateways))  # successes, attempts in the open second
        self.alarms: list[tuple[int, int]] = []  # (second, gateway)

    def update(self, fb):
        if len(fb) == 0:
            return
        keep = ~np.isin(fb.failure_code, [int(c) for c in USER_CAUSED])
        sec = fb.matured_ts.astype(np.int64)
        for s in np.unique(sec[keep]):
            if s > self.sec_now:
                self._close_second()
                self.sec_now = int(s)
            m = keep & (sec == s)
            np.add.at(self.acc[0], fb.action[m], fb.outcome[m].astype(np.float64))
            np.add.at(self.acc[1], fb.action[m], 1.0)
        super().update(fb)

    def _close_second(self) -> None:
        for g in range(self.g):
            if self.det[g].step(self.acc[0, g], self.acc[1, g]):
                self.s[:, g] = 0.0
                self.n[:, g] = 0.0
                self.alarms.append((self.sec_now, g))
        self.acc[:] = 0.0


class CountWindowUCB:
    """Dream11-style router (Chaudhary, Rai and Gupta 2023, arXiv:2308.01028): sliding-window
    UCB over the last `window` outcomes of each gateway, one model per payment method, no
    other context. Score mean + sqrt(xi log(total) / n), total = outcomes in the method's
    windows; gateways with no outcome first. Their exploration constant is not published,
    so xi is the same 0.6 as the other UCB policies."""

    name = "count_sw_ucb"

    def __init__(self, window: int = 200, xi: float = 0.6) -> None:
        self.window, self.xi = window, xi

    def reset(self, seed: np.random.SeedSequence, n_gateways: int) -> None:
        self.g = n_gateways
        m = len(METHODS)
        self.ring = np.zeros((m, n_gateways, self.window))  # outcomes, oldest overwritten
        self.pos = np.zeros((m, n_gateways), np.int64)  # outcomes seen, all time
        self.txn_method = np.zeros(0, np.int64)

    def act(self, ctx: ContextBatch) -> Decision:
        need = int(ctx.txn_id.max()) + 1
        if need > len(self.txn_method):
            self.txn_method = np.resize(self.txn_method, max(need, 2 * len(self.txn_method)))
        self.txn_method[ctx.txn_id] = ctx.method
        n = np.minimum(self.pos, self.window).astype(np.float64)[ctx.method]  # (n, G)
        mean = self.ring.sum(axis=2)[ctx.method] / np.maximum(n, 1.0)
        total = np.maximum((n * ctx.eligible).sum(axis=1, keepdims=True), math.e)
        score = np.where(
            n > 0, mean + np.sqrt(self.xi * np.log(total) / np.maximum(n, 1.0)), np.inf
        )
        action = np.where(ctx.eligible, score, -np.inf).argmax(axis=1).astype(np.int64)
        return Decision(action, one_hot(action, self.g))

    def update(self, fb: FeedbackBatch) -> None:
        if len(fb) == 0:
            return
        order = np.argsort(fb.matured_ts, kind="stable")
        m, a = self.txn_method[fb.txn_id[order]], fb.action[order]
        o = fb.outcome[order].astype(np.float64)
        for k in np.unique(m * self.g + a):
            mi, gi = divmod(int(k), self.g)
            sel = (m == mi) & (a == gi)
            cnt = int(sel.sum())
            out = o[sel][-self.window :]  # older ones would be overwritten anyway
            idx = (self.pos[mi, gi] + cnt - len(out) + np.arange(len(out))) % self.window
            self.ring[mi, gi, idx] = out
            self.pos[mi, gi] += cnt
