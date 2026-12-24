"""Linear contextual bandits: one ridge regression per gateway on the transaction's features
(issuer one-hot, method one-hot, log amount, intercept), discounted per second of event time
like the cell bandits (Russac, Vernade and Cappe 2019, D-LinUCB). The features are additive,
so a gateway's quality is shared across cells, while the cell bandits learn each cell alone.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from paygym.core.types import ContextBatch, Decision, FeedbackBatch
from paygym.env.world import METHODS
from paygym.policies.bandits import one_hot

F = NDArray[np.float64]
MAX_ISSUERS = 64  # feature slots; calibrated worlds have 20


def features(issuer: NDArray[np.int64], method: NDArray[np.int64], amount: F) -> F:
    n, m = len(issuer), len(METHODS)
    x = np.zeros((n, 2 + MAX_ISSUERS + m))
    x[:, 0] = 1.0
    x[:, 1] = np.log1p(amount) / 10.0
    x[np.arange(n), 2 + issuer] = 1.0
    x[np.arange(n), 2 + MAX_ISSUERS + method] = 1.0
    return x


class _Linear:
    """Per gateway: A = lam I + discounted sum of x x^T, b = discounted sum of x r."""

    name = "linear"

    def __init__(self, gamma: float = 0.99, lam: float = 1.0) -> None:
        self.gamma, self.lam = gamma, lam

    def reset(self, seed: np.random.SeedSequence, n_gateways: int) -> None:
        self.rng = np.random.default_rng(seed)
        self.g = n_gateways
        d = 2 + MAX_ISSUERS + len(METHODS)
        self.xx = np.zeros((n_gateways, d, d))  # discounted sum of x x^T
        self.b = np.zeros((n_gateways, d))
        self.t = 0.0
        self.x_of = np.zeros((0, d))  # features by txn_id, for delayed feedback
        self._fresh = False

    def _decay(self, t: float) -> None:
        if t > self.t:
            if self.gamma < 1.0:
                f = self.gamma ** (t - self.t)
                self.xx *= f
                self.b *= f
                self._fresh = False
            self.t = t

    def _model(self) -> tuple[F, F]:
        """theta_hat and A^-1 per gateway, recomputed only after the data changed."""
        if not self._fresh:
            eye = self.lam * np.eye(self.xx.shape[1])
            self.a_inv = np.linalg.inv(self.xx + eye)
            self.theta = np.einsum("gij,gj->gi", self.a_inv, self.b)
            self._fresh = True
        return self.theta, self.a_inv

    def act(self, ctx: ContextBatch) -> Decision:
        x = features(ctx.issuer, ctx.method, ctx.amount)
        need = int(ctx.txn_id.max()) + 1
        if need > len(self.x_of):
            grown = np.zeros((max(need, 2 * len(self.x_of)), x.shape[1]))
            grown[: len(self.x_of)] = self.x_of
            self.x_of = grown
        self.x_of[ctx.txn_id] = x
        self._decay(float(ctx.ts.min()))
        return self.choose(x, ctx.eligible)

    def choose(self, x: F, eligible: NDArray[np.bool_]) -> Decision:
        raise NotImplementedError

    def update(self, fb: FeedbackBatch) -> None:
        if len(fb) == 0:
            return
        self._decay(float(fb.matured_ts.max()))
        x = self.x_of[fb.txn_id]
        r = fb.outcome.astype(np.float64)
        for g in np.unique(fb.action):
            m = fb.action == g
            self.xx[g] += x[m].T @ x[m]
            self.b[g] += x[m].T @ r[m]
        self._fresh = False


class LinUCB(_Linear):
    """Upper confidence bound x theta + alpha sqrt(x A^-1 x). Deterministic."""

    name = "lin_ucb"

    def __init__(self, gamma: float = 0.99, lam: float = 1.0, alpha: float = 1.0) -> None:
        super().__init__(gamma, lam)
        self.alpha = alpha

    def choose(self, x, eligible):
        theta, a_inv = self._model()
        mean = x @ theta.T
        width = np.sqrt(np.maximum(((x @ a_inv) * x).sum(axis=2).T, 0.0))  # x A^-1 x
        score = np.where(eligible, mean + self.alpha * width, -np.inf)
        action = score.argmax(axis=1).astype(np.int64)
        return Decision(action, one_hot(action, self.g))


class LinTS(_Linear):
    """Thompson sampling with theta ~ N(theta_hat, v^2 A^-1). Each bucket draws `draws`
    parameter sets shared by its rows; a row takes one at random, so its propensity is the
    exact share of draws its gateway wins, as in DiscountedTS (D-24)."""

    name = "lin_ts"

    def __init__(
        self, gamma: float = 0.99, lam: float = 1.0, v: float = 0.5, draws: int = 64
    ) -> None:
        super().__init__(gamma, lam)
        self.v, self.draws = v, draws

    def choose(self, x, eligible):
        theta, a_inv = self._model()
        chol = np.linalg.cholesky(a_inv)
        z = self.rng.standard_normal((self.draws, self.g, theta.shape[1]))
        th = theta[None] + self.v * np.einsum("gij,kgj->kgi", chol, z)  # (draws, G, d)
        score = np.where(eligible[None], x @ th.transpose(0, 2, 1), -np.inf)  # (draws, n, G)
        win = score.argmax(axis=2)  # (draws, n)
        n = len(x)
        prop = np.zeros((n, self.g))
        np.add.at(prop, (np.tile(np.arange(n), self.draws), win.ravel()), 1.0 / self.draws)
        action = win[self.rng.integers(0, self.draws, n), np.arange(n)].astype(np.int64)
        return Decision(action, prop)


class GreedyGBT:
    """Doppler-style greedy router (Razorpay's public description, not its code): a gradient
    boosted classifier of success on (issuer, method, log amount, gateway), retrained every
    `retrain_s` seconds of event time on the last `window_s` seconds of matured outcomes;
    each transaction goes to the eligible gateway with the highest predicted success.
    Uniform over eligible gateways until the first model. Needs the `gbt` extra (LightGBM).
    """

    name = "gbt_greedy"

    def __init__(
        self,
        retrain_s: float = 60.0,
        window_s: float = 600.0,
        max_rows: int = 50_000,
        rounds: int = 50,
        num_leaves: int = 31,
    ) -> None:
        self.retrain_s, self.window_s, self.max_rows = retrain_s, window_s, max_rows
        self.params = {
            "objective": "binary", "num_leaves": num_leaves, "learning_rate": 0.1,
            "min_data_in_leaf": 50, "num_threads": 1, "verbose": -1, "seed": 0,
        }  # fmt: skip
        self.rounds = rounds

    def reset(self, seed: np.random.SeedSequence, n_gateways: int) -> None:
        import lightgbm  # optional dependency, loaded only when this policy is used

        self.lgb = lightgbm
        self.rng = np.random.default_rng(seed)
        self.params["seed"] = int(self.rng.integers(2**31))
        self.g = n_gateways
        self.ctx_of = np.zeros((0, 3))  # issuer, method, log amount by txn_id
        self.rows: list[F] = []  # feedback: issuer, method, log amount, gateway, outcome, t
        self.model = None
        self.next_fit = self.retrain_s

    def act(self, ctx: ContextBatch) -> Decision:
        c = np.column_stack([ctx.issuer, ctx.method, np.log1p(ctx.amount)]).astype(np.float64)
        need = int(ctx.txn_id.max()) + 1
        if need > len(self.ctx_of):
            grown = np.zeros((max(need, 2 * len(self.ctx_of)), 3))
            grown[: len(self.ctx_of)] = self.ctx_of
            self.ctx_of = grown
        self.ctx_of[ctx.txn_id] = c
        t = float(ctx.ts.min())
        if t >= self.next_fit:
            self._fit(t)
            self.next_fit = t + self.retrain_s
        e = ctx.eligible
        if self.model is None:
            prop = e / e.sum(axis=1, keepdims=True)
            u = self.rng.random(len(ctx))[:, None]
            action = (u >= prop.cumsum(axis=1)).sum(axis=1).clip(0, self.g - 1)
            return Decision(action.astype(np.int64), prop)
        n = len(ctx)
        x = np.column_stack([np.repeat(c, self.g, axis=0), np.tile(np.arange(self.g), n)])
        score = np.asarray(self.model.predict(x)).reshape(n, self.g)
        action = np.where(e, score, -np.inf).argmax(axis=1).astype(np.int64)
        return Decision(action, one_hot(action, self.g))

    def update(self, fb: FeedbackBatch) -> None:
        if len(fb) == 0:
            return
        c = self.ctx_of[fb.txn_id]
        self.rows.append(
            np.column_stack([c, fb.action, fb.outcome, fb.matured_ts]).astype(np.float64)
        )

    def _fit(self, t: float) -> None:
        if not self.rows:
            return
        data = np.concatenate(self.rows)
        data = data[data[:, 5] >= t - self.window_s]
        self.rows = [data]
        if len(data) < 500 or data[:, 4].min() == data[:, 4].max():
            return
        if len(data) > self.max_rows:
            data = data[self.rng.choice(len(data), self.max_rows, replace=False)]
        ds = self.lgb.Dataset(data[:, :4], data[:, 4], categorical_feature=[0, 1, 3])
        self.model = self.lgb.train(self.params, ds, self.rounds)
