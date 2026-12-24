"""Baseline policies with no learning."""

from __future__ import annotations

import numpy as np

from paygym.core.types import ContextBatch, Decision, FeedbackBatch


class UniformRandom:
    """Picks uniformly among eligible gateways. Propensities are exact."""

    name = "uniform_random"

    def __init__(self) -> None:
        self.rng = np.random.default_rng(0)

    def reset(self, seed: np.random.SeedSequence, n_gateways: int) -> None:
        self.rng = np.random.default_rng(seed)

    def act(self, ctx: ContextBatch) -> Decision:
        e = ctx.eligible.astype(np.float64)
        prop = e / e.sum(axis=1, keepdims=True)
        cum = prop.cumsum(axis=1)
        u = self.rng.random(len(ctx))[:, None]
        action = (u >= cum).sum(axis=1).clip(0, e.shape[1] - 1)
        return Decision(action.astype(np.int64), prop)

    def update(self, fb: FeedbackBatch) -> None:
        pass


class StaticPriority:
    """Always the first eligible gateway in a fixed priority order. Deterministic."""

    name = "static_priority"

    def __init__(self, order: list[int] | None = None) -> None:
        self.order = order

    def reset(self, seed: np.random.SeedSequence, n_gateways: int) -> None:
        if self.order is None:
            self.order = list(range(n_gateways))

    def act(self, ctx: ContextBatch) -> Decision:
        assert self.order is not None
        ranked = ctx.eligible[:, self.order]
        action = np.asarray(self.order)[ranked.argmax(axis=1)]
        prop = np.zeros(ctx.eligible.shape)
        prop[np.arange(len(ctx)), action] = 1.0
        return Decision(action.astype(np.int64), prop)

    def update(self, fb: FeedbackBatch) -> None:
        pass


class FixedPolicy:
    """A fixed stochastic policy from a target spec (paygym.ope.models.target_probs), so an
    OPE target can also be rolled out for its true value. Propensities are exact."""

    def __init__(self, spec: dict) -> None:
        self.spec = spec
        self.name = f"fixed_{spec['type']}"
        self.rng = np.random.default_rng(0)

    def reset(self, seed: np.random.SeedSequence, n_gateways: int) -> None:
        self.rng = np.random.default_rng(seed)

    def act(self, ctx: ContextBatch) -> Decision:
        from paygym.ope.models import target_probs

        prop = target_probs(self.spec, ctx.eligible)
        u = self.rng.random(len(ctx))[:, None]
        action = (u >= prop.cumsum(axis=1)).sum(axis=1).clip(0, prop.shape[1] - 1)
        return Decision(action.astype(np.int64), prop)

    def update(self, fb: FeedbackBatch) -> None:
        pass
