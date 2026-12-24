import itertools

import numpy as np

from paygym.core.types import ContextBatch
from paygym.env.engine import run
from paygym.env.outcomes import capacity_factor
from paygym.env.world import World
from paygym.policies.baselines import StaticPriority, UniformRandom
from paygym.policies.oracle import Oracle


def tight(tiny):
    tiny["gateways"].update(capacity_tps=[60.0, 40.0, 1e9], kappa=1.0)
    tiny["traffic"] = {"base_tps": 150.0}
    tiny["interaction_sd"] = 0.5
    return World.from_config(tiny)


def total(w, v, span, a):
    """Expected successes of one bucket's allocation, capacity penalty included."""
    k = capacity_factor(np.bincount(a, minlength=3) / span, w.capacity_tps, w.kappa)
    return float((v[np.arange(len(a)), a] * k[a]).sum())


def test_greedy_matches_brute_force_on_small_buckets(tiny):
    w = tight(tiny)
    rng = np.random.default_rng(0)
    gaps = []
    for trial in range(20):
        o = Oracle(w, seed=trial, steps=10**6)
        o.reset(np.random.SeedSequence(0), 3)
        n = 7
        ctx = ContextBatch(
            np.full(n, 0.05), np.arange(n), np.arange(n), np.ones(n, np.int64),
            rng.integers(0, 4, n), rng.integers(0, 5, n), np.full(n, 500.0),
            np.ones((n, 3), bool),
        )  # fmt: skip
        v = o.value(ctx, 0)
        span = o.window * w.bucket_s

        allocs = itertools.product(range(3), repeat=n)
        best = max(total(w, v, span, np.array(a)) for a in allocs)
        gaps.append((best - total(w, v, span, o.act(ctx).action)) / best)
    assert max(gaps) < 0.01


def test_oracle_beats_baselines(tiny):
    w = tight(tiny)

    def value(policy):
        r = run(w, policy, seed=2)
        return r.gt["gt_p_success"][r.log["attempt_no"] == 1].mean()

    oracle = value(Oracle(w, seed=2))
    assert oracle > value(StaticPriority()) and oracle > value(UniformRandom())
