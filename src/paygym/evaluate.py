"""Multi-seed, multi-process evaluation with paired confidence intervals (D-18, D-27b).

One task per (scenario, seed): the oracle and every policy run on the same seed, so their
differences are paired under common random numbers. Only metrics leave the worker.
"""

from __future__ import annotations

import copy
import math
import os
from collections.abc import Iterable, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from paygym import scenarios as registry
from paygym.env.engine import Policy, run
from paygym.env.world import World
from paygym.metrics import first_attempt_curve, summarize
from paygym.policies.oracle import Oracle

# Two-sided 95% Student t quantiles for 1 to 30 degrees of freedom; normal beyond.
_T975 = [12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228,
         2.201, 2.179, 2.160, 2.145, 2.131, 2.120, 2.110, 2.101, 2.093, 2.086,
         2.080, 2.074, 2.069, 2.064, 2.060, 2.056, 2.052, 2.048, 2.045, 2.042]  # fmt: skip


def mean_ci(x: Sequence[float] | np.ndarray) -> tuple[float, float, float]:
    """Mean and 95% t-interval."""
    a = np.asarray(x, dtype=np.float64)
    m = float(a.mean())
    if len(a) < 2:
        return m, float("nan"), float("nan")
    t = _T975[len(a) - 2] if len(a) - 1 <= len(_T975) else 1.96
    h = t * float(a.std(ddof=1)) / math.sqrt(len(a))
    return m, m - h, m + h


BYTES_PER_ATTEMPT = 200  # measured 160 peak per worker (IPL, 8.6M attempts), plus margin
MEMORY_SHARE = 0.4  # of physical RAM for all workers together


def expected_attempts(world: World) -> float:
    t = np.linspace(0.0, world.horizon_s, 2001)
    mult = np.interp(t, world.surge[:, 0], world.surge[:, 1])
    area = float(((mult[1:] + mult[:-1]) / 2 * np.diff(t)).sum())
    return world.base_tps * area * (1 + world.retry_prob * 0.1)


def safe_workers(worlds: list[World]) -> int:
    """Workers that fit in MEMORY_SHARE of RAM for the largest scenario, at most 4."""
    ram = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    per = max(expected_attempts(w) for w in worlds) * BYTES_PER_ATTEMPT
    return max(1, min(4, os.cpu_count() or 1, int(MEMORY_SHARE * ram // per)))


def _task(scenario: str, overrides: dict[str, Any], seed: int, policies: list[Policy]):
    world = registry.make(scenario, **overrides)
    oracle = run(world, Oracle(world, seed), seed, log_vectors=False)
    oc = first_attempt_curve(oracle)
    del oracle
    rows = []
    for pol in policies:
        m = summarize(run(world, copy.deepcopy(pol), seed, log_vectors=False), oc)
        rows.append({"scenario": scenario, "seed": seed, "policy": pol.name, **m})
    return rows


@dataclass
class Result:
    rows: list[dict[str, Any]] = field(default_factory=list)

    def values(self, scenario: str, policy: str, metric: str) -> dict[int, float]:
        return {
            r["seed"]: r[metric]
            for r in self.rows
            if r["scenario"] == scenario and r["policy"] == policy
        }

    def summary(self, metric: str) -> list[dict[str, Any]]:
        """Mean and 95% CI of a metric per (scenario, policy)."""
        keys = dict.fromkeys((r["scenario"], r["policy"]) for r in self.rows)
        out = []
        for s, p in keys:
            m, lo, hi = mean_ci(list(self.values(s, p, metric).values()))
            out.append({"scenario": s, "policy": p, "mean": m, "lo": lo, "hi": hi})
        return out

    def paired(self, scenario: str, a: str, b: str, metric: str) -> dict[str, float]:
        """a minus b over seeds both ran: mean, 95% CI, and the number of seeds."""
        va, vb = self.values(scenario, a, metric), self.values(scenario, b, metric)
        seeds = sorted(set(va) & set(vb))
        m, lo, hi = mean_ci([va[s] - vb[s] for s in seeds])
        return {"mean": m, "lo": lo, "hi": hi, "n": float(len(seeds))}

    def report(self, out: str, **kwargs: Any) -> str:
        from paygym.report import write

        return write(self, out, **kwargs)


def evaluate(
    policies: list[Policy],
    scenarios: Iterable[str],
    seeds: Iterable[int],
    workers: int | None = None,
    overrides: dict[str, Any] | None = None,
) -> Result:
    """Run every policy on every (scenario, seed). workers=1 runs in this process."""
    scenarios, seeds = list(scenarios), list(seeds)
    tasks = [(s, overrides or {}, seed, policies) for s in scenarios for seed in seeds]
    workers = workers or safe_workers([registry.make(s, **(overrides or {})) for s in scenarios])
    workers = min(workers, len(tasks))
    if workers == 1:
        parts = [_task(*t) for t in tasks]
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            parts = list(ex.map(_task, *zip(*tasks, strict=True)))
    return Result([r for part in parts for r in part])
