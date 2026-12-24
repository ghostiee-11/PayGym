"""Score OPE estimators against PayGym ground truth (P3).

For each seed: log a behaviour policy, roll the target out on the same seed for its true
value (mean expected first-attempt success), then estimate it from the log. Misspecified
propensities (multiplied by a log-normal factor) test robustness to wrong logging.
"""

from __future__ import annotations

import json
from typing import Any

import numpy as np

from paygym import scenarios
from paygym.env.engine import Policy, run
from paygym.ope.ci import estimate_all
from paygym.ope.data import from_run
from paygym.ope.estimators import Feedback
from paygym.ope.models import fit_q, target_probs
from paygym.ope.plan import unsupported_mass
from paygym.policies.baselines import FixedPolicy

_TRUTH: dict[str, float] = {}


def truth(scenario: str, target: dict[str, Any], seed: int, overrides: dict[str, Any]) -> float:
    """Rollout value of a fixed target, cached: it is shared by every logging policy."""
    key = json.dumps([scenario, target, seed, overrides], sort_keys=True)
    if key not in _TRUTH:
        _TRUTH[key] = _rollout(scenario, target, seed, overrides)
    return _TRUTH[key]


def _rollout(scenario: str, target: dict[str, Any], seed: int, overrides: dict[str, Any]) -> float:
    r = run(scenarios.make(scenario, **overrides), FixedPolicy(target), seed, log_vectors=False)
    return float(r.gt["gt_p_success"][r.log["attempt_no"] == 1].mean())


def validate(
    scenario: str,
    logging: Policy,
    targets: list[dict[str, Any]],
    seeds: range | list[int],
    overrides: dict[str, Any] | None = None,
    misspecs: tuple[float, ...] = (0.0,),
    method: str = "bootstrap",
) -> list[dict[str, Any]]:
    """One row per (seed, target, misspec, estimator): estimate, CI, truth, error, coverage.
    Each logging run is reused for every target and misspecification."""
    overrides = overrides or {}
    rows = []
    for seed in seeds:
        d = from_run(run(scenarios.make(scenario, **overrides), logging, seed))
        q = fit_q(d)
        for target in targets:
            v = truth(scenario, target, seed, overrides)
            pe = target_probs(target, d.eligible)
            miss = unsupported_mass(d, target)
            for sd in misspecs:
                ps = d.pscore
                if sd:
                    noise = np.random.default_rng(seed).lognormal(0.0, sd, len(ps))
                    ps = np.clip(ps * noise, 1e-6, 1.0)
                est, n_eff = estimate_all(Feedback(d.action, d.reward, ps, pe, q), method)
                for e in est:
                    rows.append({
                        "scenario": scenario, "seed": seed, "logging": logging.name,
                        "target": target.get("name", target["type"]), "misspec_sd": sd,
                        "estimator": e.name, "estimate": e.value, "lo": e.lo, "hi": e.hi,
                        "truth": v, "error": e.value - v, "covered": e.lo <= v <= e.hi,
                        "ess": n_eff, "n": len(d), "unsupported": miss,
                        "logged_value": float(d.reward.mean()),
                    })  # fmt: skip
    return rows
