"""Score OPE estimators against PayGym ground truth (P3).

For each seed: log a behaviour policy, roll the target out on the same seed for its true
value (mean expected first-attempt success), then estimate it from the log. Misspecified
propensities (multiplied by a log-normal factor) test robustness to wrong logging.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from paygym import scenarios
from paygym.env.engine import Policy, run
from paygym.ope.ci import estimate_all
from paygym.ope.data import from_run
from paygym.ope.estimators import Feedback
from paygym.ope.models import fit_q, target_probs
from paygym.policies.baselines import FixedPolicy


def truth(scenario: str, target: dict[str, Any], seed: int, overrides: dict[str, Any]) -> float:
    r = run(scenarios.make(scenario, **overrides), FixedPolicy(target), seed, log_vectors=False)
    return float(r.gt["gt_p_success"][r.log["attempt_no"] == 1].mean())


def validate(
    scenario: str,
    logging: Policy,
    target: dict[str, Any],
    seeds: range | list[int],
    overrides: dict[str, Any] | None = None,
    misspec_sd: float = 0.0,
    method: str = "bootstrap",
) -> list[dict[str, Any]]:
    """One row per (seed, estimator): estimate, CI, true value, error and coverage."""
    overrides = overrides or {}
    rows = []
    for seed in seeds:
        d = from_run(run(scenarios.make(scenario, **overrides), logging, seed))
        ps = d.pscore
        if misspec_sd:
            noise = np.random.default_rng(seed).lognormal(0.0, misspec_sd, len(ps))
            ps = np.clip(ps * noise, 1e-6, 1.0)
        fb = Feedback(d.action, d.reward, ps, target_probs(target, d.eligible), fit_q(d))
        est, n_eff = estimate_all(fb, method)
        v = truth(scenario, target, seed, overrides)
        for e in est:
            rows.append({
                "scenario": scenario, "seed": seed, "logging": logging.name,
                "target": target["type"], "misspec_sd": misspec_sd, "estimator": e.name,
                "estimate": e.value, "lo": e.lo, "hi": e.hi, "truth": v,
                "error": e.value - v, "covered": e.lo <= v <= e.hi, "ess": n_eff, "n": len(d),
            })  # fmt: skip
    return rows
