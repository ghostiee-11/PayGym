import numpy as np
import pytest

from paygym.env.engine import run
from paygym.env.world import World
from paygym.metrics import first_attempt_curve, summarize
from paygym.policies.baselines import StaticPriority, UniformRandom
from paygym.policies.oracle import Oracle


def test_metrics_on_known_cases(tiny):
    tiny["interaction_sd"] = 1.0  # so the best gateway differs by issuer
    w = World.from_config(tiny)  # no retries, no capacity limit
    oracle = run(w, Oracle(w, seed=3), seed=3)
    oc = first_attempt_curve(oracle)
    assert summarize(oracle, oc)["regret_pp"] == pytest.approx(0.0)
    s = summarize(run(w, StaticPriority(), seed=3), oc)
    assert s["hhi"] == pytest.approx(1.0)
    assert s["regret_pp"] > 0 and s["regret_static_pp"] >= -1e-9
    assert s["sr_order"] == pytest.approx(s["sr_attempt"])  # one attempt per order
    u = summarize(run(w, UniformRandom(), seed=3), oc)
    assert u["hhi"] == pytest.approx(1 / 3, abs=0.02)
    assert u["regret_pp"] > s["regret_pp"]  # gateway 0 is the best on average
    assert np.all(np.diff(u["regret_curve"]) > -1e-9)
