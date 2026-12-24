from pathlib import Path

import numpy as np
import pytest

from paygym.evaluate import evaluate, mean_ci
from paygym.policies.baselines import StaticPriority, UniformRandom

SHORT = {"horizon_s": 20.0, "traffic": {"base_tps": 50.0}}


def test_mean_ci_known_values():
    m, lo, hi = mean_ci([1.0, 2.0, 3.0])
    assert m == 2.0 and hi - m == pytest.approx(4.303 * 1.0 / np.sqrt(3))


def test_parallel_equals_serial_and_pairs_by_seed():
    pols = [StaticPriority(), UniformRandom()]
    a = evaluate(pols, ["flapping-v1"], range(3), workers=1, overrides=SHORT)
    b = evaluate(pols, ["flapping-v1"], range(3), workers=2, overrides=SHORT)
    key = ("scenario", "seed", "policy", "sr_attempt", "regret_pp")
    assert [[r[k] for k in key] for r in a.rows] == [[r[k] for k in key] for r in b.rows]
    d = a.paired("flapping-v1", "static_priority", "uniform_random", "regret_pp")
    s = a.values("flapping-v1", "static_priority", "regret_pp")
    u = a.values("flapping-v1", "uniform_random", "regret_pp")
    assert d["n"] == 3 and d["mean"] == pytest.approx(np.mean([s[i] - u[i] for i in range(3)]))


def test_report_writes_all_outputs(tmp_path):
    res = evaluate([StaticPriority(), UniformRandom()], ["flapping-v1"], range(2), 1, SHORT)
    md = res.report(str(tmp_path))
    text = Path(md).read_text()
    assert "paired per-seed differences against static_priority" in text
    for f in ("results.json", "report.html", "regret_flapping-v1.png"):
        assert (tmp_path / f).stat().st_size > 0
