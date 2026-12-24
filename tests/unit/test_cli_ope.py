import pytest

from paygym import scenarios
from paygym.attemptlog import write
from paygym.cli import main
from paygym.env.engine import run
from paygym.ope.data import SchemaError, from_parquet
from paygym.policies.bandits import EpsilonGreedy
from paygym.policies.baselines import StaticPriority


def log_of(policy, tmp_path):
    w = scenarios.make("slow_drift-v1", horizon_s=30.0, traffic={"base_tps": 100.0})
    return str(write(run(w, policy, seed=0), tmp_path, "s") / "attempts.parquet")


def test_estimates_on_a_randomised_log(tmp_path, capsys):
    main(["ope", "--logs", log_of(EpsilonGreedy(0.2), tmp_path), "--target", "{type: static}"])
    out = capsys.readouterr().out
    assert "effective sample size" in out and "dr_shrinkage" in out


def test_deterministic_log_gets_diagnosis_and_plan(tmp_path, capsys):
    main(["ope", "--logs", log_of(StaticPriority(), tmp_path), "--target", "{type: uniform}"])
    out = capsys.readouterr().out
    assert "unidentifiable: issuer" in out and "Exploration plan" in out and "--gap" in out


def test_schema_errors_are_explicit(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    p = tmp_path / "bad.parquet"
    pq.write_table(pa.table({"action": [0], "outcome": [1]}), p)
    with pytest.raises(SchemaError, match="missing columns"):
        from_parquet(p)
