import numpy as np

from paygym import attemptlog
from paygym.env.engine import run
from paygym.env.world import World
from paygym.policies.baselines import UniformRandom


def test_same_seed_writes_byte_identical_files(tiny, tmp_path):
    w = World.from_config(tiny)
    a = attemptlog.write(run(w, UniformRandom(), seed=1), tmp_path / "a", "tiny-v1")
    b = attemptlog.write(run(w, UniformRandom(), seed=1), tmp_path / "b", "tiny-v1")
    for name in ("attempts.parquet", "ground_truth.parquet", "ground_truth_attempts.parquet"):
        assert (a / name).read_bytes() == (b / name).read_bytes()


def test_roundtrip(tiny, tmp_path):
    r = run(World.from_config(tiny), UniformRandom(), seed=2)
    t = attemptlog.read(attemptlog.write(r, tmp_path, "tiny-v1") / "attempts.parquet")
    assert np.array_equal(t["txn_id"].to_numpy(), r.log["txn_id"])
    col = t["propensity_vec"].combine_chunks()
    vec = col.flatten().to_numpy().reshape(len(col), -1)
    assert np.allclose(vec, r.log["propensity_vec"])
