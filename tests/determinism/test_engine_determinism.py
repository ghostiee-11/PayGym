import numpy as np

from paygym.env.engine import run
from paygym.env.world import World
from paygym.policies.baselines import UniformRandom


def test_same_seed_same_log(tiny):
    w = World.from_config(tiny)
    a, b = run(w, UniformRandom(), seed=11).log, run(w, UniformRandom(), seed=11).log
    assert a.keys() == b.keys()
    assert all(np.array_equal(a[k], b[k]) for k in a)


def test_different_seed_different_log(tiny):
    w = World.from_config(tiny)
    a, b = run(w, UniformRandom(), seed=11).log, run(w, UniformRandom(), seed=12).log
    assert not np.array_equal(a["ts"][:100], b["ts"][:100])
