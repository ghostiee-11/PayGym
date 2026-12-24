import numpy as np
import pytest

pytest.importorskip("gymnasium")

from gymnasium.utils.env_checker import check_env  # noqa: E402

from paygym import scenarios  # noqa: E402
from paygym.env.engine import run  # noqa: E402
from paygym.gym import PayGymEnv  # noqa: E402
from paygym.policies.baselines import StaticPriority  # noqa: E402

SHORT = {"horizon_s": 20.0, "traffic": {"base_tps": 50.0}}


def test_env_checker():
    check_env(PayGymEnv("flapping-v1", **SHORT), skip_render_check=True)


def test_gym_episode_equals_engine_run():
    env = PayGymEnv("flapping-v1", **SHORT)
    obs, _ = env.reset(seed=4)
    total, done = 0.0, False
    while not done:
        obs, r, done, _, _ = env.step(int(np.argmax(obs["eligible"])))
        total += r
    ref = run(scenarios.make("flapping-v1", **SHORT), StaticPriority(), seed=4)
    assert env.result is not None
    for k in ref.log:
        np.testing.assert_array_equal(env.result.log[k], ref.log[k], err_msg=k)
    dt, t_n = ref.world.bucket_s, ref.world.n_buckets
    matured = np.ceil(ref.log["matured_ts"] / dt) < t_n
    assert total == ref.log["outcome"][matured].sum()
