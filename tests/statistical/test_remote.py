import pytest

from paygym.env.engine import run
from paygym.env.world import World
from paygym.policies.remote import BINARY, RemotePolicy

pytestmark = pytest.mark.skipif(not BINARY.exists(), reason="cargo build --release first")


@pytest.mark.parametrize("policy", ["sr_window", "d_ts", "sw_ucb"])
def test_rust_router_converges_through_the_engine(tiny, policy):
    tiny.update(horizon_s=120.0)
    tiny["gateways"].update(n=2, base_sr=[0.95, 0.80])
    tiny["issuers"] = {"n": 1, "bd": 0.0, "td": 0.0}
    tiny["methods"] = {"weights": [0, 1, 0, 0, 0]}
    # smaller SR buckets so 120 s fills several
    pol = RemotePolicy(policy, bucket_size=20) if policy == "sr_window" else RemotePolicy(policy)
    try:
        log = run(World.from_config(tiny), pol, seed=1).log
    finally:
        pol.close()
    late = log["ts"] > 90
    assert (log["action"][late] == 0).mean() > 0.85  # every decision passed validate_decision
