import socket
import subprocess
import sys
from pathlib import Path

import pytest

from paygym.env.engine import run
from paygym.env.world import World
from paygym.policies.remote import RemotePolicy

pytest.importorskip("fastapi")
APP = Path(__file__).parents[2] / "router-py/app.py"


@pytest.mark.parametrize("policy", ["sr_window", "d_ts", "sw_ucb"])
def test_fastapi_router_converges_through_the_engine(tiny, policy):
    tiny.update(horizon_s=120.0)
    tiny["gateways"].update(n=2, base_sr=[0.95, 0.80])
    tiny["issuers"] = {"n": 1, "bd": 0.0, "td": 0.0}
    tiny["methods"] = {"weights": [0, 1, 0, 0, 0]}
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    cmd = [sys.executable, str(APP), "--policy", policy, "--gateways", "2", "--port", str(port)]
    cmd += ["--bucket-size", "20"] if policy == "sr_window" else []  # fills a bucket in 120 s
    proc = subprocess.Popen(cmd)
    pol = RemotePolicy(policy, url=f"127.0.0.1:{port}")
    try:
        log = run(World.from_config(tiny), pol, seed=1).log
    finally:
        pol.close()
        proc.kill()
        proc.wait()
    late = log["ts"] > 90
    assert (log["action"][late] == 0).mean() > 0.85
