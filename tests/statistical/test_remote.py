import json
import socket
import subprocess
import time
import urllib.request

import numpy as np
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


def _call(port, path, body=None):
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data, method="POST" if data
                                 or path.endswith("snapshot") else "GET",
                                 headers={"content-type": "application/json"})  # fmt: skip
    return json.loads(urllib.request.urlopen(req, timeout=10).read())


def _start(port, snap):
    cmd = [str(BINARY), "--policy", "sr_window", "--gateways", "3", "--methods", "5",
           "--port", str(port), "--snapshot", str(snap)]  # fmt: skip
    proc = subprocess.Popen(cmd, stderr=subprocess.DEVNULL)
    for _ in range(100):
        try:
            _call(port, "/v1/health/gateways")
            return proc
        except OSError:
            time.sleep(0.05)
    raise RuntimeError("router did not start")


def test_router_restores_state_after_hard_kill_and_shutdown(tmp_path):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    snap = tmp_path / "state.json"
    fbs = [{"txn_id": f"t{i}", "ts": i * 0.1, "issuer": 0, "method": 1, "gateway": i % 3,
            "success": i % 2 == 0} for i in range(30)]  # fmt: skip

    def attempts():
        return sum(g["attempts"] for g in _call(port, "/v1/health/gateways")["gateways"])

    proc = _start(port, snap)
    try:
        _call(port, "/v1/feedback", fbs[:20])
        _call(port, "/v1/admin/snapshot")
        _call(port, "/v1/feedback", fbs[20:])  # after the snapshot: lost on a hard kill
        proc.kill()  # SIGKILL: no chance to save
        proc.wait()
        proc = _start(port, snap)
        assert attempts() == 20
        assert _call(port, "/v1/feedback", fbs[:20]) == {"applied": 0, "duplicates": 20}
        assert _call(port, "/v1/feedback", fbs[20:]) == {"applied": 10, "duplicates": 0}
        proc.terminate()  # SIGTERM: saves on the way out
        proc.wait()
        proc = _start(port, snap)
        assert attempts() == 30
        pol = RemotePolicy(url=f"127.0.0.1:{port}")  # a client attaching resumes the clock
        pol.reset(np.random.SeedSequence(0), 3)
        assert pol.t0 == 29 * 0.1
        pol.close()
    finally:
        proc.kill()
        proc.wait()
