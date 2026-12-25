"""A policy served over HTTP by the Rust router (`router/`), stdlib client only.

`reset` starts a fresh router process seeded from the simulator's SeedSequence, so every run
begins from empty state; pass `url` instead to drive a router that is already running (its
state is then whatever it holds). Feedback is sent with its matured time as event time,
which is when the Python policies learn an outcome too.
"""

from __future__ import annotations

import atexit
import http.client
import json
import os
import socket
import subprocess
import time
from pathlib import Path

import numpy as np

from paygym.core.types import ContextBatch, Decision, FeedbackBatch
from paygym.env.world import METHODS

BINARY = Path(
    os.environ.get("PAYGYM_ROUTER_BIN", Path(__file__).parents[3] / "target/release/paygym-router")
)


class RemotePolicy:
    def __init__(self, policy: str = "d_ts", url: str | None = None, **flags: float) -> None:
        self.policy, self.url, self.flags = policy, url, flags
        self.name = f"rust_{policy}"
        # added to event time and txn ids: lets runs follow each other on one long-lived router
        self.t0 = 0.0
        self.proc: subprocess.Popen[bytes] | None = None
        self.conn: http.client.HTTPConnection | None = None
        atexit.register(self.close)

    def close(self) -> None:
        if self.conn is not None:
            self.conn.close()
            self.conn = None
        if self.proc is not None:
            self.proc.kill()
            self.proc.wait()
            self.proc = None

    def _post(self, path: str, body: list[dict]) -> object:
        assert self.conn is not None
        self.conn.request("POST", path, json.dumps(body), {"content-type": "application/json"})
        r = self.conn.getresponse()
        data = r.read()
        if r.status != 200:
            raise RuntimeError(f"router {path} {r.status}: {data.decode()}")
        return json.loads(data)

    def reset(self, seed: np.random.SeedSequence, n_gateways: int) -> None:
        self.close()
        self.g = n_gateways
        self.txn_key = np.zeros((0, 2), np.int64)  # issuer, method per txn_id
        url = self.url
        if url is None:
            with socket.socket() as s:  # ponytail: free-port probe, can race; fine locally
                s.bind(("127.0.0.1", 0))
                port = s.getsockname()[1]
            args = {
                "policy": self.policy,
                "gateways": n_gateways,
                "methods": len(METHODS),
                "port": port,
                "seed": int(seed.generate_state(1, np.uint64)[0]),
                **self.flags,
            }
            flags = [(f"--{k.replace('_', '-')}", str(v)) for k, v in args.items()]
            cmd = [str(BINARY), *(x for pair in flags for x in pair)]
            self.proc = subprocess.Popen(cmd, stderr=subprocess.DEVNULL)
            url = f"127.0.0.1:{port}"
        host, port = url.removeprefix("http://").split(":")
        self.conn = http.client.HTTPConnection(host, int(port), timeout=30)
        for _ in range(200):  # wait up to 10 s for the listener
            try:
                self.conn.request("GET", "/v1/health/gateways")
                health = json.loads(self.conn.getresponse().read())
                # a restored router has seen later event time: start after it, or its
                # discounts and windows would stall until event time caught up
                self.t0 = max(self.t0, health["clock"])
                return
            except OSError:
                self.conn.close()
                time.sleep(0.05)
        raise RuntimeError(f"router at {url} did not start")

    def act(self, ctx: ContextBatch) -> Decision:
        need = int(ctx.txn_id.max()) + 1
        if need > len(self.txn_key):
            self.txn_key = np.resize(self.txn_key, (max(need, 2 * len(self.txn_key)), 2))
        self.txn_key[ctx.txn_id] = np.c_[ctx.issuer, ctx.method]
        all_ok = ctx.eligible.all(axis=1)
        body = [
            {"ts": t, "issuer": i, "method": m} | ({} if ok else {"eligible": e})
            for t, i, m, ok, e in zip(
                (ctx.ts + self.t0).tolist(),
                ctx.issuer.tolist(),
                ctx.method.tolist(),
                all_ok.tolist(),
                ctx.eligible.tolist(),
                strict=True,
            )
        ]
        out = self._post("/v1/route", body)
        assert isinstance(out, list)
        action = np.array([d["gateway"] for d in out], np.int64)
        return Decision(action, np.array([d["propensity"] for d in out], np.float64))

    def update(self, fb: FeedbackBatch) -> None:
        if len(fb) == 0:
            return
        o = np.argsort(fb.matured_ts, kind="stable")  # same order the Python policies use
        key = self.txn_key[fb.txn_id[o]]
        body = [
            {
                "txn_id": f"{self.t0!r}:{t}",
                "ts": ts,
                "issuer": i,
                "method": m,
                "gateway": g,
                "success": s,
            }
            for t, ts, (i, m), g, s in zip(
                fb.txn_id[o].tolist(),
                (fb.matured_ts[o] + self.t0).tolist(),
                key.tolist(),
                fb.action[o].tolist(),
                fb.outcome[o].tolist(),
                strict=True,
            )
        ]
        self._post("/v1/feedback", body)
