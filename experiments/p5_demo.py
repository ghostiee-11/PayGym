"""P5 demo driver: replays one scenario in a loop through a running router (Docker Compose).

Each run uses the next seed and continues event time where the last run ended, so the
router's windows and discounts keep moving; after a restart it resumes from the
router's clock. Tenth traffic, as in the P5 experiments.

    uv run python experiments/p5_demo.py <host:port> [scenario] [runs]
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from p4_tune import tenth  # noqa: E402

from paygym import scenarios  # noqa: E402
from paygym.env.engine import run  # noqa: E402
from paygym.policies.remote import RemotePolicy  # noqa: E402

url = sys.argv[1]
scen = sys.argv[2] if len(sys.argv) > 2 else "flapping-v1"
runs = int(sys.argv[3]) if len(sys.argv) > 3 else 10**9
pol = RemotePolicy(url=url)
for seed in range(runs):
    world = scenarios.make(scen, **tenth(scen))
    r = run(world, pol, seed, log_vectors=False)
    sr = r.gt["gt_p_success"][r.log["attempt_no"] == 1].mean()
    n = len(r.log["attempt_no"])
    print(
        f"run {seed} from event time {pol.t0:.0f} s: {scen} {n} attempts, success {100 * sr:.2f}%"
    )
    pol.t0 += world.horizon_s
