"""P2 headline: every policy on ipl_surge-v1 over 20 seeds.

uv run python experiments/p2_ipl.py [seeds] [workers] [first_seed] [out]
uv run python experiments/p2_ipl.py merge <dir with */results.json> [out]
"""

import json
import sys
import time
from pathlib import Path

import paygym
from paygym.evaluate import Result
from paygym.policies.bandits import (
    UCB1,
    DiscountedTS,
    DiscountedUCB,
    EpsilonGreedy,
    SlidingWindowUCB,
)
from paygym.policies.baselines import StaticPriority, UniformRandom
from paygym.policies.sr_window import SRWindow


def headline(res: Result) -> dict[str, float]:
    return res.paired("ipl_surge-v1", "d_ts", "static_priority", "sr_excl_user")


if __name__ == "__main__":
    if sys.argv[1:2] == ["merge"]:
        files = sorted(Path(sys.argv[2]).glob("*/results.json"))
        res = Result([r for f in files for r in json.loads(f.read_text())])
        print(res.report(sys.argv[3] if len(sys.argv) > 3 else "out/p2_ipl"))
        print(headline(res))
        sys.exit()
    seeds = int(sys.argv[1]) if len(sys.argv) > 1 else 20
    workers = int(sys.argv[2]) if len(sys.argv) > 2 else None  # None: memory-safe default
    first = int(sys.argv[3]) if len(sys.argv) > 3 else 0
    out = sys.argv[4] if len(sys.argv) > 4 else "out/p2_ipl"
    policies = [
        StaticPriority(), UniformRandom(), SRWindow(), EpsilonGreedy(), UCB1(),
        DiscountedUCB(), SlidingWindowUCB(), DiscountedTS(),
    ]  # fmt: skip
    t = time.time()
    res = paygym.evaluate(policies, ["ipl_surge-v1"], range(first, first + seeds), workers=workers)
    print(res.report(out), f"{time.time() - t:.0f}s")
    print(headline(res))
