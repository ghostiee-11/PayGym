"""P2 headline: every policy on ipl_surge-v1 over 20 seeds.

uv run python experiments/p2_ipl.py [seeds] [workers]
"""

import sys
import time

import paygym
from paygym.policies.bandits import (
    UCB1,
    DiscountedTS,
    DiscountedUCB,
    EpsilonGreedy,
    SlidingWindowUCB,
)
from paygym.policies.baselines import StaticPriority, UniformRandom
from paygym.policies.sr_window import SRWindow

if __name__ == "__main__":
    seeds = int(sys.argv[1]) if len(sys.argv) > 1 else 20
    workers = int(sys.argv[2]) if len(sys.argv) > 2 else None  # None: memory-safe default
    policies = [
        StaticPriority(), UniformRandom(), SRWindow(), EpsilonGreedy(), UCB1(),
        DiscountedUCB(), SlidingWindowUCB(), DiscountedTS(),
    ]  # fmt: skip
    t = time.time()
    res = paygym.evaluate(policies, ["ipl_surge-v1"], range(seeds), workers=workers)
    print(res.report("out/p2_ipl"), f"{time.time() - t:.0f}s")
    print(res.paired("ipl_surge-v1", "d_ts", "static_priority", "sr_excl_user"))
