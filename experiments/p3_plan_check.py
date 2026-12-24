"""P3 exit check: `paygym ope plan`'s predicted DR interval width against simulation.

Log a greedy router, predict the 95% DR width after exploring with eps, then log eps
exploration on fresh seeds and measure the realised width. Pass: within +-20%.
"""

import numpy as np

from paygym import scenarios
from paygym.env.engine import run
from paygym.ope.ci import estimate_all
from paygym.ope.data import from_run
from paygym.ope.estimators import Feedback
from paygym.ope.models import fit_q, target_probs
from paygym.ope.plan import predicted_width
from paygym.policies.baselines import FixedPolicy, StaticPriority

S, OV = "slow_drift-v1", {"horizon_s": 300.0}
TARGET = {"type": "weights", "weights": [0.4, 0.3, 0.1, 0.1, 0.05, 0.05]}

if __name__ == "__main__":
    greedy = from_run(run(scenarios.make(S, **OV), StaticPriority(), seed=100))
    for eps in (0.1, 0.2):
        widths, n = [], 0
        for seed in range(5):
            logger = FixedPolicy({"type": "mix", "eps": eps, "base": {"type": "static"}})
            d = from_run(run(scenarios.make(S, **OV), logger, seed=seed))
            fb = Feedback(d.action, d.reward, d.pscore, target_probs(TARGET, d.eligible), fit_q(d))
            dr = next(e for e in estimate_all(fb)[0] if e.name == "dr")
            widths.append(dr.hi - dr.lo)
            n = len(d)
        pred = predicted_width(greedy, TARGET, eps, n)
        real = float(np.mean(widths))
        print(f"eps {eps}: predicted {pred * 100:.3f} pp, realised {real * 100:.3f} pp "
              f"(ratio {real / pred:.2f}) over {len(widths)} seeds of {n:,} rows")  # fmt: skip
