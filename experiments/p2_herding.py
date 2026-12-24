"""Herding check on ipl_surge-v1: gateway utilisation (load / capacity) over time per policy.

uv run python experiments/p2_herding.py [seed]
Writes docs/results/herding_ipl.png and prints mean utilisation and capacity factor in the surge.
"""

import sys

import matplotlib.pyplot as plt
import numpy as np

from paygym import scenarios
from paygym.env.engine import run
from paygym.env.outcomes import capacity_factor
from paygym.policies.bandits import DiscountedTS, SlidingWindowUCB
from paygym.policies.baselines import StaticPriority
from paygym.policies.sr_window import SRWindow

SURGE = (1110, 1500)  # seconds, from the scenario offsets

if __name__ == "__main__":
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    world = scenarios.make("ipl_surge-v1", horizon_s=1800)
    dt = world.horizon_s / world.n_buckets
    t = np.arange(world.n_buckets) * dt
    s = (t >= SURGE[0]) & (t < SURGE[1])
    box = np.ones(max(1, int(10 / dt))) / max(1, int(10 / dt))  # 10 s moving average for the plot
    pols = [StaticPriority(), SRWindow(), SlidingWindowUCB(), DiscountedTS()]
    fig, axes = plt.subplots(len(pols), 1, figsize=(8, 9), sharex=True, sharey=True)
    for ax, pol in zip(axes, pols, strict=True):
        rho = run(world, pol, seed, log_vectors=False).load_tps / world.capacity_tps
        k = capacity_factor(rho * world.capacity_tps, world.capacity_tps, world.kappa)
        smooth = np.apply_along_axis(np.convolve, 0, rho, box, "same")
        for g in range(world.n_gateways):
            ax.plot(t, smooth[:, g], lw=0.9, label=f"G{g} ({world.capacity_tps[g]:.0f} tps)")
        ax.axhline(1.0, color="k", ls="--", lw=0.6)
        ax.axvspan(*SURGE, color="grey", alpha=0.1)
        ax.set_title(pol.name, fontsize=9)
        ax.set_ylabel("load / capacity")
        tps = rho[s].mean(0) * world.capacity_tps
        print(
            f"{pol.name:16s} surge mean rho {np.round(rho[s].mean(0), 2)} "
            f"capacity factor {np.round(k[s].mean(0), 3)} share {np.round(tps / tps.sum(), 2)}"
        )
    axes[0].legend(fontsize=7, ncol=3)
    axes[-1].set_xlabel("time (s)")
    fig.suptitle(f"ipl_surge-v1 seed {seed}: gateway utilisation (shaded: surge)")
    fig.tight_layout()
    fig.savefig("docs/results/herding_ipl.png", dpi=120)
