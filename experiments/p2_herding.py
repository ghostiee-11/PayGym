"""Herding check on ipl_surge-v1: gateway utilisation (load / capacity) over time per policy.

uv run python experiments/p2_herding.py [seed] [out]
uv run python experiments/p2_herding.py merge <dir with */herding.json>
Writes herding_ipl.png and herding.json (surge means per policy) to out (default docs/results).
"""

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from paygym import scenarios
from paygym.env.engine import run
from paygym.env.outcomes import capacity_factor
from paygym.policies.bandits import DiscountedTS, SlidingWindowUCB
from paygym.policies.baselines import StaticPriority
from paygym.policies.sr_window import SRWindow

SURGE = (1110, 1500)  # seconds, from the scenario offsets


def merge(root: str) -> None:
    """Mean and range over seeds of G0 share and mean backup capacity factor in the surge."""
    runs = [json.loads(f.read_text()) for f in sorted(Path(root).glob("*/herding.json"))]
    print(f"{len(runs)} seeds; mean [min, max]")
    for pol in runs[0]:
        g0 = np.array([r[pol]["share"][0] for r in runs])
        kb = np.array([np.mean(r[pol]["k"][1:]) for r in runs])
        print(
            f"{pol:16s} G0 share {g0.mean():.2f} [{g0.min():.2f}, {g0.max():.2f}]  "
            f"backup capacity factor {kb.mean():.3f} [{kb.min():.3f}, {kb.max():.3f}]"
        )


if __name__ == "__main__":
    if sys.argv[1:2] == ["merge"]:
        merge(sys.argv[2])
        sys.exit()
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    out = Path(sys.argv[2] if len(sys.argv) > 2 else "docs/results")
    out.mkdir(parents=True, exist_ok=True)
    stats = {}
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
        smooth = np.column_stack([np.convolve(c, box, "same") for c in rho.T])
        for g in range(world.n_gateways):
            ax.plot(t, smooth[:, g], lw=0.9, label=f"G{g} ({world.capacity_tps[g]:.0f} tps)")
        ax.axhline(1.0, color="k", ls="--", lw=0.6)
        ax.axvspan(*SURGE, color="grey", alpha=0.1)
        ax.set_title(pol.name, fontsize=9)
        ax.set_ylabel("load / capacity")
        tps = rho[s].mean(0) * world.capacity_tps
        stats[pol.name] = {
            "rho": rho[s].mean(0).tolist(),
            "k": k[s].mean(0).tolist(),
            "share": (tps / tps.sum()).tolist(),
        }
        print(
            f"{pol.name:16s} surge mean rho {np.round(rho[s].mean(0), 2)} "
            f"capacity factor {np.round(k[s].mean(0), 3)} share {np.round(tps / tps.sum(), 2)}"
        )
    axes[0].legend(fontsize=7, ncol=3)
    axes[-1].set_xlabel("time (s)")
    fig.suptitle(f"ipl_surge-v1 seed {seed}: gateway utilisation (shaded: surge)")
    fig.tight_layout()
    fig.savefig(out / "herding_ipl.png", dpi=120)
    (out / "herding.json").write_text(json.dumps(stats))
