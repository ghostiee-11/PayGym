"""P4 sensitivity sweep: how stable is the policy ranking when one weakly sourced
parameter moves? Kendall's tau between each grid point's ranking and the default's.

    uv run --extra gbt python experiments/p4_sweep.py <param> <index> [seeds] [out]
    uv run python experiments/p4_sweep.py points            (JSON list for the CI matrix)
    uv run python experiments/p4_sweep.py merge <dir>

Base: sensitivity-v1 at a tenth of the traffic (base 50 tps, 0.5 s buckets, as in P3).
Score: expected first-attempt success (ground truth, paired across policies by CRN).
Writes <out>/<param>-<index>.json; merge writes docs/results/sensitivity.md and the
heatmap docs/results/sensitivity_tau.png.
"""

import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np

from paygym import scenarios
from paygym.env.engine import run
from paygym.policies.bandits import (
    BOCPDGatedTS,
    DiscountedTS,
    EpsilonGreedy,
    PooledTS,
    SlidingWindowUCB,
)
from paygym.policies.baselines import StaticPriority
from paygym.policies.contextual import GreedyGBT, LinTS, LinUCB
from paygym.policies.sr_window import SRWindow

POLICIES = [StaticPriority, SRWindow, EpsilonGreedy, SlidingWindowUCB, DiscountedTS, PooledTS,
            BOCPDGatedTS, LinUCB, LinTS, GreedyGBT]  # fmt: skip
BASE_TPS, HORIZON = 50.0, 1800.0
# One parameter at a time; DEFAULT is each grid's index of the base value. The last two are
# the weakest-sourced (D-13h, edge case 47), so they get the finest grids.
GRID = {
    "outage_logit": [-0.5, -1.0, -2.0, -3.0, -5.0],
    "outage_s": [30, 120, 300, 600, 900],
    "delay_scale": [0.25, 0.5, 1.0, 2.0, 4.0],
    "n_gateways": [3, 4, 6, 10, 20],
    "capacity_share": [None, 1.0, 0.8, 0.6, 0.4],
    "interaction_sd": [0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5],
    "blips_per_hour": [0.0, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0],
}
DEFAULT = {"outage_logit": 2, "outage_s": 2, "delay_scale": 2, "n_gateways": 2,
           "capacity_share": 0, "interaction_sd": 2, "blips_per_hour": 0}  # fmt: skip
BLIP_S = 10.0


def overrides(param: str, value) -> dict:
    v = {k: GRID[k][i] for k, i in DEFAULT.items()} | {param: value}
    n = int(v["n_gateways"])
    cap = [1e9] * n
    if v["capacity_share"] is not None:
        cap[0] = v["capacity_share"] * BASE_TPS
    lat = np.linspace(700, 1000, n) * v["delay_scale"]
    depth, end = v["outage_logit"], 600.0 + v["outage_s"]
    events = [{"kind": "gateway_offset", "gateway": 0, "points": [[600.0, depth], [end, depth]]}]
    rng = np.random.default_rng(7)  # blip times are part of the world, fixed across seeds
    for g in range(n):
        t = rng.exponential(3600 / v["blips_per_hour"]) if v["blips_per_hour"] else np.inf
        while t < HORIZON - BLIP_S:
            events.append({"kind": "gateway_state", "gateway": g, "state": "down",
                           "start": float(t), "end": float(t + BLIP_S)})  # fmt: skip
            t += rng.exponential(3600 / v["blips_per_hour"])
    return {
        "bucket_s": 0.5,
        "traffic": {"base_tps": BASE_TPS},
        "interaction_sd": v["interaction_sd"],
        "gateways": {
            "n": n,
            "base_sr": list(np.linspace(0.99, 0.96, n)),
            "fees": {"pct": list(np.linspace(0.020, 0.016, n))},
            "latency": {"median_ms": list(lat), "sigma": 0.5},
            "capacity_tps": cap,
        },
        "delay": {
            "timeout_s": [x * v["delay_scale"] for x in (30, 120, 120, 60, 30)],
            "pending_median_s": 60.0 * v["delay_scale"],
        },
        "events": events,
    }


def point(param: str, index: int, seeds: range) -> list[dict]:
    value = GRID[param][index]
    rows = []
    for cls in POLICIES:
        for seed in seeds:
            r = run(scenarios.make("sensitivity-v1", **overrides(param, value)), cls(), seed)
            first = r.log["attempt_no"] == 1
            rows.append({
                "param": param, "index": index, "value": value, "policy": cls.name,
                "seed": seed, "success": float(r.gt["gt_p_success"][first].mean()),
            })  # fmt: skip
        print(param, value, cls.name, flush=True)
    return rows


def kendall_tau(a: list[float], b: list[float]) -> float:
    s = sum(np.sign(a[i] - a[j]) * np.sign(b[i] - b[j]) for i, j in combinations(range(len(a)), 2))
    return float(s / (len(a) * (len(a) - 1) / 2))


def write_md(rows: list[dict]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = [c.name for c in POLICIES]
    seeds = sorted({r["seed"] for r in rows})

    def means(param, index):
        return [np.mean([r["success"] for r in rows if (r["param"], r["index"], r["policy"])
                         == (param, index, p)]) for p in names]  # fmt: skip

    ref = means("outage_logit", DEFAULT["outage_logit"])  # every grid's default is one world
    taus = {p: [kendall_tau(ref, means(p, i)) for i in range(len(g))] for p, g in GRID.items()}
    keep = [j for j, n in enumerate(names) if n != "static_priority"]  # the adaptive policies

    def tau_adaptive(p, i):
        m = means(p, i)
        return kendall_tau([ref[j] for j in keep], [m[j] for j in keep])

    taus_ad = {p: [tau_adaptive(p, i) for i in range(len(g))] for p, g in GRID.items()}
    width = max(len(g) for g in GRID.values())
    heat = np.full((len(GRID), width), np.nan)
    for k, p in enumerate(GRID):
        heat[k, : len(taus[p])] = taus[p]
    fig, ax = plt.subplots(figsize=(8, 4))
    im = ax.imshow(heat, vmin=-1, vmax=1, cmap="RdBu")
    for k, p in enumerate(GRID):
        for i, t in enumerate(taus[p]):
            ax.text(i, k, f"{t:.2f}\n{GRID[p][i]}", ha="center", va="center", fontsize=7)
    ax.set_yticks(range(len(GRID)), list(GRID))
    ax.set_xticks([])
    fig.colorbar(im, label="Kendall tau with the default ranking")
    fig.tight_layout()
    fig.savefig("docs/results/sensitivity_tau.png", dpi=120)

    pts = [t for ts in taus.values() for t in ts]
    stable = np.mean([t >= 0.7 for t in pts])
    stable_ad = np.mean([t >= 0.7 for ts in taus_ad.values() for t in ts])
    lines = [
        "# Sensitivity sweep (P4)\n",
        f"Generated by `experiments/p4_sweep.py`: {len(seeds)} seeds per point, world "
        "sensitivity-v1 at a tenth of the traffic, one parameter moved at a time from the "
        "default (bold). Score: expected first-attempt success. Kendall tau compares each "
        f"point's ranking of the {len(names)} policies with the default ranking. "
        "Policies run with their default hyperparameters (the equal tuning budget is a "
        "separate step).\n",
        f"Points with tau at least 0.7: {stable:.0%} of {len(pts)} (exit criterion: 80%); "
        f"{stable_ad:.0%} among the {len(keep)} adaptive policies (static priority left "
        "out).\n",
        "![tau heatmap](sensitivity_tau.png)\n",
        "## Default ranking\n",
        "| rank | policy | expected first-attempt success |",
        "|---|---|---|",
    ]
    order = np.argsort(ref)[::-1]
    lines += [f"| {k + 1} | {names[i]} | {ref[i]:.4f} |" for k, i in enumerate(order)]
    lines.append("")
    for p, g in GRID.items():
        lines += [f"## {p}\n", "| policy | " + " | ".join(
            f"**{v}**" if i == DEFAULT[p] else str(v) for i, v in enumerate(g)) + " |",
            "|---|" + "---|" * len(g)]  # fmt: skip
        ms = [means(p, i) for i in range(len(g))]
        ranks = [np.argsort(np.argsort(m)[::-1]) + 1 for m in ms]
        for j, name in enumerate(names):
            lines.append(f"| {name} | " + " | ".join(
                f"{ms[i][j]:.4f} ({ranks[i][j]})" for i in range(len(g))) + " |")  # fmt: skip
        lines += ["| Kendall tau | " + " | ".join(f"{t:.2f}" for t in taus[p]) + " |",
                  "| tau, adaptive only | " + " | ".join(f"{t:.2f}" for t in taus_ad[p]) + " |",
                  ""]  # fmt: skip
    Path("docs/results/sensitivity.md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    if sys.argv[1:2] == ["points"]:
        print(json.dumps([f"{p}:{i}" for p, g in GRID.items() for i in range(len(g))]))
        sys.exit()
    if sys.argv[1:2] == ["merge"]:
        files = sorted(Path(sys.argv[2]).rglob("*.json"))
        write_md([r for f in files for r in json.loads(f.read_text())])
        sys.exit()
    param, index = sys.argv[1], int(sys.argv[2])
    seeds = range(int(sys.argv[3]) if len(sys.argv) > 3 else 5)
    out = Path(sys.argv[4] if len(sys.argv) > 4 else "out/p4_sweep")
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{param}-{index}.json").write_text(json.dumps(point(param, index, seeds)))
