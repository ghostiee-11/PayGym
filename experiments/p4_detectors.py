"""P4 detector benchmark (RQ3): do Bayesian change-point detectors beat the SR-window
threshold at an equal false-alarm rate?

    uv run python experiments/p4_detectors.py [seeds] [out]
    uv run python experiments/p4_detectors.py merge <out>

Streams: every gateway that gets traffic, as (successes, attempts excluding user-caused
failures) per 1 s bucket of matured outcomes. Flapping and fee change run a uniform router
at full traffic (so every gateway is watched); IPL runs static priority (all traffic on G0,
the router the scenario is built around) at a tenth of the traffic. Truth: a gateway is
degraded when its state is not healthy or its offset is at or below -1 logit (D-65); each
episode's onset moves back to the start of the offset ramp that led into it, and its end is
a recovery. An alarm within TOL buckets after a change detects it; other alarms are false.
Writes <out>/detectors.json, and with merge docs/results/detectors.md and detectors_roc.png.
"""

import json
import pickle
import sys
from pathlib import Path

import numpy as np

from paygym import scenarios
from paygym.core.types import USER_CAUSED
from paygym.detectors import BOCPD, CUSUM, PageHinkley, SRWindowDetector, run, score
from paygym.env.engine import run as simulate
from paygym.metrics import DEGRADED_LOGIT
from paygym.policies.baselines import StaticPriority, UniformRandom

DET_S = 1.0  # detector bucket, seconds
TOL = 60  # buckets
WARMUP = 10
# Equal tuning budget: a threshold grid and one shape parameter with three values each.
SHAPES = {
    "bocpd": ("recent", [3, 10, 30]),
    "cusum": ("drift", [0.25, 0.5, 1.0]),
    "page_hinkley": ("delta", [0.005, 0.01, 0.02]),
    "sr_window": ("window", [5, 10, 30]),
}
THRESHOLDS = {
    "bocpd": [0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.8, 0.9, 0.95, 0.99, 0.999],
    "cusum": list(np.geomspace(2, 200, 15)),
    "page_hinkley": list(np.geomspace(0.02, 5, 15)),
    "sr_window": list(np.geomspace(0.005, 0.3, 15)),
}
KINDS = [  # change types, weighted equally in the tuning objective
    ("ipl_surge-v1", True, "IPL onset"),
    ("ipl_surge-v1", False, "IPL recovery"),
    ("flapping-v1", True, "flap onset"),
    ("flapping-v1", False, "flap recovery"),
]
IPL = {"bucket_s": 0.5, "traffic": {"base_tps": 50.0},
       "gateways": {"capacity_tps": [750, 125, 125, 125, 125, 125]}}  # fmt: skip
SETUPS = {  # scenario: (overrides, router, gateways watched; None = all with traffic)
    "flapping-v1": ({}, UniformRandom, None),
    "fee_change-v1": ({}, UniformRandom, None),
    "ipl_surge-v1": (IPL, StaticPriority, [0]),  # G1 and G2 get only G0's retries
}


def make(name: str, shape: float, threshold: float):
    cls = {"cusum": CUSUM, "page_hinkley": PageHinkley, "sr_window": SRWindowDetector}[name]
    return cls(threshold, warmup=WARMUP, **{SHAPES[name][0]: shape})


def streams(scen: str, seed: int) -> list[dict]:
    ov, pol, watch = SETUPS[scen]
    r = simulate(scenarios.make(scen, **ov), pol(), seed)
    log, p, w = r.log, r.paths, r.world
    nb = int(np.ceil(w.horizon_s / DET_S))
    b = np.minimum((log["matured_ts"] // DET_S).astype(np.int64), nb - 1)
    keep = ~np.isin(log["failure_code"], [int(c) for c in USER_CAUSED])
    per = int(round(DET_S / w.bucket_s))
    out = []
    for g in watch or range(w.n_gateways):
        m = keep & (log["action"] == g)
        n = np.bincount(b[m], minlength=nb).astype(float)
        if n.sum() == 0:
            continue
        k = np.bincount(b[m], log["outcome"][m].astype(float), minlength=nb)
        off = p.gw_offset[: nb * per, g].reshape(nb, per).mean(axis=1)
        bad = (p.gw_state[: nb * per, g] != 0).reshape(nb, per).mean(axis=1) > 0.5
        bad |= off <= DEGRADED_LOGIT
        edges = np.flatnonzero(np.diff(bad.astype(int))) + 1
        changes, onset = [], [bool(bad[e]) for e in edges]
        for e in edges:
            if bad[e]:  # onset: walk back over the ramp that led into it
                while e > 0 and off[e - 1] > off[e] + 1e-9 and not bad[e - 1]:
                    e -= 1
            changes.append(int(e))
        out.append({"scenario": scen, "seed": seed, "gateway": g, "k": k, "n": n,
                    "changes": changes, "onset": onset, "busy": bad})  # fmt: skip
    return out


def bocpd_alarms(stat: np.ndarray, h: float) -> np.ndarray:
    above = np.r_[True, stat > h]  # BOCPD starts above any threshold (all mass on r = 0)
    return np.flatnonzero(above[1:] & ~above[:-1])


def evaluate(ss: list[dict]) -> list[dict]:
    rows = []
    for s in ss:
        d, stats = BOCPD(), {w: [] for w in SHAPES["bocpd"][1]}
        for a, b in zip(s["k"], s["n"], strict=True):
            d.stat(a, b)  # one posterior pass serves every `recent` window
            cs = np.exp(d.logp).cumsum()
            for w in stats:
                stats[w].append(cs[min(w, len(cs) - 1)])
        for name, (_, shapes) in SHAPES.items():
            for shape in shapes:
                for h in THRESHOLDS[name]:
                    if name == "bocpd":
                        al = bocpd_alarms(np.array(stats[shape]), h)
                    else:
                        al = run(make(name, shape, h), s["k"], s["n"])
                    res = score(al, s["changes"], len(s["n"]), TOL, s["busy"])
                    rows.append({
                        "scenario": s["scenario"], "seed": s["seed"], "gateway": s["gateway"],
                        "detector": name, "shape": float(shape), "threshold": float(h),
                        "hours": len(s["n"]) * DET_S / 3600,
                        "false_alarms": res["false_alarms"], "delays": res["delays"],
                        "onset": s["onset"],
                    })  # fmt: skip
    return rows


def summarise(rows: list[dict]) -> list[dict]:
    """One entry per detector configuration: false alarms per gateway-hour, and per change
    kind the delays found and the mean delay with a miss counted as TOL."""
    groups: dict[tuple, list[dict]] = {}
    for r in rows:
        groups.setdefault((r["detector"], r["shape"], r["threshold"]), []).append(r)
    out = []
    for (name, shape, h), rs in groups.items():
        e = {"detector": name, "shape": shape, "threshold": h}
        e["fa"] = sum(r["false_alarms"] for r in rs) / sum(r["hours"] for r in rs)
        means = []
        for scen, onset, label in KINDS:
            ds = [d for r in rs if r["scenario"] == scen
                  for d, o in zip(r["delays"], r["onset"], strict=True) if o == onset]  # fmt: skip
            e[label] = ds
            means.append(np.mean([TOL if d is None else d for d in ds]))
        e["objective"] = float(np.mean(means))
        out.append(e)
    return out


def paired(rows: list[dict], e: dict, ref: dict) -> str:
    """IPL onset delay of configuration e minus ref, paired by seed, a miss counting TOL."""

    def onset(c):
        key = (c["detector"], c["shape"], c["threshold"])
        out = {}
        for r in rows:
            if (
                r["scenario"] == "ipl_surge-v1"
                and (r["detector"], r["shape"], r["threshold"]) == key
            ):
                d = [d for d, o in zip(r["delays"], r["onset"], strict=True) if o][0]
                out[r["seed"]] = TOL if d is None else d
        return out

    a, b = onset(e), onset(ref)
    x = np.array([a[s] - b[s] for s in sorted(a)], dtype=float)
    half = 2.262 * x.std(ddof=1) / len(x) ** 0.5  # t(0.975, 9): 10 seeds
    return f"{x.mean():+.1f} [{x.mean() - half:+.1f}, {x.mean() + half:+.1f}]"


def frontier(es: list[dict], key: str) -> list[dict]:
    """Configurations no other beats on both false alarms and `key`."""
    best, out = np.inf, []
    for e in sorted(es, key=lambda e: (e["fa"], e[key])):
        if e[key] < best:
            best = e[key]
            out.append(e)
    return out


def write_md(rows: list[dict], out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    es = summarise(rows)
    for e in es:
        ds = e["IPL onset"]
        e["ipl_onset_mean"] = float(np.mean([TOL if d is None else d for d in ds]))
    seeds = sorted({r["seed"] for r in rows})
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    for name in SHAPES:
        mine = [e for e in es if e["detector"] == name]
        for a, key in zip(ax, ["objective", "ipl_onset_mean"], strict=True):
            f = frontier(mine, key)
            a.plot([e["fa"] for e in f], [e[key] for e in f], "o-", ms=3, label=name)
    labels = ["mean delay over change kinds (s, miss = 60)", "IPL onset delay (s, miss = 60)"]
    for a, yl in zip(ax, labels, strict=True):
        a.set_xscale("symlog", linthresh=0.1)
        a.set_xlabel("false alarms per gateway-hour")
        a.set_ylabel(yl)
    ax[0].legend()
    fig.tight_layout()
    fig.savefig("docs/results/detectors_roc.png", dpi=120)

    def cell(ds):
        found = [d for d in ds if d is not None]
        med = f"{np.median(found):.0f}" if found else "-"
        return f"{med} ({len(found)}/{len(ds)})"

    lines = [
        "# Detector benchmark (RQ3)\n",
        f"Generated by `experiments/p4_detectors.py`: {len(seeds)} seeds; streams of every "
        "gateway with traffic in flapping-v1 and fee_change-v1 (uniform router, full traffic) "
        "and G0 in ipl_surge-v1 (static priority, a tenth of the traffic); 1 s buckets of "
        "matured outcomes, user-caused failures excluded. A change is a degradation onset "
        "(moved back to the start of its ramp) or a recovery; an alarm within 60 s after one "
        "detects it. Alarms during a degradation are redundant, not false; all others are "
        "false. Equal tuning budget: each detector has a threshold grid and one shape "
        f"parameter with three values ({', '.join(f'{k} {v[0]}' for k, v in SHAPES.items())}). "
        "At each false-alarm budget, each detector takes the configuration with the lowest "
        "mean delay over the four change kinds, weighted equally, a miss counting 60 s. Cells "
        "give the median delay in seconds and (detected / changes).\n",
        "![ROC](detectors_roc.png)\n",
    ]
    for budget in (0.5, 2.0, 10.0):
        lines += [
            f"## At most {budget:g} false alarms per gateway-hour\n",
            "| detector | shape | threshold | false alarms / h | mean delay (s) | "
            + " | ".join(k[2] for k in KINDS)
            + " | IPL onset minus SR-window (s, paired 95% CI) |",
            "|---|---|---|---|---|" + "---|" * (len(KINDS) + 1),
        ]
        chosen = {}
        for name in SHAPES:
            ok = [e for e in es if e["detector"] == name and e["fa"] <= budget]
            if ok:
                chosen[name] = min(ok, key=lambda e: e["objective"])
        ref = chosen.get("sr_window")
        for name, (shape_name, _) in SHAPES.items():
            if name not in chosen:
                lines.append(f"| {name} | none within budget |" + " |" * (len(KINDS) + 4))
                continue
            e = chosen[name]
            vs = paired(rows, e, ref) if ref and name != "sr_window" else "-"
            lines.append(
                f"| {name} | {shape_name} {e['shape']:g} | {e['threshold']:.3g} | {e['fa']:.2f} "
                f"| {e['objective']:.1f} | "
                + " | ".join(cell(e[k[2]]) for k in KINDS)
                + f" | {vs} |"
            )
        lines.append("")
    (Path("docs/results/detectors.md")).write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    if sys.argv[1:2] == ["merge"]:
        out = Path(sys.argv[2])
        write_md(json.loads((out / "detectors.json").read_text()), out)
        sys.exit()
    seeds = range(int(sys.argv[1]) if len(sys.argv) > 1 else 10)
    out = Path(sys.argv[2] if len(sys.argv) > 2 else "out/p4_detectors")
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for scen in SETUPS:
        for seed in seeds:
            cache = out / f"streams_{scen}_{seed}.pkl"
            if not cache.exists():
                cache.write_bytes(pickle.dumps(streams(scen, seed)))
            rows += evaluate(pickle.loads(cache.read_bytes()))
            print(scen, seed, flush=True)
    (out / "detectors.json").write_text(json.dumps(rows, default=float))
    write_md(rows, out)
