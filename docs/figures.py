"""Regenerate the figures and numbers in docs/calibration.md and the scenario cards.

    uv run python docs/figures.py            # all (needs local NPCI files, data/SOURCES.md)
    uv run python docs/figures.py scenarios  # scenario plots only

NPCI figures show model errors only, never NPCI's own per-bank values (D-13e).
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from paygym import scenarios  # noqa: E402
from paygym.calibration import npci, status  # noqa: E402
from paygym.core.types import FailureCode  # noqa: E402
from paygym.env.engine import run  # noqa: E402
from paygym.policies.baselines import StaticPriority  # noqa: E402

OUT = Path("docs/img")


def npci_errors() -> None:
    tables = npci.load_all(Path("data/raw/npci"), Path("data/npci_manifest.csv"))
    fit_m = {t.month for t in tables if t.month <= "2025-12"}
    fits = {f.bank: f for f in npci.fit(tables, fit_m)}
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2), sharey=True)
    for ax, demean in zip(axes, (False, True), strict=True):
        for name, ms in (
            ("fit months", fit_m),
            ("held-out months", {t.month for t in tables} - fit_m),
        ):
            errs = []
            for t in tables:
                if t.month not in ms:
                    continue
                idx = [i for i, b in enumerate(t.bank) if b in fits]
                pred = np.array([1 - fits[t.bank[i]].bd - fits[t.bank[i]].td for i in idx])
                ap, v = t.approved[idx], t.volume_mn[idx]
                if demean:
                    pred = pred + v @ (ap - pred) / v.sum()
                errs.append((pred - ap) * 100)
            ax.hist(np.concatenate(errs), bins=40, range=(-8, 8), alpha=0.6, label=name)
        ax.set_title("each month's shift removed" if demean else "raw")
        ax.set_xlabel("predicted minus actual approval (pp)")
    axes[0].set_ylabel("bank-months")
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(OUT / "npci_errors.png", dpi=120)


def outage_cdf() -> None:
    rows = [r for r in status.parse_all(Path("data/raw/status")) if r["production"]]
    rows = [r for r in rows if float(r["duration_min"]) > 0]
    fitd = status.fit_durations(rows)
    sig = fitd["lognormal_sigma_pooled"]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.2))
    for ax, (p, pf) in zip(axes, fitd["providers"].items(), strict=True):
        d = np.sort([float(r["duration_min"]) for r in rows if r["provider"] == p])
        x = np.geomspace(max(d.min() / 3, 0.1), d.max() * 3, 200)
        ax.step(d, np.arange(1, len(d) + 1) / len(d), where="post", label=f"{p} (n={len(d)})")
        z = (np.log(x) - pf["lognormal_mu"]) / sig
        ax.plot(x, [0.5 * math.erfc(-v / math.sqrt(2)) for v in z], label="lognormal")
        ax.plot(x, 1 - np.exp(-x / pf["mean_min"]), "--", label="exponential, same mean")
        ax.set_xscale("log")
        ax.set_xlabel("duration (min)")
        ax.legend(fontsize=7)
    axes[0].set_ylabel("CDF")
    fig.tight_layout()
    fig.savefig(OUT / "outage_durations.png", dpi=120)


def issuer_check() -> None:
    """The engine reproduces the fitted per-bank BD and TD it was given."""
    w = scenarios.make("issuer_outage-v1", horizon_s=600.0)
    log = run(w, StaticPriority(), seed=0).log
    code, iss, m, a = (log[k] for k in ("failure_code", "issuer", "method", "attempt_no"))
    upi = np.isin(m, [1, 2]) & (a == 1)
    user = code >= int(FailureCode.INSUFFICIENT_FUNDS)
    td = code == int(FailureCode.ISSUER_DOWN)
    z_bd, z_td = [], []
    for i in range(w.n_issuers):
        k = upi & (iss == i)
        pb, pt = w.p_user[i, 1], w.issuer_fail_base[i]
        z_bd.append((user[k].mean() - pb) / math.sqrt(pb * (1 - pb) / k.sum()))
        n = (k & ~user).sum()
        z_td.append((td[k & ~user].mean() - pt) / math.sqrt(pt * (1 - pt) / n))
    print(
        f"engine vs fitted, 20 banks: max |z| BD {np.abs(z_bd).max():.2f}, "
        f"TD {np.abs(z_td).max():.2f}"
    )


def scenario_plots() -> None:
    for sid in scenarios.ids():
        r = run(scenarios.make(sid), StaticPriority(), seed=1)
        w, log, gt = r.world, r.log, r.gt
        keep = 1 - w.p_user[log["issuer"], log["method"]]
        win = 10.0
        b = (log["ts"] // win).astype(np.int64)
        sr = np.bincount(b, gt["gt_p_success"]) / np.maximum(np.bincount(b, keep), 1e-12)
        best = np.bincount(b, gt["gt_p_best"]) / np.maximum(np.bincount(b, keep), 1e-12)
        t = (np.arange(len(sr)) + 0.5) * win
        fig, ax = plt.subplots(figsize=(7, 2.8))
        ax.plot(t, best * 100, label="best eligible gateway (oracle per attempt)")
        ax.plot(t, sr * 100, label="static routing")
        ax.set_xlabel("time (s)")
        ax.set_ylabel("true SR excl. user (%)")
        ax.set_title(sid)
        ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(OUT / f"scenario_{sid}.png", dpi=120)
        plt.close(fig)
        print(sid, f"static mean {np.average(sr, weights=np.bincount(b)) * 100:.2f}%")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    if sys.argv[1:] != ["scenarios"]:
        npci_errors()
        outage_cdf()
        issuer_check()
    scenario_plots()
