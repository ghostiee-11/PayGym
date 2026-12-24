"""paygym command line: data fetch, data verify, calibrate."""

from __future__ import annotations

import argparse
import datetime
from pathlib import Path

RAW = Path("data/raw")
MANIFEST = Path("data/npci_manifest.csv")
FIT_LAST_MONTH = "2025-12"  # D-13o


def _fetch(_: argparse.Namespace) -> None:
    from paygym.calibration import status

    for p in status.fetch(RAW / "status"):
        print("saved", p)
    print("NPCI files are downloaded by hand in a browser; see data/SOURCES.md (D-13p).")


def _verify(_: argparse.Namespace) -> None:
    from paygym.calibration import npci

    tables = npci.load_all(RAW / "npci", MANIFEST)
    print(f"npci: {len(tables)} months match the manifest and parse")


def _calibrate(args: argparse.Namespace) -> None:
    import yaml

    from paygym.calibration import npci, status

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tables = npci.load_all(RAW / "npci", MANIFEST)
    fit_months = {t.month for t in tables if t.month <= FIT_LAST_MONTH}
    rows = status.parse_all(RAW / "status")
    status.write_table(rows, Path("data/processed/outages.csv"))
    for name, doc in (
        ("params", npci.params(tables, fit_months)),
        ("outages", status.report(rows)),
    ):
        path = out / f"{name}-{args.date}.yaml"
        path.write_text(yaml.safe_dump(doc, sort_keys=False))
        print("wrote", path)


def _target(text: str) -> dict:
    import yaml

    path = Path(text)
    return yaml.safe_load(path.read_text() if path.exists() else text)


def _ope(args: argparse.Namespace) -> None:
    import numpy as np

    from paygym.ope import plan
    from paygym.ope.ci import estimate, estimate_all
    from paygym.ope.data import from_parquet
    from paygym.ope.estimators import Feedback
    from paygym.ope.models import fit_q, target_probs

    d = from_parquet(args.logs)
    target = _target(args.target)
    q = fit_q(d)
    pe = target_probs(target, d.eligible)
    print(f"{len(d)} first attempts, {d.eligible.shape[1]} gateways, target {target}")
    if args.action == "plan" or plan.is_deterministic(d) or not np.isfinite(d.pscore).all():
        diag = plan.diagnose(d, target)
        print(
            f"\nThe log has no usable propensities (deterministic router), so importance-"
            f"weighted estimates are impossible. Identifiable share of traffic for this "
            f"target: {diag['identifiable_share']:.1%} by cell (the reward model has data), "
            f"{1 - (plan.unsupported_mass(d, target) or 0.0):.1%} per decision (the router could "
            "have made the target's choice)."
        )
        for c in diag["unidentifiable_cells"][:15]:
            print(f"  unidentifiable: issuer {c['issuer']}, method {c['method']}, "
                  f"{c['traffic_share']:.1%} of traffic")  # fmt: skip
        dm = estimate(Feedback(d.action, d.reward, np.ones(len(d)), pe, q), "dm")
        print(f"\nDM (model-based, no unbiasedness guarantee): {dm.value:.4f} "
              f"[{dm.lo:.4f}, {dm.hi:.4f}]")  # fmt: skip
        print(
            f"\nExploration plan for a 95% DR interval {args.ci_width * 100:.2f} pp wide. "
            f"Assumes gateways the log never tried are {args.gap * 100:.1f} pp worse than "
            f"the chosen one (--gap); the log cannot tell."
        )
        print("  eps    rows needed    days needed    success-rate cost (pp)")
        for r in plan.plan(d, target, args.ci_width, gap=args.gap):
            print(f"  {r['eps']:<5}  {r['rows_needed']:>11,.0f}  {r['days_needed']:>13.1f}"
                  f"  {r['sr_cost_pp']:>12.3f}")  # fmt: skip
        return
    est, n_eff = estimate_all(Feedback(d.action, d.reward, d.pscore, pe, q), args.ci)
    miss = plan.unsupported_mass(d, target)
    if miss is None:
        miss = 1 - plan.diagnose(d, target)["identifiable_share"]  # cell-level lower bound
    if miss > 0.001:
        print(
            f"\nWARNING: {miss:.1%} of the target's choices fall on gateways the logger gave "
            "zero probability. Importance-weighted estimates (IPS, SNIPS) miss that share; DR "
            "relies on the reward model there. Log a uniform exploration floor to fix it.\n"
        )
    print(f"effective sample size {n_eff:,.0f} of {len(d):,}\n")
    print(f"  {'estimator':13s} {'value':>8s}   95% CI ({args.ci})")
    for e in est:
        print(f"  {e.name:13s} {e.value:8.4f}   [{e.lo:.4f}, {e.hi:.4f}]")


def _sample(args: argparse.Namespace) -> None:
    from paygym import scenarios
    from paygym.attemptlog import write
    from paygym.env.engine import run
    from paygym.policies.bandits import EpsilonGreedy

    w = scenarios.make("slow_drift-v1", horizon_s=args.seconds)
    d = write(run(w, EpsilonGreedy(0.1), seed=0), args.out, "slow_drift-v1")
    print("wrote", d / "attempts.parquet")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="paygym")
    sub = ap.add_subparsers(required=True)
    data = sub.add_parser("data").add_subparsers(required=True)
    data.add_parser("fetch", help="download public status feeds").set_defaults(fn=_fetch)
    data.add_parser("verify", help="check NPCI files against the manifest").set_defaults(fn=_verify)
    cal = sub.add_parser("calibrate", help="fit issuer and outage parameters")
    cal.add_argument("--out", default="src/paygym/calibration/snapshots")
    cal.add_argument("--date", default=datetime.date.today().isoformat())
    cal.set_defaults(fn=_calibrate)
    ope = sub.add_parser("ope", help="off-policy evaluation of a target on your own logs")
    ope.add_argument("action", nargs="?", choices=["estimate", "plan"], default="estimate")
    ope.add_argument("--logs", required=True, help="attempts Parquet file (docs/byol.md)")
    ope.add_argument("--target", required=True, help="target policy YAML file or inline YAML")
    ope.add_argument("--ci", choices=["bootstrap", "bernstein"], default="bootstrap")
    ope.add_argument("--ci-width", type=float, default=0.003, help="plan: full CI width")
    ope.add_argument("--gap", type=float, default=0.01, help="plan: assumed SR gap of untried")
    ope.set_defaults(fn=_ope)
    smp = sub.add_parser("sample", help="write a sample attempt log for trying `paygym ope`")
    smp.add_argument("--out", default="out/sample")
    smp.add_argument("--seconds", type=float, default=300.0)
    smp.set_defaults(fn=_sample)
    args = ap.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    main()
