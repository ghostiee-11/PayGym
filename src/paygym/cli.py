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
    args = ap.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    main()
