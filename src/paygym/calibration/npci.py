"""NPCI UPI remitter-bank statistics: parse, fit, validate (D-13b, D-13n, D-13o).

Raw files come from data/raw/npci/ and are checked against data/npci_manifest.csv. NPCI
tables are never committed (D-13e); only the fitted parameters are.
"""

from __future__ import annotations

import csv
import hashlib
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

REQUIRED = {
    "bank": ("upiremitterbanks", "upiremittermembers", "remitterbanks", "upiremitterbank"),
    "volume_mn": ("totalvolumeinmn",),
    "approved": ("approved",),
    "bd": ("bd",),
    "td": ("td",),
}
SUM_TOLERANCE = 0.002  # Approved + BD + TD may differ from 100% by rounding (edge case #46)


class NpciFormatError(ValueError):
    pass


def _key(h: Any) -> str:
    return re.sub(r"[^a-z]", "", str(h).lower())


def canonical_bank(name: str) -> str:
    """Normalised bank id: case, punctuation and legal suffixes removed (edge case #45)."""
    s = re.sub(r"[^a-z0-9 ]", " ", name.lower().replace("&", " and "))
    words = [w for w in s.split() if w not in {"ltd", "limited", "the"}]
    return " ".join(words)


def _num(v: Any) -> float:
    if isinstance(v, (int, float)):
        return float(v)
    s = str(v).strip().replace(",", "")
    return float(s[:-1]) / 100.0 if s.endswith("%") else float(s)


@dataclass
class MonthTable:
    month: str
    bank: list[str]
    volume_mn: np.ndarray
    approved: np.ndarray
    bd: np.ndarray
    td: np.ndarray


def parse_rows(rows: list[tuple[Any, ...]], month: str) -> MonthTable:
    """Parse one sheet's rows. Columns are found by header name, never by position."""
    hdr_i = next((i for i, r in enumerate(rows) if any(_key(c) == "approved" for c in r)), None)
    if hdr_i is None:
        raise NpciFormatError(f"{month}: no header row with an 'Approved %' column")
    keys = [_key(c) for c in rows[hdr_i]]
    col: dict[str, int] = {}
    for name, accepted in REQUIRED.items():
        hits = [i for i, k in enumerate(keys) if k in accepted]
        if len(hits) != 1:
            raise NpciFormatError(f"{month}: expected one '{name}' column, found {len(hits)}")
        col[name] = hits[0]
    out: dict[str, list[Any]] = {k: [] for k in REQUIRED}
    for r in rows[hdr_i + 1 :]:
        if r[col["bank"]] in (None, ""):
            break
        out["bank"].append(canonical_bank(str(r[col["bank"]])))
        for k in ("volume_mn", "approved", "bd", "td"):
            out[k].append(_num(r[col[k]]))
    t = MonthTable(
        month, out["bank"], *(np.array(out[k]) for k in ("volume_mn", "approved", "bd", "td"))
    )
    # Percent numbers, not fractions: judged on Approved (~90) since TD alone can be < 1.5.
    if t.approved.max() > 1.5:
        t.approved, t.bd, t.td = t.approved / 100.0, t.bd / 100.0, t.td / 100.0
    off = np.abs(t.approved + t.bd + t.td - 1.0) > SUM_TOLERANCE
    if off.any():
        raise NpciFormatError(f"{month}: Approved+BD+TD is not 100% for {np.array(t.bank)[off]}")
    return t


def parse_file(path: Path, month: str) -> MonthTable:
    import openpyxl  # optional dependency: paygym[calibrate]

    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    sheet = next(
        (ws for ws in wb.worksheets if "beneficiary" not in ws.title.lower()), wb.worksheets[0]
    )
    rows = [tuple(r) for r in sheet.iter_rows(values_only=True)]
    wb.close()
    return parse_rows(rows, month)


def load_all(raw_dir: Path, manifest: Path) -> list[MonthTable]:
    """Parse every month in the manifest after checking its SHA-256."""
    tables = []
    with open(manifest, newline="") as fh:
        for row in csv.DictReader(fh):
            path = raw_dir / row["file"]
            if not path.exists():
                raise FileNotFoundError(f"{path} missing; see data/SOURCES.md to download it")
            if hashlib.sha256(path.read_bytes()).hexdigest() != row["sha256"]:
                raise ValueError(f"{path}: SHA-256 does not match the manifest")
            tables.append(parse_file(path, row["month"]))
    return tables


@dataclass
class BankFit:
    bank: str
    weight: float  # share of fit-window volume among the selected banks
    bd: float
    td: float
    bd_sd: float  # month-to-month standard deviation in the fit window
    td_sd: float


def fit(tables: list[MonthTable], fit_months: set[str], top_n: int = 20) -> list[BankFit]:
    """Volume-weighted mean BD and TD per bank over the fit months; the top_n banks by volume."""
    acc: dict[str, list[tuple[float, float, float]]] = {}
    for t in tables:
        if t.month not in fit_months:
            continue
        for b, v, bd, td in zip(t.bank, t.volume_mn, t.bd, t.td, strict=True):
            acc.setdefault(b, []).append((v, bd, td))
    full = [b for b, xs in acc.items() if len(xs) == len(fit_months)]  # gaps are not filled
    ranked = sorted(full, key=lambda b: -sum(x[0] for x in acc[b]))[:top_n]
    total = sum(sum(x[0] for x in acc[b]) for b in ranked)
    fits = []
    for b in ranked:
        a = np.array(acc[b])
        w = a[:, 0] / a[:, 0].sum()
        fits.append(
            BankFit(
                b,
                float(a[:, 0].sum() / total),
                float(w @ a[:, 1]),
                float(w @ a[:, 2]),
                float(a[:, 1].std()),
                float(a[:, 2].std()),
            )
        )
    return fits


def validate(
    tables: list[MonthTable], fits: list[BankFit], months: set[str], demean: bool = False
) -> dict[str, float]:
    """Error of predicted approval (1 - BD - TD) against the given months, in percentage points.

    demean=True removes each month's volume-weighted shift first, so only the cross-bank
    structure is scored; the shift itself is the drift the simulator models separately.
    """
    by_bank = {f.bank: f for f in fits}
    errs, vols = [], []
    for t in tables:
        if t.month not in months:
            continue
        idx = [i for i, b in enumerate(t.bank) if b in by_bank]
        pred = np.array([1 - by_bank[t.bank[i]].bd - by_bank[t.bank[i]].td for i in idx])
        ap, v = t.approved[idx], t.volume_mn[idx]
        if demean:
            pred = pred + v @ (ap - pred) / v.sum()
        errs.append(np.abs(pred - ap) * 100)
        vols.append(v)
    e, w = np.concatenate(errs), np.concatenate(vols)
    return {
        "n": float(len(e)),
        "weighted_mae_pp": float(w @ e / w.sum()),
        "median_pp": float(np.median(e)),
        "p90_pp": float(np.quantile(e, 0.9)),
        "max_pp": float(e.max()),
    }


def noise_floor_pp(fits: list[BankFit]) -> float:
    """Volume-weighted month-to-month SD of approval: the best any static fit can do."""
    return float(sum(f.weight * np.hypot(f.bd_sd, f.td_sd) for f in fits) * 100)


def params(tables: list[MonthTable], fit_months: set[str], top_n: int = 20) -> dict[str, Any]:
    """Fitted issuer parameters plus fit and held-out errors, ready to dump as YAML."""
    fits = fit(tables, fit_months, top_n)
    held = {t.month for t in tables} - fit_months
    err = {
        name: {k: round(v, 4) for k, v in validate(tables, fits, ms, dm).items()}
        for name, ms, dm in (
            ("fit", fit_months, False),
            ("fit_demeaned", fit_months, True),
            ("held_out", held, False),
            ("held_out_demeaned", held, True),
        )
        if ms
    }
    return {
        "source": "NPCI UPI ecosystem statistics, remitter banks (data/npci_manifest.csv)",
        "fit_months": [min(fit_months), max(fit_months)],
        "held_out_months": [min(held), max(held)] if held else [],
        "noise_floor_pp": round(noise_floor_pp(fits), 4),
        "errors_pp": err,
        "issuers": [
            {
                "bank": f.bank,
                "weight": round(f.weight, 5),
                "bd": round(f.bd, 5),
                "td": round(f.td, 5),
                "bd_sd": round(f.bd_sd, 5),
                "td_sd": round(f.td_sd, 5),
            }
            for f in fits
        ],
    }


if __name__ == "__main__":
    import sys

    import yaml

    ts = load_all(Path("data/raw/npci"), Path("data/npci_manifest.csv"))
    out = params(ts, {t.month for t in ts if t.month <= "2025-12"})
    Path(sys.argv[1]).write_text(yaml.safe_dump(out, sort_keys=False))
