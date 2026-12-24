"""Public status-page incidents: fetch, parse, fit outage durations (D-13c, D-13d).

Raw feeds go to data/raw/status/ (git-ignored). The derived incident table
(data/processed/outages.csv) and the fitted parameters are committed with attribution.
"""

from __future__ import annotations

import csv
import json
import math
import re
import urllib.request
import xml.etree.ElementTree as ET
from datetime import datetime
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any

import numpy as np

FEEDS = {
    "juspay": ("rss", "https://status.juspay.in/history.rss"),
    "worldpay": ("statuspage", "https://status.worldpay.com/api/v2/incidents.json"),
    "gocardless": ("statuspage", "https://www.gocardless-status.com/api/v2/incidents.json"),
}
# Edge case #49: only components that carry live payments count as gateway outages.
PRODUCTION = {"juspay": {"api", "payment page", "sdk"}}
FIELDS: tuple[str, ...] = (
    "provider",
    "id",
    "started_at",
    "duration_min",
    "impact",
    "components",
    "production",
)


def fetch(raw_dir: Path) -> list[Path]:
    raw_dir.mkdir(parents=True, exist_ok=True)
    out = []
    for name, (kind, url) in FEEDS.items():
        req = urllib.request.Request(url, headers={"User-Agent": "paygym-calibration"})
        with urllib.request.urlopen(req, timeout=30) as r:
            p = raw_dir / f"{name}.{'rss' if kind == 'rss' else 'json'}"
            p.write_bytes(r.read())
            out.append(p)
    return out


def _minutes(text: str) -> float:
    """'2 days, 10 hours and 4 minutes' -> 3484.0"""
    unit = {"day": 1440, "hour": 60, "minute": 1, "second": 1 / 60}
    hits = re.findall(r"(\d+)\s*(day|hour|minute|second)s?", text)
    if not hits:
        raise ValueError(f"unreadable duration: {text!r}")
    return float(sum(int(n) * unit[u] for n, u in hits))


def _ts(s: str) -> datetime:
    return datetime.fromisoformat(s.replace("Z", "+00:00"))  # 'Z' needs Python 3.11+


def _is_production(provider: str, components: list[str]) -> bool:
    allow = PRODUCTION.get(provider)
    return allow is None or any(c.lower() in allow for c in components)


def parse_rss(text: str, provider: str) -> list[dict[str, Any]]:
    """Instatus history feed: one item per notice, fields as 'Key: value' lines."""
    rows = []
    for it in ET.fromstring(text).iter("item"):
        desc = it.findtext("description") or ""
        f = dict(re.findall(r"^\s*(Type|Duration|Affected Components): *(.*?)\s*$", desc, re.M))
        if f.get("Type") != "Incident":
            continue  # maintenance notices are planned, not outages
        comps = [c.strip() for c in f.get("Affected Components", "").split(",") if c.strip()]
        rows.append(
            {
                "provider": provider,
                "id": it.findtext("link") or it.findtext("guid") or "",
                "started_at": parsedate_to_datetime(it.findtext("pubDate") or "").isoformat(),
                "duration_min": _minutes(f["Duration"]),
                "impact": "",
                "components": ";".join(comps),
                "production": _is_production(provider, comps),
            }
        )
    return rows


def parse_statuspage(text: str, provider: str) -> list[dict[str, Any]]:
    """Atlassian Statuspage /api/v2/incidents.json; unresolved incidents are dropped."""
    rows = []
    for i in json.loads(text)["incidents"]:
        if not i.get("resolved_at"):
            continue
        start = _ts(i.get("started_at") or i["created_at"])
        end = _ts(i["resolved_at"])
        comps = [c["name"] for c in i.get("components") or []]
        rows.append(
            {
                "provider": provider,
                "id": i["id"],
                "started_at": start.isoformat(),
                "duration_min": round((end - start).total_seconds() / 60, 2),
                "impact": i.get("impact") or "",
                "components": ";".join(comps),
                "production": _is_production(provider, comps),
            }
        )
    return rows


def parse_all(raw_dir: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for name, (kind, _) in FEEDS.items():
        text = (raw_dir / f"{name}.{'rss' if kind == 'rss' else 'json'}").read_text()
        rows += parse_rss(text, name) if kind == "rss" else parse_statuspage(text, name)
    return sorted(rows, key=lambda r: (r["provider"], r["started_at"]))


def write_table(rows: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, FIELDS)
        w.writeheader()
        w.writerows(rows)


def ks_uniform(u: np.ndarray) -> tuple[float, float]:
    """One-sample KS statistic against U(0,1) and its asymptotic p-value.

    Parameters are fitted from the same data, so the p-value is conservative (Lilliefors).
    """
    u = np.sort(u)
    n = len(u)
    i = np.arange(1, n + 1)
    d = float(max((i / n - u).max(), (u - (i - 1) / n).max()))
    lam = (math.sqrt(n) + 0.12 + 0.11 / math.sqrt(n)) * d
    p = 2 * sum((-1) ** (k - 1) * math.exp(-2 * k * k * lam * lam) for k in range(1, 101))
    return d, float(min(max(p, 0.0), 1.0))


def fit_durations(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Per-provider exponential and lognormal duration fits, with KS checks pooled by PIT.

    The simulator's CTMC holds each regime for an exponential time, so the exponential
    KS check is the one that decides whether that assumption matches public incidents.
    """
    prod = [r for r in rows if r["production"] and float(r["duration_min"]) > 0]
    by: dict[str, np.ndarray] = {}
    for r in prod:
        by.setdefault(r["provider"], np.array([]))
        by[r["provider"]] = np.append(by[r["provider"]], float(r["duration_min"]))
    logs = np.concatenate([np.log(d) for d in by.values()])
    resid = np.concatenate([np.log(d) - np.log(d).mean() for d in by.values()])
    dof = len(logs) - len(by)
    sigma = float(math.sqrt(resid @ resid / dof)) if dof > 0 else float("nan")
    u_exp = np.concatenate([1 - np.exp(-d / d.mean()) for d in by.values()])
    u_ln = np.array([0.5 * math.erfc(-z / (sigma * math.sqrt(2))) for z in resid])
    providers = {}
    for p, d in by.items():
        days = _span_days([r for r in prod if r["provider"] == p])
        providers[p] = {
            "n": len(d),
            "span_days": round(days, 1),
            "incidents_per_day": round(len(d) / days, 4) if days else None,
            "median_min": round(float(np.median(d)), 2),
            "mean_min": round(float(d.mean()), 2),
            "lognormal_mu": round(float(np.log(d).mean()), 4),
        }
    d_exp, p_exp = ks_uniform(u_exp)
    d_ln, p_ln = ks_uniform(u_ln)
    return {
        "n": len(logs),
        "lognormal_sigma_pooled": round(sigma, 4),
        "ks_exponential": {"d": round(d_exp, 4), "p": round(p_exp, 4)},
        "ks_lognormal": {"d": round(d_ln, 4), "p": round(p_ln, 4)},
        "providers": providers,
    }


def _span_days(rows: list[dict[str, Any]]) -> float:
    ts = sorted(datetime.fromisoformat(r["started_at"]) for r in rows)
    return (ts[-1] - ts[0]).total_seconds() / 86400 if len(ts) > 1 else 0.0


def regime_params(fitd: dict[str, Any], provider: str = "juspay") -> dict[str, Any]:
    """Gateway regime settings from one provider's rate and mean, with the pooled sigma.

    Juspay is the only Indian gateway with public history, so it sets frequency and mean;
    the other providers only inform the tail shape through the pooled sigma.
    """
    p = fitd["providers"][provider]
    return {
        "from": provider,
        "regime_rates": {
            "healthy_to_degraded": p["incidents_per_day"] / 86400,
            "degraded_to_healthy": 1 / (p["mean_min"] * 60),
        },
        "regime_hold_sigma": [0.0, fitd["lognormal_sigma_pooled"], 0.0],
    }


if __name__ == "__main__":
    import sys

    import yaml

    raw = Path("data/raw/status")
    if "--fetch" in sys.argv:
        fetch(raw)
    rows = parse_all(raw)
    write_table(rows, Path("data/processed/outages.csv"))
    fitd = fit_durations(rows)
    out = {
        "source": "Public status pages: " + ", ".join(u for _, u in FEEDS.values()),
        "dropped_zero_duration": sum(1 for r in rows if r["production"] and not r["duration_min"]),
        "durations": fitd,
        "simulator": regime_params(fitd),
    }
    Path(sys.argv[1]).write_text(yaml.safe_dump(out, sort_keys=False))
