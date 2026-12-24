"""Write an evaluation as JSON, Markdown, HTML and regret figures (P2)."""

from __future__ import annotations

import html
import json
import math
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from paygym.evaluate import Result

COLUMNS = [  # metric, header, scale, digits
    ("sr_excl_user", "SR excl. user %", 100, 2),
    ("sr_order", "order SR %", 100, 2),
    ("regret_pp", "regret vs oracle (pp)", 1, 3),
    ("regret_static_pp", "regret vs static best (pp)", 1, 3),
    ("sr_degraded", "SR in degradation %", 100, 2),
    ("exploration_cost_pp", "exploration cost (pp)", 1, 3),
    ("hhi", "HHI", 1, 2),
]


def _fmt(m: float, lo: float, hi: float, scale: float, d: int) -> str:
    if math.isnan(m):
        return "n/a"
    if math.isnan(lo):
        return f"{m * scale:.{d}f}"
    return f"{m * scale:.{d}f} [{lo * scale:.{d}f}, {hi * scale:.{d}f}]"


def tables(res: Result, baseline: str) -> list[tuple[str, list[str], list[list[str]]]]:
    """Per scenario: title, header, rows."""
    out = []
    scen = list(dict.fromkeys(r["scenario"] for r in res.rows))
    pols = list(dict.fromkeys(r["policy"] for r in res.rows))
    for s in scen:
        head = ["policy"] + [h for _, h, _, _ in COLUMNS]
        body = []
        for p in pols:
            row = [p]
            for metric, _, scale, d in COLUMNS:
                ci = next(x for x in res.summary(metric) if x["scenario"] == s and x["policy"] == p)
                row.append(_fmt(ci["mean"], ci["lo"], ci["hi"], scale, d))
            body.append(row)
        out.append((f"{s}: mean [95% CI] over seeds", head, body))
        if baseline in pols:
            head = [
                "policy",
                f"SR excl. user minus {baseline} (pp)",
                f"regret minus {baseline} (pp)",
            ]
            body = []
            for p in pols:
                if p == baseline:
                    continue
                a = res.paired(s, p, baseline, "sr_excl_user")
                b = res.paired(s, p, baseline, "regret_pp")
                body.append([p, _fmt(a["mean"], a["lo"], a["hi"], 100, 3),
                             _fmt(b["mean"], b["lo"], b["hi"], 1, 3)])  # fmt: skip
            out.append((f"{s}: paired per-seed differences against {baseline}", head, body))
    return out


def figure(res: Result, scenario: str, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from paygym.evaluate import mean_ci

    fig, ax = plt.subplots(figsize=(7.5, 3.4))
    for p in dict.fromkeys(r["policy"] for r in res.rows if r["scenario"] == scenario):
        curves = [
            r["regret_curve"] for r in res.rows if r["scenario"] == scenario and r["policy"] == p
        ]
        c = np.vstack(curves)
        t = np.arange(1, c.shape[1] + 1)
        ci = np.array([mean_ci(c[:, j]) for j in range(c.shape[1])]) if len(c) > 1 else None
        line = ax.plot(t, c.mean(axis=0), label=p)[0]
        if ci is not None:
            ax.fill_between(t, ci[:, 1], ci[:, 2], color=line.get_color(), alpha=0.15, lw=0)
    ax.set_xlabel("time (s)")
    ax.set_ylabel("cumulative regret (expected successes)")
    ax.set_title(f"{scenario}: regret against the dynamic oracle")
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def _md(title: str, head: list[str], body: list[list[str]]) -> str:
    lines = [f"### {title}", "", "| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    lines += ["| " + " | ".join(r) + " |" for r in body]
    return "\n".join(lines) + "\n"


def _html(title: str, head: list[str], body: list[list[str]]) -> str:
    th = "".join(f"<th>{html.escape(h)}</th>" for h in head)
    trs = "".join("<tr>" + "".join(f"<td>{html.escape(c)}</td>" for c in r) + "</tr>" for r in body)
    return f"<h3>{html.escape(title)}</h3><table><tr>{th}</tr>{trs}</table>"


def write(res: Result, out: str | Path, baseline: str = "static_priority") -> str:
    """Write results.json, report.md, report.html and regret_<scenario>.png; returns the md path."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = [
        {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in r.items()}
        for r in res.rows
    ]
    (out / "results.json").write_text(json.dumps(rows))
    seeds = sorted({r["seed"] for r in res.rows})
    intro = (
        f"# PayGym evaluation\n\n{len(seeds)} seeds per scenario. Intervals are 95% t-intervals "
        "over seeds; differences are paired per seed (common random numbers). Regret is in "
        "percentage points of first-attempt expected success.\n"
    )
    md, body_html = [intro], []
    for s in dict.fromkeys(r["scenario"] for r in res.rows):
        figure(res, s, out / f"regret_{s}.png")
        md.append(f"## {s}\n\n![regret](regret_{s}.png)\n")
        body_html.append(f"<h2>{html.escape(s)}</h2><img src='regret_{s}.png'>")
        for t, h, b in tables(res, baseline):
            if t.startswith(f"{s}:"):
                md.append(_md(t, h, b))
                body_html.append(_html(t, h, b))
    (out / "report.md").write_text("\n".join(md))
    style = "body{font-family:sans-serif;max-width:1100px;margin:auto}td,th{padding:2px 8px}"
    (out / "report.html").write_text(
        f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>PayGym evaluation</title>"
        f"<style>{style}</style></head><body>{''.join(body_html)}</body></html>"
    )
    return str(out / "report.md")
