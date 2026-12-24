"""Versioned scenario registry (docs/scenarios/).

A scenario is `<name>-v<k>.yaml` in this folder, deep-merged over `_common.yaml`, with
calibrated values filled in from the snapshot named by `calibrated_on`. Resolved configs
are frozen by hash in tests: any change to a scenario's behaviour needs a new version.
"""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Any

import yaml

HERE = Path(__file__).parent
SNAPSHOTS = HERE.parent / "calibration" / "snapshots"


def ids() -> list[str]:
    return sorted(p.stem for p in HERE.glob("*-v*.yaml"))


def _merge(base: dict[str, Any], over: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(base)
    for k, v in over.items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def _calibrate(cfg: dict[str, Any]) -> dict[str, Any]:
    date = cfg["calibrated_on"]
    iss = cfg["issuers"]
    if iss.pop("from_calibration", False):
        snap = yaml.safe_load((SNAPSHOTS / f"params-{date}.yaml").read_text())
        banks = snap["issuers"]
        iss.update(
            n=len(banks),
            names=[b["bank"] for b in banks],
            weights=[b["weight"] for b in banks],
            bd=[b["bd"] for b in banks],
            td=[b["td"] for b in banks],
        )
    gw = cfg["gateways"]
    if gw.pop("regime_from_calibration", False):
        sim = yaml.safe_load((SNAPSHOTS / f"outages-{date}.yaml").read_text())["simulator"]
        gw["regime_rates"] = {**sim["regime_rates"], **gw.get("regime_rates", {})}
        gw.setdefault("regime_hold_sigma", sim["regime_hold_sigma"])
    return cfg


def load(scenario_id: str, **overrides: Any) -> dict[str, Any]:
    """Resolved config for a scenario id; keyword overrides are deep-merged last (sweeps)."""
    path = HERE / f"{scenario_id}.yaml"
    if not path.exists():
        raise KeyError(f"unknown scenario {scenario_id!r}; known: {', '.join(ids())}")
    common = yaml.safe_load((HERE / "_common.yaml").read_text())
    cfg = _merge(common, yaml.safe_load(path.read_text()))
    cfg["id"] = scenario_id
    return _merge(_calibrate(cfg), overrides)


def config_hash(cfg: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:16]


def make(scenario_id: str, **overrides: Any):  # -> World (import kept lazy)
    from paygym.env.world import World

    return World.from_config(load(scenario_id, **overrides))
