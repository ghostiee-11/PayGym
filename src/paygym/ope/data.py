"""Logged routing data for OPE, from a PayGym run or from a user's own Parquet log (BYOL).

Schema (docs/byol.md). Required: `action` (gateway index or name), `outcome` (0/1) and
`propensity` (logging probability of the chosen gateway). Context: `issuer`, `method`
(codes or names). Optional: `amount`, `ts`, `attempt_no` (only first attempts are used when
present), `eligible_mask` (list of 0/1 per gateway; all eligible when absent).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

REQUIRED = ("action", "outcome", "propensity")
CONTEXT = ("issuer", "method")


class SchemaError(ValueError):
    pass


@dataclass(frozen=True)
class Logged:
    issuer: NDArray[np.int64]
    method: NDArray[np.int64]
    action: NDArray[np.int64]
    reward: NDArray[np.float64]
    pscore: NDArray[np.float64]  # NaN where the log has no propensity
    eligible: NDArray[np.bool_]  # (n, G)
    ts: NDArray[np.float64]
    gateways: list[str]
    pvec: NDArray[np.float64] | None = None  # (n, G) logging probabilities, when logged

    def __len__(self) -> int:
        return len(self.action)

    @property
    def cell(self) -> NDArray[np.int64]:
        return self.issuer * (int(self.method.max()) + 1) + self.method


def from_run(result, first_only: bool = True) -> Logged:
    """A PayGym RunResult; needs `eligible_mask`, which runs log when G is 32 or less."""
    log = result.log
    keep = log["attempt_no"] == 1 if first_only else np.ones(len(log["ts"]), bool)
    g = result.world.n_gateways
    elig = log["eligible_mask"][keep] if "eligible_mask" in log else np.ones((keep.sum(), g), bool)
    return Logged(
        log["issuer"][keep], log["method"][keep], log["action"][keep],
        log["outcome"][keep].astype(np.float64), log["propensity"][keep].astype(np.float64),
        elig, log["ts"][keep], [f"G{i}" for i in range(g)],
        log["propensity_vec"][keep].astype(np.float64) if "propensity_vec" in log else None,
    )  # fmt: skip


def _codes(
    col: np.ndarray, name: str, labels: list[str] | None = None
) -> tuple[np.ndarray, list[str]]:
    if np.issubdtype(col.dtype, np.integer):
        if (col < 0).any():
            raise SchemaError(f"column {name!r} has negative codes")
        return col.astype(np.int64), labels or [str(i) for i in range(int(col.max()) + 1)]
    uniq, inv = np.unique(col.astype(str), return_inverse=True)
    return inv.astype(np.int64).reshape(-1), list(uniq)


def from_parquet(path: str | Path, first_only: bool = True) -> Logged:
    import pyarrow.parquet as pq

    t = pq.read_table(path)
    cols = set(t.column_names)
    missing = [c for c in (*REQUIRED, *CONTEXT) if c not in cols]
    if missing:
        raise SchemaError(f"{path}: missing columns {missing}; see docs/byol.md")
    keep = np.ones(t.num_rows, bool)
    if first_only and "attempt_no" in cols:
        keep = np.asarray(t["attempt_no"]) == 1

    def col(name: str) -> np.ndarray:
        return np.asarray(t[name].to_numpy(zero_copy_only=False))[keep]

    outcome = col("outcome").astype(np.float64)
    if not np.isin(outcome, (0.0, 1.0)).all():
        raise SchemaError("`outcome` must be 0 or 1")
    pscore = np.asarray(t["propensity"].to_numpy(zero_copy_only=False), dtype=np.float64)[keep]
    action, gateways = _codes(col("action"), "action")
    if "eligible_mask" in cols:
        elig = np.array([np.asarray(x, bool) for x in col("eligible_mask")])
        if elig.shape[1] < len(gateways):
            raise SchemaError("`eligible_mask` is shorter than the number of gateways")
        gateways += [str(i) for i in range(len(gateways), elig.shape[1])]
    else:
        elig = np.ones((len(action), len(gateways)), bool)
    if not elig[np.arange(len(action)), action].all():
        raise SchemaError("some logged actions are marked ineligible in `eligible_mask`")
    ts = col("ts").astype(np.float64) if "ts" in cols else np.arange(len(action), dtype=np.float64)
    pvec = None
    if "propensity_vec" in cols:
        pvec = np.array([np.asarray(x, np.float64) for x in col("propensity_vec")])
        if pvec.shape != elig.shape:
            raise SchemaError("`propensity_vec` must have one entry per gateway")
    return Logged(
        _codes(col("issuer"), "issuer")[0], _codes(col("method"), "method")[0], action,
        outcome, pscore, elig, ts, gateways, pvec,
    )  # fmt: skip
