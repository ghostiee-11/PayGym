"""Parquet attempt log and ground truth (D-38, docs/design.md section 10).

Named `attemptlog` so it does not shadow the standard library's `logging`.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from paygym.env.engine import RunResult

SCHEMA_VERSION = "v1"


def _column(x: np.ndarray) -> pa.Array:
    if x.ndim == 2:
        return pa.FixedSizeListArray.from_arrays(pa.array(x.ravel()), x.shape[1])
    return pa.array(x)


def _table(cols: dict[str, np.ndarray], meta: dict[str, str]) -> pa.Table:
    t = pa.table({k: _column(v) for k, v in cols.items()})
    return t.replace_schema_metadata({**meta, "paygym_schema": SCHEMA_VERSION})


def run_dir(root: str | Path, scenario: str, seed: int) -> Path:
    return Path(root) / f"scenario={scenario}" / f"run={seed}"


def write(result: RunResult, root: str | Path, scenario: str) -> Path:
    """Write attempts.parquet and ground_truth.parquet; returns the run directory."""
    d = run_dir(root, scenario, result.seed)
    d.mkdir(parents=True, exist_ok=True)
    meta = {"scenario": scenario, "seed": str(result.seed), "policy": result.policy}
    attempts = {"run_id": np.full(len(result.log["txn_id"]), result.seed), **result.log}
    pq.write_table(_table(attempts, meta), d / "attempts.parquet")
    p = result.paths
    gt = {
        "bucket": np.arange(len(p.season)),
        "season": p.season,
        "gw_offset": p.gw_offset,
        "gw_state": p.gw_state.astype(np.int8),
        "issuer_fail": p.issuer_fail,
        "network_fail": p.network_fail,
        "load_tps": result.load_tps,
    }
    pq.write_table(_table(gt, meta), d / "ground_truth.parquet")
    pq.write_table(_table(dict(result.gt), meta), d / "ground_truth_attempts.parquet")
    return d


def read(path: str | Path) -> pa.Table:
    t = pq.read_table(path)
    found = (t.schema.metadata or {}).get(b"paygym_schema", b"").decode()
    if found != SCHEMA_VERSION:
        raise ValueError(f"{path}: schema {found!r}, expected {SCHEMA_VERSION!r}")
    return t
