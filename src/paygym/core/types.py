"""Data contract between the engine and policies (docs/design.md section 7)."""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]
BoolArray = NDArray[np.bool_]


class FailureCode(IntEnum):
    """Outcome codes. Only gateway-caused failures can be avoided by routing (D-08, D-13g)."""

    SUCCESS = 0
    # Gateway-caused: depends on the chosen gateway.
    GATEWAY_ERROR = 1
    TIMEOUT = 2
    # Issuer or network technical (bank down, UPI switch down): same for every gateway.
    ISSUER_DOWN = 3
    # User-caused: same for every gateway.
    INSUFFICIENT_FUNDS = 4
    USER_ABANDON = 5
    WRONG_PIN = 6
    RISK_DECLINE = 7


GATEWAY_CAUSED = frozenset({FailureCode.GATEWAY_ERROR, FailureCode.TIMEOUT})
USER_CAUSED = frozenset(
    {
        FailureCode.INSUFFICIENT_FUNDS,
        FailureCode.USER_ABANDON,
        FailureCode.WRONG_PIN,
        FailureCode.RISK_DECLINE,
    }
)


@dataclass(frozen=True)
class ContextBatch:
    """The n transactions to route in one bucket."""

    ts: FloatArray
    txn_id: IntArray
    order_id: IntArray
    attempt_no: IntArray
    issuer: IntArray
    method: IntArray
    amount: FloatArray
    eligible: BoolArray  # shape (n, G)

    def __len__(self) -> int:
        return len(self.txn_id)


@dataclass(frozen=True)
class Decision:
    action: IntArray  # shape (n,)
    propensity: FloatArray  # shape (n, G), rows sum to 1, zero where ineligible
    propensity_se: FloatArray | None = None  # Monte Carlo standard error (D-24)


@dataclass(frozen=True)
class FeedbackBatch:
    """Outcomes that matured since the last call. Never contains unmatured outcomes."""

    txn_id: IntArray
    action: IntArray
    outcome: BoolArray
    failure_code: IntArray
    latency_ms: FloatArray
    ts: FloatArray
    matured_ts: FloatArray

    def __len__(self) -> int:
        return len(self.txn_id)


class InvalidDecisionError(ValueError):
    """A policy returned an action or propensities that break the contract."""


def validate_decision(ctx: ContextBatch, d: Decision, atol: float = 1e-9) -> None:
    n, g = ctx.eligible.shape
    if d.action.shape != (n,) or d.propensity.shape != (n, g):
        raise InvalidDecisionError(
            f"expected action shape {(n,)} and propensity shape {(n, g)}, "
            f"got {d.action.shape} and {d.propensity.shape}"
        )
    if n == 0:
        return
    if d.action.min() < 0 or d.action.max() >= g:
        raise InvalidDecisionError(f"action out of range [0, {g})")
    chosen_ok = ctx.eligible[np.arange(n), d.action]
    if not chosen_ok.all():
        bad = ctx.txn_id[~chosen_ok][:5].tolist()
        raise InvalidDecisionError(f"ineligible action chosen for txn_id {bad}")
    if (d.propensity[~ctx.eligible] != 0).any():
        raise InvalidDecisionError("propensity must be zero on ineligible gateways")
    if (d.propensity < 0).any():
        raise InvalidDecisionError("propensity must be non-negative")
    off = np.abs(d.propensity.sum(axis=1) - 1) > atol
    if off.any():
        bad = ctx.txn_id[off][:5].tolist()
        raise InvalidDecisionError(f"propensities must sum to 1, not for txn_id {bad}")
