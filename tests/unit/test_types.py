import numpy as np
import pytest

from paygym.core.types import ContextBatch, Decision, InvalidDecisionError, validate_decision


def ctx(eligible):
    e = np.array(eligible, dtype=bool)
    n = e.shape[0]
    z = np.zeros(n)
    i = np.arange(n, dtype=np.int64)
    return ContextBatch(z, i, i, i * 0 + 1, i * 0, i * 0, z + 100.0, e)


def test_valid_decision_passes():
    c = ctx([[True, True], [True, False]])
    validate_decision(c, Decision(np.array([1, 0]), np.array([[0.5, 0.5], [1.0, 0.0]])))


@pytest.mark.parametrize(
    "action, prop, msg",
    [
        ([0, 1], [[0.5, 0.5], [0.0, 1.0]], "ineligible action"),
        ([0, 0], [[0.5, 0.5], [0.5, 0.5]], "zero on ineligible"),
        ([0, 0], [[0.6, 0.6], [1.0, 0.0]], "sum to 1"),
        ([0, 2], [[0.5, 0.5], [1.0, 0.0]], "out of range"),
        ([0], [[1.0, 0.0]], "shape"),
    ],
)
def test_invalid_decisions_raise(action, prop, msg):
    c = ctx([[True, True], [True, False]])
    with pytest.raises(InvalidDecisionError, match=msg):
        validate_decision(c, Decision(np.array(action), np.array(prop)))
