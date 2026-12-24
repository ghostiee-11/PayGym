import copy

import pytest

TINY = {
    "id": "tiny-v1",
    "world_seed": 7,
    "horizon_s": 60.0,
    "bucket_s": 0.1,
    "gateways": {
        "n": 3,
        "base_sr": [0.98, 0.95, 0.90],
        "capacity_tps": 1e9,
        "regime_rates": {},
        "drift": {"theta": 0.01, "sigma": 0.0},
    },
    "issuers": {"n": 4, "bd": [0.1, 0.05, 0.2, 0.08], "td": 0.002},
    "interaction_sd": 0.0,
    "traffic": {"base_tps": 200.0},
    "retry": {"prob": 0.0},
}


@pytest.fixture
def tiny():
    return copy.deepcopy(TINY)
