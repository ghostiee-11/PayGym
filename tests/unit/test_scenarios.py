import pytest

from paygym import scenarios
from paygym.scenarios.solve import static_sr_excl_user

# Bump the scenario version, never this table, when a resolved config changes.
FROZEN = {
    "cold_start-v1": "cde67bbcda98220b",
    "fee_change-v1": "b59cd80b049852a6",
    "flapping-v1": "c8ee18f23ca09307",
    "herding-v1": "355d54294c186050",
    "ipl_surge-v1": "43a287de31e38ab7",
    "issuer_outage-v1": "8ecd5967dd01170f",
    "sensitivity-v1": "ea2afac40fb0f88c",
    "slow_drift-v1": "596e516c361e0333",
    "upi_api_surge-v1": "e159f13b54aa531a",
}


def test_resolved_configs_are_frozen():
    assert {i: scenarios.config_hash(scenarios.load(i)) for i in scenarios.ids()} == FROZEN


def test_every_scenario_builds_with_calibrated_issuers():
    for i in scenarios.ids():
        w = scenarios.make(i)
        assert w.n_issuers == 20 and abs(w.issuer_weights.sum() - 1) < 1e-9


def test_unknown_id_and_overrides():
    with pytest.raises(KeyError, match="known"):
        scenarios.load("nope-v1")
    cfg = scenarios.load("ipl_surge-v1", traffic={"base_tps": 5.0})
    assert cfg["traffic"] == {
        "base_tps": 5.0,
        "surge": scenarios.load("ipl_surge-v1")["traffic"]["surge"],
    }


def test_ipl_levels_reproduce_the_published_shape():
    cfg = scenarios.load("ipl_surge-v1")
    w = scenarios.make("ipl_surge-v1")
    pts = {t: v for t, v in cfg["events"][0]["points"]}
    got = [static_sr_excl_user(w, 0, pts[t]) for t in (1110, 1155, 1200)]
    assert got == pytest.approx([0.985, 0.95, 0.92], abs=5e-4)
