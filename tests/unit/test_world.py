import numpy as np

from paygym.env.world import UPI_METHODS, World, sample_paths


def streams(seed=0):
    names = ["regimes", "issuer_regimes", "drift"]
    gens = [np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(3)]
    return dict(zip(names, gens, strict=True))


def test_world_seed_fixes_world(tiny):
    tiny["interaction_sd"] = 0.5
    a, b = World.from_config(tiny), World.from_config(tiny)
    assert np.array_equal(a.b_int, b.b_int)
    tiny["world_seed"] = 8
    assert not np.array_equal(a.b_int, World.from_config(tiny).b_int)


def test_npci_mapping(tiny):
    w = World.from_config(tiny)
    assert np.allclose(w.p_user[:, UPI_METHODS[0]], [0.1, 0.05, 0.2, 0.08])
    # P(issuer-technical failure) = TD, so the conditional rate is TD / (1 - BD).
    assert np.allclose(w.issuer_fail_base * (1 - np.array([0.1, 0.05, 0.2, 0.08])), 0.002)


def test_scripted_events_hit_their_window(tiny):
    tiny["events"] = [
        {"kind": "gateway_state", "gateway": 1, "state": "down", "start": 10, "end": 20},
        {"kind": "gateway_offset", "gateway": 0, "points": [[30, 0.0], [40, -2.0]]},
        {"kind": "issuer_state", "issuer": 2, "state": "down", "start": 5, "end": 6},
    ]
    w = World.from_config(tiny)
    p = sample_paths(w, streams())
    assert np.isneginf(p.gw_offset[100:200, 1]).all()
    assert np.isfinite(p.gw_offset[:100, 1]).all() and np.isfinite(p.gw_offset[200:, 1]).all()
    assert p.gw_offset[300, 0] > p.gw_offset[399, 0] > -2.0
    assert (p.issuer_fail[50:60, 2] == w.issuer_fail_down).all()
    assert p.issuer_fail[61, 2] == w.issuer_fail_base[2]
