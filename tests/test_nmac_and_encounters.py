import numpy as np
import pytest

from nmac_sim.encounters import DAY, build_encounter, export_states_csv, monte_carlo_suite, named_suite, replicate
from nmac_sim.harness import SimConfig, baseline_outcome
from nmac_sim.nmac import NMACVolume, nmac_check

SPHERE = NMACVolume.sphere(1.0)


def truth(enc, volume=SPHERE):
    return baseline_outcome(enc, SimConfig(nmac=volume))


@pytest.mark.parametrize("psi", [10, 45, 90, 130, 150])
@pytest.mark.parametrize("ma,mb", [(0.0, 0.0), (2.0, 0.0), (-3.0, 1.0), (0.0, 2.5)])
def test_designed_miss_is_the_true_miss(psi, ma, mb):
    enc = build_encounter("t", "x", 700, psi, ma, mb, 2 * DAY)
    out = truth(enc)
    designed = np.hypot(ma, mb)
    assert out["tca_ok"]
    assert abs(out["miss_km"] - designed) < 0.01 + 0.005 * designed


@pytest.mark.parametrize("miss,expected", [(0.0, True), (0.5, True), (0.97, True),
                                           (1.03, False), (2.0, False), (10.0, False)])
def test_sphere_nmac_detection_boundary(miss, expected):
    enc = build_encounter("t", "x", 700, 90, miss, 0.0, 2 * DAY)
    assert truth(enc)["nmac"] is expected


def test_ellipsoid_differs_from_sphere():
    enc = build_encounter("t", "x", 700, 90, 2.5, 0.0, 2 * DAY)   # 2.5 km along e_a
    assert truth(enc, NMACVolume.sphere(1.0))["nmac"] is False
    # 3 km semi-axes along T and N: e_a at 90 deg crossing is (T+N)/sqrt2, normalized distance 0.83
    assert truth(enc, NMACVolume.ellipsoid(0.2, 3.0, 3.0))["nmac"] is True
    # a tiny radial semi-axis excludes a radial offset even though the sphere would not
    enc2 = build_encounter("t", "x", 700, 90, 0.0, 0.5, 2 * DAY)
    assert truth(enc2, NMACVolume.sphere(1.0))["nmac"] is True
    assert truth(enc2, NMACVolume.ellipsoid(0.2, 3.0, 3.0))["nmac"] is False


def test_nmac_check_time_matches_tca_for_a_sphere():
    enc = build_encounter("t", "x", 700, 60, 0.4, 0.0, 2 * DAY)
    res = nmac_check(enc.rp0, enc.vp0, enc.rs0, enc.vs0, enc.t_tca_s, SPHERE)
    assert res.nmac and abs(res.t_min - enc.t_tca_s) < 1.0


def test_named_suite_truth_matches_declared_families():
    suite = named_suite(SPHERE, n_noise=1)
    cfg = SimConfig(nmac=SPHERE)
    seen = set()
    for e in suite:
        out = baseline_outcome(e, cfg)
        assert out["tca_ok"], e.name
        if e.family == "must_resolve":
            assert out["nmac"], e.name
        if e.family == "must_not_alert":
            assert not out["nmac"], e.name
        seen.add(e.family)
    assert seen == {"must_resolve", "must_not_alert", "marginal"}


def test_named_suite_scales_with_volume_and_replicates():
    a = named_suite(NMACVolume.sphere(1.0), n_noise=3)
    b = named_suite(NMACVolume.sphere(2.0), n_noise=3)
    assert len(a) == len(b) == 15 * 3
    assert len({e.name for e in a}) == len(a)
    assert len({e.seed for e in a}) == len(a)
    ja = next(e for e in a if e.name.startswith("just_outside_90deg"))
    jb = next(e for e in b if e.name.startswith("just_outside_90deg"))
    assert np.isclose(jb.params["miss_a_km"], 2 * ja.params["miss_a_km"])


def test_monte_carlo_is_reproducible_and_has_a_useful_nmac_fraction():
    s1 = monte_carlo_suite(60, SPHERE, seed=3)
    s2 = monte_carlo_suite(60, SPHERE, seed=3)
    assert all(np.array_equal(a.rs0, b.rs0) and a.seed == b.seed for a, b in zip(s1, s2))
    cfg = SimConfig(nmac=SPHERE)
    frac = np.mean([baseline_outcome(e, cfg)["nmac"] for e in s1])
    assert 0.05 < frac < 0.6


def test_export_csv(tmp_path):
    p = tmp_path / "e.csv"
    export_states_csv(replicate(build_encounter("t", "x", 700, 90, 0, 0, DAY), 2), p)
    lines = p.read_text().strip().splitlines()
    assert len(lines) == 1 + 2 * 2
