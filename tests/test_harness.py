import numpy as np
import pytest

from nmac_sim.encounters import DAY, build_encounter, monte_carlo_suite, named_suite
from nmac_sim.harness import (SimConfig, TrackerConfig, _sigma_m_linearised, _update, baseline_outcome,
                              baseline_outcomes, evaluate, run_episode, summarize)
from nmac_sim.nmac import NMACVolume
from nmac_sim.orbits import find_tca, miss_components, rtn_matrix
from nmac_sim.policy import ActionSet, NeverManeuver, Policy, ThresholdPolicy

SPHERE = NMACVolume.sphere(1.0)
ACTS = ActionSet(["none", "pro_s", "retro_s", "pro_l", "retro_l"],
                 [[0, 0, 0], [0, .003, 0], [0, -.003, 0], [0, .01, 0], [0, -.01, 0]])


class AlwaysBurn(Policy):
    """Burn action `a` at every update (the harness must still allow only max_burns)."""
    def __init__(self, a): self.a, self.name = a, f"always{a}"
    def act(self, obs): return self.a


class BurnFirst(Policy):
    """Burn `a` at the first update only."""
    def __init__(self, a): self.a = a
    def act(self, obs): return self.a if obs.update_index == 0 else 0


def hit(psi=90, miss=0.0, tau0=3 * DAY, seed=1):
    return build_encounter("t", "x", 700, psi, miss, 0.0, tau0, seed=seed)


def test_never_maneuver_reproduces_the_no_maneuver_truth():
    cfg = SimConfig(nmac=SPHERE)
    for e in named_suite(SPHERE, n_noise=1) + monte_carlo_suite(15, SPHERE, seed=1):
        r = run_episode(e, NeverManeuver(), ACTS, cfg)
        b = baseline_outcome(e, cfg)
        assert r["nmac"] == b["nmac"], e.name
        assert abs(r["miss_km"] - b["miss_km"]) < 1e-6   # stepwise vs one-shot propagation agree
        assert r["n_burns"] == 0 and r["dv_total_mps"] == 0.0


def test_episodes_are_deterministic():
    cfg = SimConfig(nmac=SPHERE)
    pol = ThresholdPolicy(24 * 3600, 1e-3, 1.0, ACTS)
    a = run_episode(hit(seed=7), pol, ACTS, cfg, keep_trace=True)
    b = run_episode(hit(seed=7), pol, ACTS, cfg, keep_trace=True)
    assert a["trace"] == b["trace"] and a["miss_km"] == b["miss_km"]


def test_policies_face_identical_noise_until_they_act():
    cfg = SimConfig(nmac=SPHERE)
    a = run_episode(hit(seed=11), NeverManeuver(), ACTS, cfg, keep_trace=True)["trace"]
    b = run_episode(hit(seed=11), BurnFirst(3), ACTS, cfg, keep_trace=True)["trace"]
    assert a[0][:4] == b[0][:4]                    # the first observation is identical
    c = run_episode(hit(seed=12), NeverManeuver(), ACTS, cfg, keep_trace=True)["trace"]
    assert a[0][2] != c[0][2]                      # a different seed gives different noise


def test_only_max_burns_are_executed_and_f_flips():
    cfg = SimConfig(nmac=SPHERE)
    r = run_episode(hit(), AlwaysBurn(1), ACTS, cfg, keep_trace=True)
    assert r["n_burns"] == 1 and np.isclose(r["dv_total_mps"], 0.003)
    assert [row[4] for row in r["trace"]][:2] == [1, 1]
    cfg2 = SimConfig(nmac=SPHERE, max_burns=3)
    r2 = run_episode(hit(), AlwaysBurn(1), ACTS, cfg2)
    assert r2["n_burns"] == 3


def test_invalid_action_is_rejected():
    with pytest.raises(ValueError):
        run_episode(hit(), AlwaysBurn(99), ACTS, SimConfig())


def test_burn_moves_the_true_miss_by_about_3_dv_tau_cos_half_psi():
    """Real physics check: the harness applies the burn to the true orbit, and the
    resulting miss should follow the 3*dv*tau lever-arm rule projected into the encounter plane."""
    cfg = SimConfig(nmac=SPHERE)
    for psi in (60, 90, 120):
        enc = hit(psi=psi, miss=0.0, tau0=3 * DAY)
        r = run_episode(enc, BurnFirst(3), ACTS, cfg)       # +0.01 m/s at tau ~ 3 d
        tau = 3 * DAY
        expected = 3 * 0.01e-3 * tau * np.cos(np.radians(psi) / 2)
        assert abs(r["miss_km"] - expected) / expected < 0.06, (psi, r["miss_km"], expected)
        assert r["nmac"] is False


def test_prograde_burn_increases_estimated_m_and_retrograde_decreases_it():
    cfg = SimConfig(nmac=SPHERE)
    enc = hit(psi=90, miss=0.0, tau0=2 * DAY)
    z = np.zeros(6)
    tau, m, sig, predict = _update(enc.rp0, enc.vp0, enc.rs0, enc.vs0, enc.t_tca_s, z, ACTS, cfg)
    assert abs(m) < 0.01 and abs(tau - 2 * DAY) < 5
    assert predict(3) > predict(1) > m > predict(2) > predict(4)


def test_reported_sigma_matches_monte_carlo_spread_of_m():
    cfg = SimConfig(nmac=SPHERE, tracker=TrackerConfig(mode="state"))
    enc = hit(psi=70, miss=0.0, tau0=2 * DAY)
    rng = np.random.default_rng(0)
    ms, sig = [], None
    for _ in range(400):
        z = rng.standard_normal(6)
        tau, m, s, _ = _update(enc.rp0, enc.vp0, enc.rs0, enc.vs0, enc.t_tca_s, z, ACTS, cfg)
        ms.append(m); sig = s
    assert abs(np.std(ms) - sig) / sig < 0.15
    assert abs(np.mean(ms)) < 3 * sig / np.sqrt(400)


def test_sigma_grows_with_time_to_tca():
    cfg = SimConfig(nmac=SPHERE)
    sigs = []
    for tau0 in (0.5 * DAY, 1 * DAY, 3 * DAY):
        e = hit(tau0=tau0)
        sigs.append(_update(e.rp0, e.vp0, e.rs0, e.vs0, e.t_tca_s, np.zeros(6), ACTS, cfg)[2])
    assert sigs[0] < sigs[1] < sigs[2]


def test_direct_tracker_mode_matches_its_declared_noise():
    tr = TrackerConfig(mode="direct", direct_sigma0_km=0.2, direct_rate_km_per_day=0.5)
    cfg = SimConfig(nmac=SPHERE, tracker=tr)
    enc = hit(psi=90, miss=1.5, tau0=2 * DAY)
    true_m = miss_components(find_tca(enc.rp0, enc.vp0, enc.rs0, enc.vs0, enc.t_tca_s, 300))[0]
    rng = np.random.default_rng(1)
    obs = [_update(enc.rp0, enc.vp0, enc.rs0, enc.vs0, enc.t_tca_s, rng.standard_normal(6), ACTS, cfg)
           for _ in range(400)]
    ms = np.array([o[1] for o in obs])
    assert np.isclose(obs[0][2], 0.2 + 0.5 * 2.0, atol=1e-3)      # sigma(tau) = 0.2 + 0.5 * 2 d
    assert abs(ms.mean() - true_m) < 3 * obs[0][2] / np.sqrt(400)
    assert abs(ms.std() - obs[0][2]) / obs[0][2] < 0.15


def test_burn_execution_error_changes_the_outcome_but_not_the_decision():
    base = run_episode(hit(seed=3), BurnFirst(3), ACTS, SimConfig(nmac=SPHERE))
    noisy = run_episode(hit(seed=3), BurnFirst(3), ACTS, SimConfig(nmac=SPHERE, exec_sigma_frac=0.2))
    assert base["n_burns"] == noisy["n_burns"] == 1
    assert base["miss_km"] != noisy["miss_km"]


def test_parallel_evaluation_equals_serial():
    cfg = SimConfig(nmac=SPHERE)
    suite = monte_carlo_suite(12, SPHERE, seed=4)
    pol = ThresholdPolicy(24 * 3600, 1e-3, 1.0, ACTS)
    s = evaluate(suite, pol, ACTS, cfg, n_jobs=1)
    p = evaluate(suite, pol, ACTS, cfg, n_jobs=2)
    assert [(r["name"], r["nmac"], r["n_burns"], round(r["miss_km"], 9)) for r in s] == \
           [(r["name"], r["nmac"], r["n_burns"], round(r["miss_km"], 9)) for r in p]


def test_summary_bookkeeping_is_consistent():
    cfg = SimConfig(nmac=SPHERE)
    suite = named_suite(SPHERE, n_noise=3)
    pol = ThresholdPolicy(24 * 3600, 1e-3, 1.0, ACTS)
    res = evaluate(suite, pol, ACTS, cfg)
    s = summarize(res, "x")
    assert s["resolved"] + s["unresolved"] == s["baseline_nmacs"]
    assert s["nmacs"] == s["unresolved"] + s["induced"]
    assert s["advisories"] == sum(r["n_burns"] for r in res)
    assert sum(v["n"] for v in s["by_family"].values()) == len(suite)
    assert s["by_family"]["must_resolve"]["nmacs"] <= s["by_family"]["must_resolve"]["baseline_nmacs"]


def test_a_reasonable_rule_beats_doing_nothing_on_must_resolve_cases():
    cfg = SimConfig(nmac=SPHERE)
    suite = [e for e in named_suite(SPHERE, n_noise=6) if e.family == "must_resolve"
             and e.params["tau0_s"] >= 2 * DAY]
    res = evaluate(suite, ThresholdPolicy(48 * 3600, 1e-3, 1.0, ACTS), ACTS, cfg)
    s = summarize(res, "rule")
    assert s["baseline_nmacs"] == len(suite)
    assert s["nmacs"] < 0.5 * s["baseline_nmacs"]
    assert s["induced"] == 0
