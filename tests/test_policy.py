import numpy as np
import pytest

from nmac_sim.policy import (ActionSet, LookupTablePolicy, NeverManeuver, Observation, PolicyTable,
                             ThresholdPolicy, p_nmac_1d)

ACTS = ActionSet(["none", "up", "down"], [[0, 0, 0], [0, 0.01, 0], [0, -0.01, 0]])


def make_table(**kw):
    tau = np.array([6.0, 12.0, 24.0])            # hours
    m = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])
    pol = np.zeros((3, 5, 2), dtype=int)
    pol[1, 3, :] = 1                              # tau=12h, m=+1 -> action 1
    pol[1, 1, :] = 2                              # tau=12h, m=-1 -> action 2
    args = dict(policy=pol, axes=("tau", "m", "f"),
                grids=dict(tau=tau, m=m, f=np.array([0.0, 1.0])), actions=ACTS,
                units=dict(tau_unit_s=3600.0, m_unit_km=1.0, sigma_unit_km=1.0))
    args.update(kw)
    return PolicyTable(**args)


def test_lookup_nearest_bin_and_units():
    t = make_table()
    assert t.lookup(12 * 3600, 1.1, 0.5, 0) == (1, False)
    assert t.lookup(11 * 3600, -0.8, 0.5, 0) == (2, False)   # 11h -> nearest bin is 12h
    assert t.lookup(12 * 3600, 0.0, 0.5, 0)[0] == 0


def test_lookup_flags_out_of_grid_and_clamps():
    t = make_table()
    a, clamped = t.lookup(12 * 3600, 50.0, 0.5, 0)           # m far beyond the grid
    assert clamped and a == 0                                 # clamped to m=+2 at tau=12h
    assert t.lookup(100 * 3600, 1.0, 0.5, 0)[1] is True       # tau beyond the grid
    assert t.lookup(6 * 3600 - 1, 1.0, 0.5, 0)[1] is False    # within half a bin of the edge


def test_nonuniform_grid_nearest():
    t = make_table(grids=dict(tau=np.array([6.0, 12.0, 24.0]), m=np.array([-2.0, -1.0, 0.0, 1.0, 5.0]),
                              f=np.array([0.0, 1.0])))
    assert t.lookup(12 * 3600, 2.9, 0, 0)[0] == 1             # 2.9 is nearer to grid point 1.0 than to 5.0
    assert t.lookup(12 * 3600, 3.1, 0, 0)[0] == 0             # 3.1 is nearer to 5.0, where the policy is 0


def test_k_axis_table_uses_dt():
    pol = np.zeros((4, 5), dtype=int)
    pol[2, 3] = 1                                             # k=2 updates left, m=+1
    t = PolicyTable(policy=pol, axes=("k", "m"),
                    grids=dict(k=np.array([0.0, 1.0, 2.0, 3.0]), m=np.array([-2.0, -1.0, 0.0, 1.0, 2.0])),
                    actions=ACTS, dt_s=6 * 3600.0)
    assert t.lookup(12 * 3600, 1.0, 9, 0)[0] == 1
    assert t.lookup(18 * 3600, 1.0, 9, 0)[0] == 0


def test_table_without_sigma_or_f_ignores_them():
    pol = np.zeros((3, 5), dtype=int)
    pol[1, 3] = 2
    t = PolicyTable(policy=pol, axes=("tau", "m"),
                    grids=dict(tau=np.array([6.0, 12.0, 24.0]), m=np.array([-2.0, -1.0, 0.0, 1.0, 2.0])),
                    actions=ACTS, units=dict(tau_unit_s=3600.0, m_unit_km=1.0, sigma_unit_km=1.0))
    assert t.lookup(12 * 3600, 1.0, 123.0, 1)[0] == 2


def test_validation_errors():
    with pytest.raises(ValueError):
        make_table(grids=dict(tau=np.array([12.0, 6.0, 24.0]), m=np.arange(5.0), f=np.array([0.0, 1.0])))
    with pytest.raises(ValueError):
        make_table(policy=np.full((3, 5, 2), 7))               # action index out of range
    with pytest.raises(ValueError):
        PolicyTable(policy=np.zeros((3, 5), dtype=int), axes=("tau", "k"),
                    grids=dict(tau=np.arange(3.0), k=np.arange(5.0)), actions=ACTS, dt_s=1.0)
    with pytest.raises(ValueError):
        ActionSet(["none", "up"], [[0, 1, 0], [0, 1, 0]])      # action 0 must be a zero burn


def test_save_load_roundtrip(tmp_path):
    t = make_table()
    p = tmp_path / "t.npz"
    t.save(p)
    u = PolicyTable.load(p)
    assert np.array_equal(t.policy, u.policy) and t.axes == u.axes
    assert list(u.actions.names) == list(ACTS.names)
    assert np.allclose(u.actions.dv_rtn_mps, ACTS.dv_rtn_mps)
    assert u.units == t.units and u.dt_s is None
    assert u.lookup(12 * 3600, 1.0, 0.5, 0) == t.lookup(12 * 3600, 1.0, 0.5, 0)


def test_p_nmac_1d_sanity():
    assert p_nmac_1d(0.0, 0.01, 1.0) > 0.999
    assert p_nmac_1d(10.0, 0.5, 1.0) < 1e-12
    assert np.isclose(p_nmac_1d(0.7, 0.4, 1.0), p_nmac_1d(-0.7, 0.4, 1.0))
    assert p_nmac_1d(0.0, 100.0, 1.0) < 0.01
    # m on the boundary: P(|X|<1) for X ~ N(1, 0.5^2) = Phi(0) - Phi(-4) = 0.49997
    assert np.isclose(p_nmac_1d(1.0, 0.5, 1.0), 0.5, atol=1e-3)


def _obs(m, sigma=0.5, tau=3600 * 12, f=0, after=None):
    return Observation(tau_s=tau, m_km=m, sigma_km=sigma, f=f,
                       predict_m_after=after or (lambda a: m + {1: 3.0, 2: -3.0}[a]))


def test_threshold_policy_rules():
    pol = ThresholdPolicy(24 * 3600, 1e-3, 1.0, ACTS)
    assert pol.act(_obs(0.2)) == 1                  # m>0 -> push upward
    assert pol.act(_obs(-0.2)) == 2                 # m<0 -> push downward
    assert pol.act(_obs(0.2, f=1)) == 0             # already maneuvered
    assert pol.act(_obs(0.2, tau=3600 * 48)) == 0   # outside the lead time
    assert pol.act(_obs(8.0, sigma=0.2)) == 0       # clearly safe
    assert NeverManeuver().act(_obs(0.0)) == 0


def test_lookup_policy_tracks_clamping():
    pol = LookupTablePolicy(make_table())
    pol.act(_obs(0.0))
    assert pol.last_clamped is False
    pol.act(_obs(99.0))
    assert pol.last_clamped is True
