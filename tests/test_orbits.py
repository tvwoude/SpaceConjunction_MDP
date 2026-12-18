import numpy as np
import pytest
from scipy.integrate import solve_ivp

from nmac_sim.orbits import (MU, apply_burn, circular_state, find_tca, orbital_period,
                             propagate, rtn_matrix, rtn_matrices)


def _two_body(t, y):
    r = y[:3]
    return np.concatenate([y[3:], -MU * r / np.linalg.norm(r) ** 3])


def _eccentric_state():
    r = np.array([6900.0, 1200.0, -800.0])
    v = np.array([-0.9, 7.2, 1.3])
    return r, v


def test_circular_quarter_and_full_period():
    r0, v0 = circular_state(7000.0)
    P = orbital_period(r0, v0)
    r, v = propagate(r0, v0, P / 4)
    assert np.allclose(r, [0, 7000, 0], atol=1e-6)
    assert np.allclose(v, [-v0[1], 0, 0], atol=1e-9)
    r, v = propagate(r0, v0, P)
    assert np.allclose(r, r0, atol=1e-6) and np.allclose(v, v0, atol=1e-9)


@pytest.mark.parametrize("dt", [1.0, 600.0, 5000.0, 86400.0, 3 * 86400.0, -7200.0, -2 * 86400.0])
def test_matches_numerical_integration(dt):
    r0, v0 = _eccentric_state()
    sol = solve_ivp(_two_body, (0, dt), np.concatenate([r0, v0]), method="DOP853",
                    rtol=1e-12, atol=1e-12)
    r, v = propagate(r0, v0, dt)
    # integrator error over days is ~1e-7 km; allow 1e-5 km
    assert np.allclose(r, sol.y[:3, -1], atol=1e-5)
    assert np.allclose(v, sol.y[3:, -1], atol=1e-8)


def test_conserved_quantities_over_many_times():
    r0, v0 = _eccentric_state()
    ts = np.linspace(-3e5, 3e5, 400)
    r, v = propagate(r0, v0, ts)
    energy = 0.5 * np.sum(v**2, axis=1) - MU / np.linalg.norm(r, axis=1)
    h = np.cross(r, v)
    assert np.ptp(energy) < 1e-9 * abs(energy[0]) * 100
    assert np.max(np.abs(h - h[0])) < 1e-6


def test_forward_backward_consistency_and_vector_equals_scalar():
    r0, v0 = _eccentric_state()
    r1, v1 = propagate(r0, v0, 123456.0)
    r2, v2 = propagate(r1, v1, -123456.0)
    assert np.allclose(r2, r0, atol=1e-6) and np.allclose(v2, v0, atol=1e-9)
    rv, vv = propagate(r0, v0, np.array([10.0, 20000.0]))
    rs, vs = propagate(r0, v0, 20000.0)
    assert np.allclose(rv[1], rs) and np.allclose(vv[1], vs)


def test_rtn_is_orthonormal_right_handed_and_vectorized_matches():
    r0, v0 = _eccentric_state()
    M = rtn_matrix(r0, v0)
    assert np.allclose(M @ M.T, np.eye(3), atol=1e-12)
    assert np.isclose(np.linalg.det(M), 1.0)
    Mv = rtn_matrices(np.array([r0, r0]), np.array([v0, v0]))
    assert np.allclose(Mv[0], M)


def test_prograde_burn_gives_3_dv_t_along_track_drift():
    """A prograde burn dv leaves the object lagging by about 3*dv*t after time t
    (circular orbit). This is the lever-arm rule behind the 'burn early' trade-off."""
    r0, v0 = circular_state(7000.0)
    dv_mps = 0.01
    v1 = apply_burn(r0, v0, [0.0, dv_mps, 0.0])
    P = orbital_period(r0, v0)
    t = 10 * P
    ra, va = propagate(r0, v0, t)
    rb, _ = propagate(r0, v1, t)
    T = rtn_matrix(ra, va)[1]
    drift = (rb - ra) @ T
    expected = -3 * (dv_mps / 1000.0) * t
    assert drift < 0  # prograde burn -> object falls behind
    assert abs(drift - expected) / abs(expected) < 0.03


def test_find_tca_on_a_simple_flyby():
    # two objects crossing at 90 degrees; v_rel is along (0,-1,1)/sqrt2, so an offset
    # along (0,1,1)/sqrt2 is perpendicular to it: designed miss 3 km at t = 0
    r0, v0 = circular_state(7000.0)
    vc = v0[1]
    rs = r0 + 3.0 * np.array([0.0, 1.0, 1.0]) / np.sqrt(2)
    vs = np.array([0.0, 0.0, vc])
    tca = find_tca(r0, v0, rs, vs, t_center=0.0, half_window=100.0)
    assert tca.ok
    assert abs(tca.t) < 0.1
    assert abs(np.linalg.norm(tca.r_rel) - 3.0) < 1e-3
    assert abs(tca.r_rel @ tca.v_rel) < 1e-6


@pytest.mark.parametrize("dt", [21600.0, 5000.0, 857.0, 3000.0, 4321.0, 21600.0 * 9])
def test_single_step_conserves_energy_to_machine_precision(dt):
    """Regression: a truncated Stumpff series once left ~1e-11 relative energy error
    for some step lengths, which compounds into along-track drift when stepping."""
    for r0, v0 in (_eccentric_state(), circular_state(6827.3)):
        E0 = 0.5 * v0 @ v0 - MU / np.linalg.norm(r0)
        for fn in (lambda d: propagate(r0, v0, d), lambda d: tuple(x[0] for x in propagate(r0, v0, np.array([d])))):
            r, v = fn(dt)
            E = 0.5 * v @ v - MU / np.linalg.norm(r)
            assert abs(E - E0) / abs(E0) < 1e-14


def test_stepwise_equals_one_shot_over_many_steps():
    r0, v0 = _eccentric_state()
    r, v = r0.copy(), v0.copy()
    for _ in range(40):
        r, v = propagate(r, v, 21600.0)
    r1, v1 = propagate(r0, v0, 40 * 21600.0)
    assert np.linalg.norm(r - r1) < 1e-7
