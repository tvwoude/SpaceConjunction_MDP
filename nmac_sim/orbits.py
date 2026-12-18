"""Two-body orbital mechanics for the encounter simulator.

Units everywhere: km, s, km/s (burns are specified in m/s and converted here).

The "truth world" of this simulator is purely Keplerian (point-mass Earth, no J2,
no drag). That keeps every encounter exactly reproducible and lets us build
encounters by propagating backwards from a designed time of closest approach.
Cross-check a few encounters in STK (see encounters.export_states_csv) to see
what higher-fidelity force models change.
"""
from __future__ import annotations

from typing import NamedTuple

import math

import numpy as np

MU = 398600.4418  # km^3/s^2, Earth gravitational parameter


# --------------------------------------------------------------------------
# Kepler propagation (universal variables, vectorized over time)
# --------------------------------------------------------------------------
def _stumpff(z: np.ndarray):
    """Stumpff functions C(z), S(z); series near zero to avoid cancellation."""
    z = np.asarray(z, dtype=float)
    C = np.empty_like(z)
    S = np.empty_like(z)
    small = np.abs(z) < 0.1   # series error ~ z^6/14! = 1e-17 here; closed form is well-conditioned above
    zs = z[small]
    C[small] = (1 / 2 - zs / 24 + zs**2 / 720 - zs**3 / 40320
                + zs**4 / 3628800 - zs**5 / 479001600)
    S[small] = (1 / 6 - zs / 120 + zs**2 / 5040 - zs**3 / 362880
                + zs**4 / 39916800 - zs**5 / 6227020800)
    p = z >= 0.1
    sp = np.sqrt(z[p])
    C[p] = (1 - np.cos(sp)) / z[p]
    S[p] = (sp - np.sin(sp)) / sp**3
    n = z <= -0.1
    sn = np.sqrt(-z[n])
    C[n] = (np.cosh(sn) - 1) / (-z[n])
    S[n] = (np.sinh(sn) - sn) / sn**3
    return C, S


def _stumpff_scalar(z: float):
    if abs(z) < 0.1:
        C = 1 / 2 - z / 24 + z**2 / 720 - z**3 / 40320 + z**4 / 3628800 - z**5 / 479001600
        S = 1 / 6 - z / 120 + z**2 / 5040 - z**3 / 362880 + z**4 / 39916800 - z**5 / 6227020800
    elif z > 0:
        sq = math.sqrt(z)
        C = (1 - math.cos(sq)) / z
        S = (sq - math.sin(sq)) / sq**3
    else:
        sq = math.sqrt(-z)
        C = (math.cosh(sq) - 1) / (-z)
        S = (math.sinh(sq) - sq) / sq**3
    return C, S


def _propagate_scalar(r0, v0, dt):
    """Plain-float version of propagate() for a single time; avoids numpy
    per-call overhead (the Newton loop here is the simulator's hot path)."""
    x0, y0, z0 = float(r0[0]), float(r0[1]), float(r0[2])
    u0, w0, q0 = float(v0[0]), float(v0[1]), float(v0[2])
    R0 = math.sqrt(x0 * x0 + y0 * y0 + z0 * z0)
    V2 = u0 * u0 + w0 * w0 + q0 * q0
    alpha = 2.0 / R0 - V2 / MU
    if alpha <= 0:
        raise ValueError("propagate() supports elliptical orbits only")
    period = 2 * math.pi / math.sqrt(MU * alpha**3)
    dtm = dt - period * round(dt / period)
    sqmu = math.sqrt(MU)
    rv = (x0 * u0 + y0 * w0 + z0 * q0) / sqmu
    chi = sqmu * alpha * dtm
    for _ in range(60):
        z = alpha * chi * chi
        C, S = _stumpff_scalar(z)
        F = rv * chi**2 * C + (1 - alpha * R0) * chi**3 * S + R0 * chi - sqmu * dtm
        dF = chi**2 * C + rv * chi * (1 - z * S) + R0 * (1 - z * C)
        step = F / dF
        chi -= step
        if abs(step) < 1e-13 * (1.0 + abs(chi)):
            break
    z = alpha * chi * chi
    C, S = _stumpff_scalar(z)
    f = 1 - chi**2 / R0 * C
    g = dtm - chi**3 * S / sqmu
    x, y, zz = f * x0 + g * u0, f * y0 + g * w0, f * z0 + g * q0
    Rn = math.sqrt(x * x + y * y + zz * zz)
    fdot = sqmu / (Rn * R0) * chi * (z * S - 1)
    gdot = 1 - chi**2 / Rn * C
    return (np.array([x, y, zz]),
            np.array([fdot * x0 + gdot * u0, fdot * y0 + gdot * w0, fdot * z0 + gdot * q0]))


def propagate(r0, v0, dt):
    """Propagate a two-body state by dt seconds (scalar or 1-D array).

    Returns (r, v). Shape is (3,) for scalar dt and (n, 3) for an array dt.
    Elliptical orbits only. Because a Kepler orbit repeats exactly each period,
    dt is first reduced modulo the period, so multi-day propagation is as cheap
    and as accurate as a single orbit.
    """
    r0 = np.asarray(r0, dtype=float)
    v0 = np.asarray(v0, dtype=float)
    scalar = np.ndim(dt) == 0
    if scalar:
        return _propagate_scalar(r0, v0, float(dt))
    dt = np.atleast_1d(np.asarray(dt, dtype=float))

    R0 = np.linalg.norm(r0)
    alpha = 2.0 / R0 - (v0 @ v0) / MU
    if alpha <= 0:
        raise ValueError("propagate() supports elliptical orbits only")
    period = 2 * np.pi / np.sqrt(MU * alpha**3)
    dtm = dt - period * np.round(dt / period)

    sqmu = np.sqrt(MU)
    rv = (r0 @ v0) / sqmu
    chi = sqmu * alpha * dtm
    for _ in range(60):
        z = alpha * chi * chi
        C, S = _stumpff(z)
        F = rv * chi**2 * C + (1 - alpha * R0) * chi**3 * S + R0 * chi - sqmu * dtm
        dF = chi**2 * C + rv * chi * (1 - z * S) + R0 * (1 - z * C)
        step = F / dF
        chi = chi - step
        if np.max(np.abs(step)) < 1e-13 * (1.0 + np.max(np.abs(chi))):
            break
    z = alpha * chi * chi
    C, S = _stumpff(z)
    f = 1 - chi**2 / R0 * C
    g = dtm - chi**3 * S / sqmu
    r = f[:, None] * r0 + g[:, None] * v0
    Rn = np.linalg.norm(r, axis=1)
    fdot = sqmu / (Rn * R0) * chi * (z * S - 1)
    gdot = 1 - chi**2 / Rn * C
    v = fdot[:, None] * r0 + gdot[:, None] * v0
    if scalar:
        return r[0], v[0]
    return r, v


def circular_state(radius_km: float):
    """Position and velocity of a circular orbit at (radius, 0, 0), moving +y."""
    return np.array([radius_km, 0.0, 0.0]), np.array([0.0, np.sqrt(MU / radius_km), 0.0])


def orbital_period(r, v) -> float:
    alpha = 2.0 / np.linalg.norm(r) - (v @ v) / MU
    return 2 * np.pi / np.sqrt(MU * alpha**3)


# --------------------------------------------------------------------------
# RTN frame and burns
# --------------------------------------------------------------------------
def rtn_matrix(r, v) -> np.ndarray:
    """Rows are the unit vectors R (radial), T (along-track), N (orbit normal)."""
    r = np.asarray(r, float)
    v = np.asarray(v, float)
    R = r / math.sqrt(r[0] * r[0] + r[1] * r[1] + r[2] * r[2])
    h = np.array([r[1] * v[2] - r[2] * v[1], r[2] * v[0] - r[0] * v[2], r[0] * v[1] - r[1] * v[0]])
    N = h / math.sqrt(h[0] * h[0] + h[1] * h[1] + h[2] * h[2])
    T = np.array([N[1] * R[2] - N[2] * R[1], N[2] * R[0] - N[0] * R[2], N[0] * R[1] - N[1] * R[0]])
    return np.vstack([R, T, N])


def rtn_matrices(r, v) -> np.ndarray:
    """Vectorized rtn_matrix for arrays r, v of shape (n, 3) -> (n, 3, 3)."""
    R = r / np.linalg.norm(r, axis=1, keepdims=True)
    h = np.cross(r, v)
    N = h / np.linalg.norm(h, axis=1, keepdims=True)
    T = np.cross(N, R)
    return np.stack([R, T, N], axis=1)


def apply_burn(r, v, dv_rtn_mps):
    """Impulsive burn. dv_rtn_mps = (radial, along-track, normal) in m/s."""
    M = rtn_matrix(r, v)
    return np.asarray(v, float) + M.T @ (np.asarray(dv_rtn_mps, float) / 1000.0)


# --------------------------------------------------------------------------
# Closest approach
# --------------------------------------------------------------------------
class TCA(NamedTuple):
    t: float            # time of closest approach, seconds after the states' epoch
    r_rel: np.ndarray   # secondary minus primary position at TCA (km, inertial)
    v_rel: np.ndarray   # secondary minus primary velocity at TCA (km/s, inertial)
    rp: np.ndarray      # primary position at TCA
    vp: np.ndarray      # primary velocity at TCA
    ok: bool            # True if a genuine interior minimum was found


def _rel_at(rp0, vp0, rs0, vs0, t):
    rp, vp = propagate(rp0, vp0, t)
    rs, vs = propagate(rs0, vs0, t)
    return rp, vp, rs - rp, vs - vp, rs


def refine_tca(rp0, vp0, rs0, vs0, t_start, tol=1e-9, max_iter=12):
    """Newton iteration on d/dt |r_rel|^2 = 0 starting from t_start."""
    t = float(t_start)
    for _ in range(max_iter):
        rp, vp, dr, dv, rs = _rel_at(rp0, vp0, rs0, vs0, t)
        ap = -MU * rp / np.linalg.norm(rp) ** 3
        as_ = -MU * rs / np.linalg.norm(rs) ** 3
        f = dr @ dv
        fp = dv @ dv + dr @ (as_ - ap)
        if fp <= 0:
            break
        step = f / fp
        t -= step
        if abs(step) < tol:
            break
    rp, vp, dr, dv, _ = _rel_at(rp0, vp0, rs0, vs0, t)
    return TCA(t, dr, dv, rp, vp, True)


def find_tca(rp0, vp0, rs0, vs0, t_center, half_window=300.0, step=2.0) -> TCA:
    """Closest approach of the secondary to the primary inside a time window.

    Times are seconds after the epoch of the supplied states. A coarse grid
    search locates the minimum, then Newton refinement polishes it. `ok` is
    False when the best grid point sits on the window edge (no interior minimum).
    """
    ts = np.arange(t_center - half_window, t_center + half_window + step, step)
    rp, _ = propagate(rp0, vp0, ts)
    rs, _ = propagate(rs0, vs0, ts)
    d2 = np.sum((rs - rp) ** 2, axis=1)
    i = int(np.argmin(d2))
    out = refine_tca(rp0, vp0, rs0, vs0, ts[i])
    ok = 0 < i < len(ts) - 1 and abs(out.t - ts[i]) <= 2 * step
    return out._replace(ok=bool(ok))


# --------------------------------------------------------------------------
# Scalar miss definition used by the policy state
# --------------------------------------------------------------------------
def miss_components(tca: TCA, fallback_cos=0.2):
    """Encounter-plane miss components at TCA.

    The encounter plane is perpendicular to the relative velocity. Axis e_a is the
    projection of the primary's along-track direction T onto that plane
    (the direction an along-track burn moves the primary within the plane); axis
    e_b completes the plane (roughly radial). Returns (m_a, m_b, e_a, e_b), with
    m_a the signed scalar "miss" m used as the policy state.

    For near head-on geometry T is almost parallel to the relative velocity, so
    its projection degenerates; below `fallback_cos` we use the orbit normal N
    instead. This is a modelling choice; change it here if your MDP defines m
    differently.
    """
    u = tca.v_rel / np.linalg.norm(tca.v_rel)
    M = rtn_matrix(tca.rp, tca.vp)
    T, N = M[1], M[2]
    e_a = T - (T @ u) * u
    if np.linalg.norm(e_a) < fallback_cos:
        e_a = N - (N @ u) * u
    e_a = e_a / np.linalg.norm(e_a)
    e_b = np.cross(u, e_a)
    return float(tca.r_rel @ e_a), float(tca.r_rel @ e_b), e_a, e_b
