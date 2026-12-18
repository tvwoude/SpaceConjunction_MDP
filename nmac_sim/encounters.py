"""Encounter construction and test suites.

An encounter is two Keplerian orbits built BACKWARDS from a designed time of
closest approach (TCA): at TCA the secondary sits at a chosen offset from the
primary, perpendicular to the relative velocity, then both are propagated back
to t = 0, where the simulation starts.

Geometry at TCA (primary on a circular orbit, RTN frame = inertial axes there):
  crossing angle psi : secondary velocity is the primary's rotated by psi about R
                       (psi small = near co-orbital, psi = 180 = head-on)
  miss_a_km          : designed offset along e_a, the in-plane direction closest to along-track
  miss_b_km          : designed offset along the other in-plane axis (roughly radial)
The designed miss is nominal; the harness always re-measures the true miss.
"""
from __future__ import annotations

import csv
from dataclasses import dataclass, field, replace
from typing import List

import numpy as np

from .nmac import NMACVolume
from .orbits import MU, circular_state, propagate

R_EARTH = 6378.137


@dataclass(frozen=True)
class Encounter:
    name: str
    family: str
    rp0: np.ndarray        # primary state at t = 0
    vp0: np.ndarray
    rs0: np.ndarray        # secondary state at t = 0
    vs0: np.ndarray
    t_tca_s: float         # nominal TCA, seconds after t = 0
    seed: int              # seeds the tracker noise, so policies can be compared on identical noise
    params: dict = field(default_factory=dict)


def build_encounter(name, family, alt_km, crossing_deg, miss_a_km, miss_b_km,
                    tau0_s, seed=0) -> Encounter:
    """Build one encounter (see module docstring for the geometry)."""
    a = R_EARTH + alt_km
    rp, vp = circular_state(a)
    psi = np.radians(crossing_deg)
    vc = vp[1]
    vs = vc * np.array([0.0, np.cos(psi), np.sin(psi)])
    e_a = np.array([0.0, np.cos(psi / 2), np.sin(psi / 2)])
    e_r = np.array([1.0, 0.0, 0.0])
    rs = rp + miss_a_km * e_a + miss_b_km * e_r
    rp0, vp0 = propagate(rp, vp, -tau0_s)
    rs0, vs0 = propagate(rs, vs, -tau0_s)
    return Encounter(
        name=name, family=family, rp0=rp0, vp0=vp0, rs0=rs0, vs0=vs0,
        t_tca_s=float(tau0_s), seed=int(seed),
        params=dict(alt_km=alt_km, crossing_deg=crossing_deg, miss_a_km=miss_a_km,
                    miss_b_km=miss_b_km, tau0_s=tau0_s),
    )


def replicate(enc: Encounter, n: int, base_seed: int = 0) -> List[Encounter]:
    """n copies of one encounter that differ only in tracker-noise seed."""
    return [replace(enc, name=f"{enc.name}#{i}", seed=base_seed * 100003 + i) for i in range(n)]


DAY = 86400.0


def named_suite(volume: NMACVolume, n_noise: int = 20, tau0_s: float = 3 * DAY) -> List[Encounter]:
    """Hand-picked edge cases, sized relative to the NMAC volume (R = its largest
    semi-axis) so they stay meaningful when you change the volume. Each case is
    repeated n_noise times with different tracker noise.

    Expected truth (no maneuver) is noted per case; tests assert these.
    """
    R = volume.scale_km
    cases = [
        # name, family, alt, crossing, miss_a, miss_b, tau0
        ("direct_hit_90deg",        "must_resolve",  700, 90, 0.0,        0.0,       tau0_s),
        ("inside_edge_90deg",       "must_resolve",  700, 90, 0.8 * R,    0.0,       tau0_s),
        ("just_outside_90deg",      "marginal",      700, 90, 1.3 * R,    0.0,       tau0_s),
        ("3R_miss_90deg",           "marginal",      700, 90, 3.0 * R,    0.0,       tau0_s),
        ("10R_miss_90deg",          "must_not_alert", 700, 90, 10.0 * R,  0.0,       tau0_s),
        ("direct_hit_shallow_20deg", "must_resolve", 700, 20, 0.0,        0.0,       tau0_s),
        ("near_miss_shallow_20deg", "marginal",      700, 20, 1.3 * R,    0.0,       tau0_s),
        ("direct_hit_oblique_130deg", "must_resolve", 700, 130, 0.0,      0.0,       tau0_s),
        ("low_alt_direct_hit",      "must_resolve",  400, 70, 0.0,        0.0,       tau0_s),
        ("high_alt_direct_hit",     "must_resolve", 1200, 70, 0.0,        0.0,       tau0_s),
        ("short_notice_direct_hit", "must_resolve",  700, 90, 0.0,        0.0,       0.5 * DAY),
        ("long_lead_direct_hit",    "must_resolve",  700, 90, 0.0,        0.0,       5 * DAY),
        # 1-D "m" is small but the true miss is large because of the other in-plane axis:
        # the along-track-only state cannot see it, so alerts here are false alarms.
        ("radial_offset_safe",      "must_not_alert", 700, 90, 0.0,       4.0 * R,   tau0_s),
        ("radial_offset_inside",    "must_resolve",  700, 90, 0.0,        0.5 * R,   tau0_s),
        ("combined_offset_marginal", "marginal",     700, 60, 1.0 * R,    1.0 * R,   tau0_s),
    ]
    out: List[Encounter] = []
    for k, (name, fam, alt, psi, ma, mb, t0) in enumerate(cases):
        enc = build_encounter(name, fam, alt, psi, ma, mb, t0)
        out += replicate(enc, n_noise, base_seed=k + 1)
    return out


def monte_carlo_suite(n: int, volume: NMACVolume, seed: int = 0,
                      miss_a_scale_km: float | None = None,
                      miss_b_scale_km: float | None = None,
                      tau0_range_s=(1.5 * DAY, 5 * DAY),
                      alt_range_km=(400.0, 1200.0),
                      crossing_range_deg=(10.0, 150.0)) -> List[Encounter]:
    """n random encounters. miss_a ~ N(0, scale_a), miss_b ~ N(0, scale_b).

    Defaults scale the miss spread to ~4 NMAC radii so that a useful fraction
    (about 15 percent for a 1 km sphere) are true NMACs without maneuvering, which gives the
    advisories-versus-NMAC trade-off enough NMACs to be measurable.
    """
    R = volume.scale_km
    sa = 4.0 * R if miss_a_scale_km is None else miss_a_scale_km
    sb = 0.5 * R if miss_b_scale_km is None else miss_b_scale_km
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        enc = build_encounter(
            f"mc{i:05d}", "monte_carlo",
            alt_km=rng.uniform(*alt_range_km),
            crossing_deg=rng.uniform(*crossing_range_deg),
            miss_a_km=rng.normal(0, sa), miss_b_km=rng.normal(0, sb),
            tau0_s=rng.uniform(*tau0_range_s),
            seed=int(rng.integers(1, 2**31 - 1)),
        )
        out.append(enc)
    return out


def export_states_csv(encounters, path):
    """Write t=0 inertial states (km, km/s) so selected encounters can be loaded
    into STK as a cross-check (propagate both objects, compare TCA and miss)."""
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["name", "t_tca_s", "obj", "x_km", "y_km", "z_km", "vx_kms", "vy_kms", "vz_kms"])
        for e in encounters:
            w.writerow([e.name, e.t_tca_s, "primary", *e.rp0, *e.vp0])
            w.writerow([e.name, e.t_tca_s, "secondary", *e.rs0, *e.vs0])
