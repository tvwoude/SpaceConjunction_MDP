"""NMAC definition and detection for space.

The volume is a parameter. PLACEHOLDER DEFAULT: a 1 km sphere around the primary.
Defining the real volume (size, shape, justification) is part of your project;
every number here is a stand-in so the code runs.

A space NMAC is declared when the secondary enters the volume at ANY time during
the encounter, evaluated continuously (grid search plus bounded refinement), not
only at the geometric time of closest approach. That matters for non-spherical
volumes, where the closest point in the normalized metric is not the closest
point in Euclidean distance.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
from scipy.optimize import minimize_scalar

from .orbits import propagate, rtn_matrices, rtn_matrix


@dataclass(frozen=True)
class NMACVolume:
    """Ellipsoid in the primary's RTN frame with semi-axes (R, T, N) in km.
    A sphere is the special case of equal semi-axes."""

    radii_rtn_km: tuple = (1.0, 1.0, 1.0)

    @classmethod
    def sphere(cls, radius_km: float) -> "NMACVolume":
        return cls((radius_km, radius_km, radius_km))

    @classmethod
    def ellipsoid(cls, radial_km: float, along_km: float, normal_km: float) -> "NMACVolume":
        return cls((radial_km, along_km, normal_km))

    @property
    def scale_km(self) -> float:
        """Largest semi-axis, used to size named test encounters."""
        return float(max(self.radii_rtn_km))

    def norm_dist(self, rel_rtn: np.ndarray) -> np.ndarray:
        """Normalized distance; < 1 means inside the volume."""
        return np.sqrt(np.sum((rel_rtn / np.asarray(self.radii_rtn_km)) ** 2, axis=-1))


class NMACResult(NamedTuple):
    nmac: bool
    min_norm_dist: float   # < 1 means the secondary entered the volume
    t_min: float           # time (s after epoch) of the minimum normalized distance


def nmac_check(rp0, vp0, rs0, vs0, t_center, volume: NMACVolume,
               half_window=60.0, step=0.5) -> NMACResult:
    """Did the secondary enter `volume` within t_center +/- half_window?

    States are at the epoch (t = 0); t_center is seconds after the epoch.
    """
    ts = np.arange(t_center - half_window, t_center + half_window + step, step)
    rp, vp = propagate(rp0, vp0, ts)
    rs, _ = propagate(rs0, vs0, ts)
    rel_rtn = np.einsum("nij,nj->ni", rtn_matrices(rp, vp), rs - rp)
    nd = volume.norm_dist(rel_rtn)
    i = int(np.argmin(nd))

    def f(t):
        p, v = propagate(rp0, vp0, t)
        s, _ = propagate(rs0, vs0, t)
        return float(volume.norm_dist(rtn_matrix(p, v) @ (s - p)))

    lo, hi = ts[max(i - 1, 0)], ts[min(i + 1, len(ts) - 1)]
    res = minimize_scalar(f, bounds=(lo, hi), method="bounded", options={"xatol": 1e-5})
    best = min(res.fun, float(nd[i]))
    t_best = res.x if res.fun <= nd[i] else ts[i]
    return NMACResult(bool(best < 1.0), float(best), float(t_best))
