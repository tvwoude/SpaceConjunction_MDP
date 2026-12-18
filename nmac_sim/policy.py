"""Policies and the lookup-table format.

A policy maps an Observation to an action index. Two kinds are provided:
  * LookupTablePolicy : reads the table your MDP solver produces
  * ThresholdPolicy   : a simple fixed-lead-time rule, as a baseline
  * NeverManeuver     : the "do nothing" baseline

Units seen by policies: tau in seconds, m and sigma in km (tables may use other
units; see PolicyTable.units).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Optional, Sequence

import numpy as np


# --------------------------------------------------------------------------
# Actions
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class ActionSet:
    """Index 0 must be 'none' (zero burn). dv_rtn_mps[i] = (radial, along-track, normal) in m/s."""

    names: Sequence[str]
    dv_rtn_mps: np.ndarray

    def __post_init__(self):
        dv = np.asarray(self.dv_rtn_mps, dtype=float).reshape(len(self.names), 3)
        object.__setattr__(self, "dv_rtn_mps", dv)
        if np.any(dv[0] != 0):
            raise ValueError("action 0 must be the zero-burn 'none' action")

    def __len__(self):
        return len(self.names)


@dataclass
class Observation:
    """What a policy sees at one update."""

    tau_s: float                       # estimated time to TCA
    m_km: float                        # estimated signed miss
    sigma_km: float                    # 1-sigma uncertainty on m
    f: int                             # 0 = no burn yet, 1 = already maneuvered
    t_s: float = 0.0                   # time since the start of the encounter
    update_index: int = 0
    # predict_m_after(a) -> estimated miss if action a were taken now (rule-based
    # policies use it to pick a direction; table policies ignore it)
    predict_m_after: Optional[Callable[[int], float]] = None


class Policy:
    name = "policy"

    def reset(self):
        pass

    def act(self, obs: Observation) -> int:
        raise NotImplementedError


class NeverManeuver(Policy):
    name = "no_maneuver"

    def act(self, obs):
        return 0


# --------------------------------------------------------------------------
# Lookup table
# --------------------------------------------------------------------------
_AXES = ("tau", "k", "m", "sigma", "f")


def _nearest(grid: np.ndarray, x: float):
    """Index of the grid point nearest x, and whether x lies beyond the grid edge
    by more than half a bin (i.e. the lookup was clamped)."""
    i = int(np.searchsorted(grid, x))
    if i == 0:
        idx = 0
    elif i == len(grid):
        idx = len(grid) - 1
    else:
        idx = i if (grid[i] - x) < (x - grid[i - 1]) else i - 1
    if len(grid) > 1:
        half_lo = 0.5 * (grid[1] - grid[0])
        half_hi = 0.5 * (grid[-1] - grid[-2])
    else:
        half_lo = half_hi = 0.0
    clamped = x < grid[0] - half_lo or x > grid[-1] + half_hi
    return idx, bool(clamped)


@dataclass
class PolicyTable:
    """The offline product of your MDP solve: best action per state.

    policy      : integer array of action indices; one axis per entry of `axes`
    axes        : names in array order, from {'tau','k','m','sigma','f'}
                  - use 'tau' (time to TCA) OR 'k' (updates remaining; then dt_s is required)
                  - 'sigma' and 'f' are optional; if missing they are ignored in lookups
    grids       : dict axis -> 1-D increasing array of bin centres
    actions     : ActionSet describing what each action index does
    units       : seconds per tau unit and km per m / sigma unit of the GRID
                  (defaults 1.0: tau in seconds, m and sigma in km). If your grid is in
                  days, set tau_unit_s = 86400.
    dt_s        : update interval in seconds (only for 'k' tables)
    """

    policy: np.ndarray
    axes: tuple
    grids: dict
    actions: ActionSet
    units: dict = field(default_factory=lambda: dict(tau_unit_s=1.0, m_unit_km=1.0, sigma_unit_km=1.0))
    dt_s: Optional[float] = None
    meta: dict = field(default_factory=dict)

    def __post_init__(self):
        self.policy = np.asarray(self.policy)
        self.axes = tuple(self.axes)
        for a in self.axes:
            if a not in _AXES:
                raise ValueError(f"unknown axis {a!r}; use {_AXES}")
        if self.policy.ndim != len(self.axes):
            raise ValueError("policy array must have one dimension per axis")
        if ("tau" in self.axes) == ("k" in self.axes):
            raise ValueError("table needs exactly one of the axes 'tau' or 'k'")
        if "m" not in self.axes:
            raise ValueError("table needs an 'm' axis")
        if "k" in self.axes and not self.dt_s:
            raise ValueError("'k' tables need dt_s (seconds per update)")
        for ax, n in zip(self.axes, self.policy.shape):
            g = np.asarray(self.grids[ax], dtype=float)
            if len(g) != n:
                raise ValueError(f"grid for {ax!r} has {len(g)} points but array axis has {n}")
            if np.any(np.diff(g) <= 0):
                raise ValueError(f"grid for {ax!r} must be strictly increasing")
            self.grids[ax] = g
        if self.policy.min() < 0 or self.policy.max() >= len(self.actions):
            raise ValueError("policy contains action indices outside the action set")

    # -- lookup --------------------------------------------------------------
    def lookup(self, tau_s, m_km, sigma_km, f):
        """Return (action_index, clamped). `clamped` is True if any coordinate
        fell outside the grid and was snapped to the edge."""
        u = self.units
        vals = {
            "tau": tau_s / u["tau_unit_s"],
            "k": tau_s / self.dt_s if self.dt_s else 0.0,
            "m": m_km / u["m_unit_km"],
            "sigma": sigma_km / u["sigma_unit_km"],
            "f": float(f),
        }
        idx, clamped = [], False
        for ax in self.axes:
            i, c = _nearest(self.grids[ax], vals[ax])
            idx.append(i)
            clamped |= c
        return int(self.policy[tuple(idx)]), clamped

    # -- io ------------------------------------------------------------------
    def save(self, path):
        np.savez(
            path, policy=self.policy, axes=np.array(self.axes),
            action_names=np.array(list(self.actions.names)),
            action_dv_rtn_mps=self.actions.dv_rtn_mps,
            tau_unit_s=self.units["tau_unit_s"], m_unit_km=self.units["m_unit_km"],
            sigma_unit_km=self.units["sigma_unit_km"],
            dt_s=np.nan if self.dt_s is None else self.dt_s,
            meta=np.array(str(self.meta)),
            **{f"grid_{ax}": self.grids[ax] for ax in self.axes},
        )

    @classmethod
    def load(cls, path) -> "PolicyTable":
        d = np.load(path, allow_pickle=False)
        axes = tuple(str(a) for a in d["axes"])
        dt = float(d["dt_s"])
        return cls(
            policy=d["policy"], axes=axes,
            grids={ax: d[f"grid_{ax}"] for ax in axes},
            actions=ActionSet([str(n) for n in d["action_names"]], d["action_dv_rtn_mps"]),
            units=dict(tau_unit_s=float(d["tau_unit_s"]), m_unit_km=float(d["m_unit_km"]),
                       sigma_unit_km=float(d["sigma_unit_km"])),
            dt_s=None if math.isnan(dt) else dt,
            meta=dict(note=str(d["meta"])),
        )


class LookupTablePolicy(Policy):
    def __init__(self, table: PolicyTable, name: str = "mdp_table"):
        self.table = table
        self.name = name
        self.last_clamped = False

    def act(self, obs):
        a, self.last_clamped = self.table.lookup(obs.tau_s, obs.m_km, obs.sigma_km, obs.f)
        return a


# --------------------------------------------------------------------------
# Rule-based baseline
# --------------------------------------------------------------------------
def p_nmac_1d(m_km: float, sigma_km: float, radius_km: float) -> float:
    """P(|m_true| < radius) when m_true ~ Normal(m, sigma^2). One-dimensional
    stand-in for a probability of collision."""
    s = max(sigma_km, 1e-9) * math.sqrt(2.0)
    return 0.5 * (math.erf((radius_km - m_km) / s) - math.erf((-radius_km - m_km) / s))


class ThresholdPolicy(Policy):
    """Conventional rule: at the first update with tau <= lead_time_s where the
    1-D collision probability exceeds p_threshold, burn. Among burns that push the
    estimated miss further from zero, take the smallest one that reaches
    radius + margin_sigmas * sigma, or the strongest one if none does."""

    def __init__(self, lead_time_s: float, p_threshold: float, radius_km: float,
                 actions: ActionSet, margin_sigmas: float = 2.0, name: Optional[str] = None):
        self.lead_time_s = lead_time_s
        self.p_threshold = p_threshold
        self.radius_km = radius_km
        self.margin_sigmas = margin_sigmas
        self.actions = actions
        self.name = name or f"threshold_p{p_threshold:g}_lead{lead_time_s / 3600:g}h"

    def act(self, obs):
        if obs.f or obs.tau_s > self.lead_time_s or obs.predict_m_after is None:
            return 0
        if p_nmac_1d(obs.m_km, obs.sigma_km, self.radius_km) <= self.p_threshold:
            return 0
        sign = 1.0 if obs.m_km >= 0 else -1.0
        required = self.radius_km + self.margin_sigmas * obs.sigma_km
        after = {a: sign * obs.predict_m_after(a) for a in range(1, len(self.actions))}
        pushing = [a for a, x in after.items() if x > abs(obs.m_km)]
        if not pushing:
            return 0
        enough = [a for a in pushing if after[a] >= required]
        if enough:
            return min(enough, key=lambda a: np.linalg.norm(self.actions.dv_rtn_mps[a]))
        return max(pushing, key=lambda a: after[a])
