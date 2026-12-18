"""Episode runner: play a policy against encounters in a Keplerian truth world.

Per encounter, at every tracking update:
  1. The tracker produces a NOISY estimate of the secondary (the primary's own
     state is taken as known). The estimated states are propagated to find the
     estimated TCA and the estimated miss m, in the same sense your MDP state uses.
  2. The policy sees (tau, m, sigma, f) and returns an action.
  3. A burn is applied to the TRUE primary orbit as a real impulsive delta-v. The
     MDP's own transition model (its g function) is never used here, so the policy is
     tested against physics rather than against itself.
  4. The truth advances to the next update.
After the last update the true trajectories are searched for a genuine NMAC.

Outcomes are paired: the "no maneuver" outcome of an encounter is deterministic,
and each tracker-noise stream depends only on the encounter seed, so different
policies face identical noise.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np

from .nmac import NMACVolume, nmac_check
from .orbits import apply_burn, find_tca, miss_components, propagate, refine_tca, rtn_matrix
from .policy import ActionSet, Observation, Policy


@dataclass
class TrackerConfig:
    """PLACEHOLDER noise levels; set these from the tracking regime you assume.

    mode 'state'  : errors are added to the secondary's position/velocity (RTN of
                    the secondary), propagated to TCA by the real dynamics; the
                    sigma reported to the policy is the linearised 1-sigma of m.
    mode 'direct' : m is observed as (true m + Normal(0, sigma(tau))) with
                    sigma(tau) = direct_sigma0_km + direct_rate_km_per_day * tau_days.
                    Use this to match a model in which sigma depends only on tau.
    """

    mode: str = "state"
    # NOTE: errors here are independent per component. A radial position error or
    # an along-track velocity error both change the semi-major axis, which makes the
    # along-track miss drift ~ 1.5 n da t. A real tracker covariance is correlated, so
    # treat these as a simple stand-in and sanity-check the resulting sigma(tau).
    sigma_pos_rtn_km: tuple = (0.002, 0.05, 0.02)
    sigma_vel_rtn_mps: tuple = (0.001, 0.002, 0.002)
    direct_sigma0_km: float = 0.1
    direct_rate_km_per_day: float = 0.5


@dataclass
class SimConfig:
    nmac: NMACVolume = field(default_factory=lambda: NMACVolume.sphere(1.0))  # PLACEHOLDER
    tracker: TrackerConfig = field(default_factory=TrackerConfig)
    update_interval_s: float = 6 * 3600.0
    min_tau_s: float = 3600.0          # no update closer to TCA than this
    max_burns: int = 1                 # f flips to 1 after this many burns; later burns are suppressed
    exec_sigma_frac: float = 0.0       # burn execution error (fractional, 1-sigma)
    tca_half_window_s: float = 300.0
    tca_step_s: float = 2.0
    final_half_window_s: float = 600.0


# --------------------------------------------------------------------------
# One tracking update
# --------------------------------------------------------------------------
def _sigma_m_linearised(rp, vp, rs_e, vs_e, t_tca, tr: TrackerConfig):
    """1-sigma of m implied by the state errors: finite-difference Jacobian of the
    estimated miss with respect to the six secondary-state errors."""
    M = rtn_matrix(rs_e, vs_e)
    m0 = miss_components(refine_tca(rp, vp, rs_e, vs_e, t_tca))[0]
    h_pos, h_vel = 1e-3, 1e-6   # km, km/s
    sig = np.concatenate([np.asarray(tr.sigma_pos_rtn_km), np.asarray(tr.sigma_vel_rtn_mps) / 1000.0])
    var = 0.0
    for j in range(6):
        e = np.zeros(3)
        e[j % 3] = 1.0
        if j < 3:
            m1 = miss_components(refine_tca(rp, vp, rs_e + h_pos * (M.T @ e), vs_e, t_tca))[0]
            d = (m1 - m0) / h_pos
        else:
            m1 = miss_components(refine_tca(rp, vp, rs_e, vs_e + h_vel * (M.T @ e), t_tca))[0]
            d = (m1 - m0) / h_vel
        var += (d * sig[j]) ** 2
    return float(np.sqrt(var))


def _update(rp, vp, rs, vs, center_rel, z, actions, cfg):
    """Return (tau, m, sigma, predict_m_after, tca_t) for the current update."""
    tr = cfg.tracker
    w, st = cfg.tca_half_window_s, cfg.tca_step_s
    if tr.mode == "state":
        M = rtn_matrix(rs, vs)
        rs_e = rs + M.T @ (z[:3] * np.asarray(tr.sigma_pos_rtn_km))
        vs_e = vs + M.T @ (z[3:] * np.asarray(tr.sigma_vel_rtn_mps) / 1000.0)
        tca = find_tca(rp, vp, rs_e, vs_e, center_rel, w, st)
        if not tca.ok:
            tca = find_tca(rp, vp, rs_e, vs_e, center_rel, 4 * w, st)
        m = miss_components(tca)[0]
        sigma = _sigma_m_linearised(rp, vp, rs_e, vs_e, tca.t, tr)

        def predict(a):
            vp2 = apply_burn(rp, vp, actions.dv_rtn_mps[a])
            t2 = find_tca(rp, vp2, rs_e, vs_e, tca.t, 120.0, st)
            return miss_components(t2)[0]
    elif tr.mode == "direct":
        tca = find_tca(rp, vp, rs, vs, center_rel, w, st)
        if not tca.ok:
            tca = find_tca(rp, vp, rs, vs, center_rel, 4 * w, st)
        m_true = miss_components(tca)[0]
        sigma = tr.direct_sigma0_km + tr.direct_rate_km_per_day * tca.t / 86400.0
        m = m_true + sigma * z[0]

        def predict(a):
            vp2 = apply_burn(rp, vp, actions.dv_rtn_mps[a])
            t2 = find_tca(rp, vp2, rs, vs, tca.t, 120.0, st)
            return m + (miss_components(t2)[0] - m_true)
    else:
        raise ValueError(f"unknown tracker mode {tr.mode!r}")
    return tca.t, m, sigma, predict


# --------------------------------------------------------------------------
# Truth outcome
# --------------------------------------------------------------------------
def _truth(rp, vp, rs, vs, center_rel, cfg):
    tca = find_tca(rp, vp, rs, vs, center_rel, cfg.final_half_window_s, cfg.tca_step_s)
    res = nmac_check(rp, vp, rs, vs, tca.t, cfg.nmac)
    return dict(nmac=res.nmac, min_norm_dist=res.min_norm_dist,
                miss_km=float(np.linalg.norm(tca.r_rel)), tca_ok=tca.ok)


def baseline_outcome(enc, cfg: SimConfig):
    """Truth with no maneuver: deterministic, independent of the tracker."""
    return _truth(enc.rp0, enc.vp0, enc.rs0, enc.vs0, enc.t_tca_s, cfg)


# --------------------------------------------------------------------------
# One episode
# --------------------------------------------------------------------------
def run_episode(enc, policy: Policy, actions: ActionSet, cfg: SimConfig,
                keep_trace: bool = False) -> dict:
    rng_trk = np.random.default_rng([enc.seed, 1])
    rng_exe = np.random.default_rng([enc.seed, 2])
    rp, vp, rs, vs = (np.array(x, float) for x in (enc.rp0, enc.vp0, enc.rs0, enc.vs0))
    t, f, n_burns, dv_total = 0.0, 0, 0, 0.0
    first_burn_tau, n_clamped, n_updates = np.nan, 0, 0
    center_abs = enc.t_tca_s
    trace = []
    policy.reset()

    while enc.t_tca_s - t >= cfg.min_tau_s:
        z = rng_trk.standard_normal(6)       # always drawn, so noise is identical across policies
        ze = rng_exe.standard_normal()
        tau, m, sigma, predict = _update(rp, vp, rs, vs, center_abs - t, z, actions, cfg)
        center_abs = t + tau
        obs = Observation(tau_s=tau, m_km=m, sigma_km=sigma, f=f, t_s=t,
                          update_index=n_updates, predict_m_after=predict)
        a = int(policy.act(obs))
        if not 0 <= a < len(actions):
            raise ValueError(f"policy returned invalid action {a}")
        n_clamped += int(getattr(policy, "last_clamped", False))
        if f >= cfg.max_burns:
            a = 0
        if a != 0:
            dv = actions.dv_rtn_mps[a] * (1.0 + cfg.exec_sigma_frac * ze)
            vp = apply_burn(rp, vp, dv)
            f += 1
            n_burns += 1
            dv_total += float(np.linalg.norm(dv))
            if np.isnan(first_burn_tau):
                first_burn_tau = tau
        if keep_trace:
            trace.append((t, tau, m, sigma, f, a))
        rp, vp = propagate(rp, vp, cfg.update_interval_s)
        rs, vs = propagate(rs, vs, cfg.update_interval_s)
        t += cfg.update_interval_s
        n_updates += 1

    out = _truth(rp, vp, rs, vs, center_abs - t, cfg)
    out.update(name=enc.name, family=enc.family, n_burns=n_burns, dv_total_mps=dv_total,
               first_burn_tau_s=first_burn_tau, n_updates=n_updates, n_clamped=n_clamped)
    if keep_trace:
        out["trace"] = trace
    return out


# --------------------------------------------------------------------------
# Whole suites (optionally parallel)
# --------------------------------------------------------------------------
_G = {}


def _init_worker(policy, actions, cfg, keep_trace):
    _G.update(policy=policy, actions=actions, cfg=cfg, keep_trace=keep_trace)


def _work(enc):
    return run_episode(enc, _G["policy"], _G["actions"], _G["cfg"], _G["keep_trace"])


def _work_baseline(enc):
    return baseline_outcome(enc, _G["cfg"])


def _map(fn, items, n_jobs, init_args):
    if n_jobs <= 1:
        _init_worker(*init_args)
        return [fn(x) for x in items]
    import multiprocessing as mp

    with mp.Pool(n_jobs, initializer=_init_worker, initargs=init_args) as pool:
        return pool.map(fn, items, chunksize=max(1, len(items) // (4 * n_jobs)))


def baseline_outcomes(encounters, cfg, n_jobs=1) -> Dict[str, dict]:
    outs = _map(_work_baseline, encounters, n_jobs, (None, None, cfg, False))
    return {e.name: o for e, o in zip(encounters, outs)}


def evaluate(encounters, policy: Policy, actions: ActionSet, cfg: SimConfig,
             baseline: Optional[Dict[str, dict]] = None, n_jobs: int = 1,
             keep_trace: bool = False) -> List[dict]:
    """Run `policy` on every encounter; attach the paired no-maneuver truth."""
    if baseline is None:
        baseline = baseline_outcomes(encounters, cfg, n_jobs)
    results = _map(_work, encounters, n_jobs, (policy, actions, cfg, keep_trace))
    for r in results:
        b = baseline[r["name"]]
        r["baseline_nmac"] = b["nmac"]
        r["baseline_miss_km"] = b["miss_km"]
    return results


def summarize(results: List[dict], label: str) -> dict:
    n = len(results)
    nm = np.array([r["nmac"] for r in results], bool)
    base = np.array([r["baseline_nmac"] for r in results], bool)
    burned = np.array([r["n_burns"] > 0 for r in results], bool)
    s = dict(
        label=label, n_encounters=n,
        advisories=int(sum(r["n_burns"] for r in results)),
        encounters_with_advisory=int(burned.sum()),
        nmacs=int(nm.sum()), baseline_nmacs=int(base.sum()),
        resolved=int((base & ~nm).sum()),        # NMAC without maneuver, none with it
        unresolved=int((base & nm).sum()),       # NMAC either way
        induced=int((~base & nm).sum()),         # no NMAC without maneuver, NMAC with it
        unnecessary_advisories=int((burned & ~base).sum()),  # burns in encounters that were safe anyway
        dv_total_mps=float(sum(r["dv_total_mps"] for r in results)),
        out_of_grid_lookups=int(sum(r["n_clamped"] for r in results)),
    )
    s["by_family"] = {}
    for fam in sorted({r["family"] for r in results}):
        sub = [r for r in results if r["family"] == fam]
        s["by_family"][fam] = dict(
            n=len(sub), advisories=int(sum(r["n_burns"] for r in sub)),
            nmacs=int(sum(r["nmac"] for r in sub)),
            baseline_nmacs=int(sum(r["baseline_nmac"] for r in sub)))
    return s
