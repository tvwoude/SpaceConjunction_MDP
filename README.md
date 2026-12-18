# nmac_sim: test harness for space-traffic advisory policies

A simulator for scoring lookup-table policies (and rule-based baselines) against a
suite of conjunction encounters. **It does not build your MDP or your table.** You
produce the table; this tells you how it performs against real two-body orbit
dynamics, which your MDP's own transition model never sees.

Requires Python 3.9+, numpy, scipy, matplotlib (pytest for the tests).

## Quick start

```
python make_demo_table.py demo_table.npz          # placeholder table, plumbing check only
python run_suite.py --table demo=demo_table.npz --suite both --n 300 --threshold-sweep --jobs 2 --out results
python -m pytest                                  # physics, NMAC, encounter, policy, harness and plot tests
```

Outputs in `results/`: `advisories_vs_nmacs.png`, one `advisory_map_<label>.png` per
table (tau vs m, f = 0, with a few real encounter paths overlaid), and `summary.json`.
The console also prints, per policy: advisories, NMACs, NMACs without maneuvering,
resolved / induced / unnecessary counts, total delta-v and out-of-grid lookups.

## How a policy is tested

Per encounter, at each tracking update (default every 6 h, down to 1 h before TCA):

1. The tracker gives a noisy estimate of the secondary. Estimated states are
   propagated to find the estimated TCA and the estimated miss `m`.
2. The policy sees `(tau, m, sigma, f)` and returns an action.
3. A burn is applied as a real impulsive delta-v to the **true** primary orbit.
4. Truth advances. After the last update the true trajectories are searched for an
   NMAC (continuous search for the minimum normalized distance, not just at TCA).

Every policy faces identical noise on an encounter (the noise stream depends only on the
encounter seed), and the no-maneuver outcome is computed once per encounter, so results
are paired. Metrics:

| metric | meaning |
|---|---|
| advisories | burns commanded (max one per encounter by default) |
| NMACs | true NMACs after the policy acted |
| resolved | NMAC without maneuvering, none with the policy |
| induced | no NMAC without maneuvering, NMAC with the policy |
| unnecessary | burned in an encounter that was safe anyway (noise makes some inevitable) |
| out-of-grid lookups | a state fell outside your table's grid and was clamped to the edge; **check this is ~0** |

## Lookup-table format

Build a `PolicyTable` from your solver's output and save it:

```python
import numpy as np
from nmac_sim.policy import ActionSet, PolicyTable

actions = ActionSet(["none", "prograde", "retrograde"],
                    [[0, 0, 0], [0, 0.005, 0], [0, -0.005, 0]])   # (R, T, N) delta-v in m/s; row 0 = zero burn

table = PolicyTable(
    policy=pi,                                  # int array of action indices, one axis per entry of `axes`
    axes=("tau", "m", "sigma", "f"),            # any order; 'sigma' and 'f' are optional
    grids=dict(tau=tau_grid, m=m_grid, sigma=sigma_grid, f=np.array([0., 1.])),
    actions=actions,
    units=dict(tau_unit_s=86400.0, m_unit_km=1.0, sigma_unit_km=1.0),  # your grid units (here tau in days)
)
table.save("my_table.npz")
```

* Time axis: use `'tau'` (time to TCA) **or** `'k'` (updates remaining; then pass `dt_s=`
  the update interval in seconds and a `k` grid). Exactly one of the two.
* Lookup is nearest-bin on each axis. Out-of-range values are clamped and counted.
* If the table has no `sigma` axis it is ignored (use this if sigma depends only on tau in
  your model). Same for `f`.
* A custom policy that isn't a table: subclass `Policy`, implement `act(obs) -> int`
  (see `ThresholdPolicy`), and call `evaluate(...)` from Python.

## Known simplifications

* Truth is two-body (no J2, drag, or third bodies). Encounters are exactly reproducible
  because they are built backwards from a designed TCA. Use
  `encounters.export_states_csv` to dump t = 0 states for a few encounters, load them in
  STK, and compare TCA and miss; expect differences over days from J2.
* One primary, one secondary, one encounter at a time.
* The primary knows its own state (and its burn) exactly; only the secondary is tracked
  with error. Burn execution error is available (`exec_sigma_frac`), default 0.
* The tracker re-measures independently at every update (no filter memory).
* The estimated-TCA search window is centred on the previous estimate, +/-300 s.

## Layout

```
nmac_sim/orbits.py      Kepler propagation, RTN frame, burns, TCA, the scalar miss m
nmac_sim/nmac.py        NMACVolume and continuous NMAC detection
nmac_sim/encounters.py  encounter builder, named suite, Monte Carlo suite, STK CSV export
nmac_sim/policy.py      PolicyTable (lookup format), LookupTablePolicy, ThresholdPolicy, NeverManeuver
nmac_sim/harness.py     tracker model, run_episode, evaluate, summarize
nmac_sim/plots.py       advisories-vs-NMACs plot, tau-vs-m advisory map
run_suite.py            command-line driver
make_demo_table.py      placeholder table + a worked example of building a PolicyTable
tests/                  physics, NMAC, encounter, policy, harness and plot tests
```
