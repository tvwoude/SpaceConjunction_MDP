# Space-Traffic Collision Avoidance: MDP Solver and `nmac_sim` Test Harness

This project has two parts:

1. **`SpaceConjunction_MDP.py`** solves a finite-horizon Markov decision process (MDP) for
   avoiding a near mid-air collision (NMAC) between two spacecraft, in the style of ACAS X.
   It produces a lookup table that maps the current situation to a recommended action.
2. **`nmac_sim/`** is a test harness. It scores a lookup table (and simple rule-based
   baselines) against simulated conjunction encounters using two-body orbit dynamics.

The solver builds the table. The harness tests it. The two are connected through the
file `policy_table.npz`.

---

## Part 1: The MDP solver (`SpaceConjunction_MDP.py`)

### What it computes

The MDP decides, as a conjunction approaches, whether to do nothing or to burn
prograde or retrograde. It is solved offline by backward induction:

```
J_k(s) = min over a of [ C(s, a) + sum over s' of T(s, a, s') * J_{k-1}(s') ]
```

- **State** `(tau, m, f)`
  - `tau`: time to closest approach (TCA). The first grid point, `tau = 0`, is TCA and is the terminal step.
  - `m`: estimated signed miss distance at TCA, in the along-track direction.
  - `f`: 0 if the spacecraft has not yet burned, 1 if it has. At most one burn is allowed.
- **Actions**: none, prograde, retrograde. Burns are only legal when `f = 0`.
- **Uncertainty** `sigma` grows linearly with `tau`, from `SIGMA_MIN` at TCA to `SIGMA_MAX` at the longest look-ahead. Each step, the miss estimate is blurred by a Gaussian with that `sigma`.
- **Effect of a burn**: it shifts the mean of the next miss estimate by `+/- g(tau)`, where `g = K_LEVER * GEOM * DV * tau` (in metres, with `tau` in seconds). It also sets `f = 1`.
- **Terminal cost** `J_0`: `nmac_penalty` times the probability that the true miss lies inside the NMAC distance, blurred by `SIGMA_MIN`.
- **Step cost** `C`: a burn costs a fixed fraction (`burn_factor`) of `nmac_penalty`. Doing nothing is free.
- **NMAC distance** (`nmac_d`): the miss distance at which the collision probability equals `nmac_pc`. It is found from a 2-D Gaussian integrated over a disk of radius `R`, using a position uncertainty of `nmac_sigma`. With the defaults, `nmac_d` is about 840 m.

### Parameters

All settings are in one block at the top of the file. Every parameter has a comment
naming the section of the script that uses it.

| Parameter | Default | Meaning |
|---|---|---|
| `R` | 30 m | Combined hard-body radius of the two spacecraft |
| `nmac_sigma` | 300 m | Position uncertainty used to size the NMAC distance |
| `nmac_pc` | 1e-4 | Collision probability that defines the NMAC distance |
| `mitigation_pc` | 3.2e-6 | Collision probability that defines the mitigation distance |
| `TAU_MAX_DAYS`, `TAU_STEPS` | 7 d, 21 | Look-ahead and number of time steps (8 h each) |
| `M_MAX`, `M_STEPS` | 3000 m, 30 | Miss-distance grid range and number of bins (200 m each) |
| `SIGMA_MIN`, `SIGMA_MAX` | 50 m, 1500 m | Uncertainty at TCA and at the longest look-ahead |
| `nmac_penalty` | 100 | Cost of an NMAC |
| `burn_factor` | 0.25 | Cost of a burn as a fraction of `nmac_penalty` |
| `DV` | 0.01 m/s | Size of one burn |
| `K_LEVER` | 3.0 | Along-track drift per unit delta-v and time (about 3 * dv * t) |
| `GEOM` | 1.0 | Encounter geometry factor (1.0 ignores crossing-angle effects) |
| `OUT_FILE` | `policy_table.npz` | Output file |
| `NMAC_SIM_DIR` | `.` | Folder containing the `nmac_sim` package, used by the export step |

### Running it

Requires Python 3.9+, numpy and scipy.

```
python3 SpaceConjunction_MDP.py
```

The script prints the policy and writes `policy_table.npz`. Set `NMAC_SIM_DIR` to the
harness folder if the script is not run from inside it.

### How `DV` and `burn_factor` change the policy

- **`DV`** sets *when* the policy burns. A small `DV` forces an early burn, because a late
  burn cannot move the miss far enough. A large `DV` allows a late burn.
- **`burn_factor`** sets how wide the burn region is at the last moment. A cheap burn is
  triggered more often.
- Burn size is not priced: the model charges the same for any `DV`, so larger burns look
  free. Treat `DV` as a design choice, not something the solver optimizes.
- At the default `DV`, a burn made a week before TCA moves the miss by about 18 km, far
  outside the +/-3 km grid. The policy tables are only meaningful for the later time steps.

---

## Part 2: The test harness (`nmac_sim`)

### What it does

For each simulated encounter, the harness builds two spacecraft on two-body orbits that
pass near each other at a designed TCA. At every tracking update (default every 6 hours,
stopping 1 hour before TCA):

1. A noisy tracker gives an estimate of the secondary spacecraft. The harness finds the estimated TCA, the time to it (`tau`) and the estimated miss (`m`).
2. The policy looks up `(tau, m, f)` and returns an action.
3. If the action is a burn, it is applied as a real impulsive delta-v to the **true** primary orbit. At most one burn is allowed per encounter.
4. Both orbits advance by Kepler propagation.

After the last update, the true trajectories are searched for an NMAC, using a continuous
search for the closest approach rather than a check at one instant.

Every policy sees identical noise on a given encounter, and the no-maneuver outcome is
computed once per encounter, so comparisons between policies are paired.

### Quick start

```
python make_demo_table.py demo_table.npz
python run_suite.py --table demo=demo_table.npz --suite both --n 300 --threshold-sweep --jobs 2 --out results
python -m pytest
```

The first line builds a placeholder table to check that everything works. The second runs
the suite. The third runs the unit tests.

Requires Python 3.9+, numpy, scipy and matplotlib (pytest for the tests).

### Testing the MDP table

Run this as **one line**. If you split it with `\`, make sure nothing (not even a space)
follows the backslash.

```
python3 run_suite.py --table mdp=policy_table.npz --suite both --n 200 --nmac-radius-km 0.84 --update-hours 8 --tracker-mode direct --direct-sigma0-km 0.05 --direct-rate-km-per-day 0.2071 --threshold-sweep --jobs 2 --out results
```

The harness settings must match the solver's settings. The values above come from the
default solver parameters:

| Flag | Value | Derived from |
|---|---|---|
| `--nmac-radius-km` | 0.84 | `nmac_d` (840 m) |
| `--update-hours` | 8 | `TAU_MAX_DAYS * 24 / TAU_STEPS` |
| `--tracker-mode` | `direct` | Noise model that matches the solver's `sigma(tau)` |
| `--direct-sigma0-km` | 0.05 | `SIGMA_MIN / 1000` |
| `--direct-rate-km-per-day` | 0.2071 | `(SIGMA_MAX - SIGMA_MIN) / 1000 / TAU_MAX_DAYS` |

If you change any of the solver parameters on the right, recompute the flags.

### Command-line flags

| Flag | Default | Meaning |
|---|---|---|
| `--table LABEL=PATH` | none | Table to test. Repeat for several tables. Labels sharing a prefix before `@` (for example `mdp@1`, `mdp@2`) are drawn as one curve. |
| `--suite {named,mc,both}` | `named` | Hand-built edge cases, Monte Carlo encounters, or both |
| `--n` | 300 | Number of Monte Carlo encounters |
| `--n-noise` | 20 | Tracker-noise repeats per named case |
| `--seed` | 0 | Random seed |
| `--jobs` | 1 | Parallel worker processes |
| `--nmac-radius-km` | 1.0 | Radius of the spherical NMAC volume |
| `--update-hours` | 6.0 | Time between tracking updates |
| `--tracker-mode {state,direct}` | `state` | `state`: independent errors on the secondary's position and velocity. `direct`: the miss `m` plus Gaussian noise. |
| `--direct-sigma0-km` | 0.1 | `direct` mode: noise at `tau = 0` |
| `--direct-rate-km-per-day` | 0.5 | `direct` mode: noise growth per day of time to TCA |
| `--threshold-sweep` | off | Also run a threshold rule at lead times of 6, 12, 24 and 48 h |
| `--threshold-p` | 0.001 | Collision-probability threshold for that rule |
| `--map-sigma-km` | none | Sigma at which to slice the advisory map if the table has a `sigma` axis |
| `--out` | `results` | Output folder |

### Outputs

Files written to the output folder:

- `advisories_vs_nmacs.png`: advisories issued against NMACs remaining for each policy. Lower-left is better.
- `advisory_map_<label>.png`: the table drawn as `tau` against `m` for `f = 0`, with a few simulated encounter paths on top.
- `summary.json`: all metrics.

The console prints one line per policy:

| Metric | Meaning |
|---|---|
| advisories | Burns commanded |
| NMACs | True NMACs remaining after the policy acted |
| resolved | NMAC without maneuvering, none with the policy |
| induced | No NMAC without maneuvering, NMAC with the policy |
| unnecessary | A burn in an encounter that would have been safe anyway (noise makes some of these unavoidable) |
| dv | Total delta-v spent |
| out-of-grid lookups | A state fell outside the table's grid and was clamped to the edge. This should be close to 0. |

### Table format

The table is a `PolicyTable`. `SpaceConjunction_MDP.py` writes it automatically. To build one by hand:

```python
import numpy as np
from nmac_sim.policy import ActionSet, PolicyTable

actions = ActionSet(["none", "prograde", "retrograde"],
                    [[0, 0, 0], [0, 0.005, 0], [0, -0.005, 0]])   # (R, T, N) delta-v in m/s; row 0 = zero burn

table = PolicyTable(
    policy=pi,                                  # integer action indices, one axis per entry of `axes`
    axes=("tau", "m", "sigma", "f"),            # any order; 'sigma' and 'f' are optional
    grids=dict(tau=tau_grid, m=m_grid, sigma=sigma_grid, f=np.array([0., 1.])),
    actions=actions,
    units=dict(tau_unit_s=86400.0, m_unit_km=1.0, sigma_unit_km=1.0),   # units of your grids
)
table.save("my_table.npz")
```

- Use a `tau` axis (time to TCA) or a `k` axis (updates remaining, with `dt_s` set to the update interval in seconds). Use exactly one.
- Lookup picks the nearest bin on each axis. Out-of-range values are clamped and counted.
- If the table has no `sigma` or `f` axis, that input is ignored.
- A policy that is not a table can be written by subclassing `Policy` and implementing `act(obs) -> int` (see `ThresholdPolicy`). Test it with `evaluate(...)` from Python.

### Modeling choices

- **NMAC volume.** A sphere around the primary, with its radius set by `--nmac-radius-km`. An ellipsoid in the radial, along-track, cross-track frame is available through `NMACVolume.ellipsoid`.
- **The miss `m`.** The signed component of the relative position at TCA along the projection of the primary's along-track direction onto the encounter plane (the plane perpendicular to the relative velocity). For near head-on geometry (crossing angle above about 157 degrees) the orbit normal is used instead. The other in-plane component (roughly radial) is not part of the 1-D state, but it is included in the NMAC check. A small `m` with a large radial offset is therefore a safe encounter that the policy will treat as dangerous.
- **Tracker noise.** In `state` mode the default errors give a sigma of roughly 1.6 km at 3 days and 0.2 km at 6 hours. Real covariances are correlated, so check the resulting sigma against your own model. Use `direct` mode to test a table that assumes sigma depends only on `tau`.
- **Suites.** `named_suite` has 15 hand-built edge cases sized relative to the NMAC volume, each repeated with different noise. `monte_carlo_suite` draws random encounters: altitude 400 to 1200 km, crossing angle 10 to 150 degrees, TCA 1.5 to 5 days out, and a miss spread of 4 volume radii. About 15 to 17 percent of these are true NMACs.

### Known simplifications

- Truth is two-body: no J2, drag or third bodies. Use `encounters.export_states_csv` to export initial states for a few encounters and compare them in STK. Expect differences over days from J2.
- One primary, one secondary, one encounter at a time.
- The primary knows its own state and burn exactly. Only the secondary is tracked with error. Burn execution error is available (`exec_sigma_frac`) and is 0 by default.
- The tracker measures independently at each update, with no filter memory.
- The solver's miss estimate is 1-D, while the NMAC check uses full 3-D geometry. The solver also ignores the crossing-angle factor in the burn effect (`GEOM = 1.0`), so real burns move the miss less than the solver expects at larger crossing angles.

### Layout

```
SpaceConjunction_MDP.py           MDP solver; writes policy_table.npz
run_suite.py            command-line driver for the harness
make_demo_table.py      placeholder table and a worked example of building a PolicyTable
nmac_sim/orbits.py      Kepler propagation, RTN frame, burns, TCA, the scalar miss m
nmac_sim/nmac.py        NMAC volume and continuous NMAC detection
nmac_sim/encounters.py  encounter builder, named suite, Monte Carlo suite, STK CSV export
nmac_sim/policy.py      PolicyTable, LookupTablePolicy, ThresholdPolicy, NeverManeuver
nmac_sim/harness.py     tracker model, run_episode, evaluate, summarize
nmac_sim/plots.py       advisories-vs-NMACs plot and the tau-vs-m advisory map
tests/                  physics, NMAC, encounter, policy, harness and plot tests
```

---

*This README was written by Claude (Anthropic, Claude Sonnet 5.5), December 2026.*