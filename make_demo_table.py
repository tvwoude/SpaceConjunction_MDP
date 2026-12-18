"""Write a PLACEHOLDER policy table, only to check the plumbing (loader, harness, plots).

This is a hand-written rule, NOT the output of an MDP solve. Use it to confirm
that run_suite.py and the plots work, then replace it with your own table. It also
shows exactly how to build and save a PolicyTable from numpy arrays.

    python make_demo_table.py demo_table.npz
"""
import sys

import numpy as np

from nmac_sim.policy import ActionSet, PolicyTable

actions = ActionSet(
    ["none", "prograde_small", "retrograde_small", "prograde_large", "retrograde_large"],
    [[0, 0, 0], [0, 0.003, 0], [0, -0.003, 0], [0, 0.010, 0], [0, -0.010, 0]],  # (R, T, N) in m/s
)

# grids: tau in hours (so units['tau_unit_s'] = 3600), m and sigma in km
tau_h = np.arange(6, 79, 6.0)
m_km = np.arange(-8, 8.01, 0.25)
sigma_km = np.array([0.25, 0.5, 1.0, 2.0])
f = np.array([0.0, 1.0])

pol = np.zeros((len(tau_h), len(m_km), len(sigma_km), len(f)), dtype=int)
for i, t in enumerate(tau_h):
    for j, m in enumerate(m_km):
        for k, s in enumerate(sigma_km):
            # placeholder rule: if the miss looks small relative to its uncertainty
            # and there is still lead time, push the miss away from zero
            if t <= 48 and abs(m) < 1.0 + 2 * s:
                big = t <= 24
                pol[i, j, k, 0] = (3 if big else 1) if m >= 0 else (4 if big else 2)

table = PolicyTable(
    policy=pol, axes=("tau", "m", "sigma", "f"),
    grids=dict(tau=tau_h, m=m_km, sigma=sigma_km, f=f),
    actions=actions, units=dict(tau_unit_s=3600.0, m_unit_km=1.0, sigma_unit_km=1.0),
    meta=dict(note="DEMO ONLY - hand-written rule, not an MDP solution"),
)
out = sys.argv[1] if len(sys.argv) > 1 else "demo_table.npz"
table.save(out)
print("wrote", out, "policy shape", pol.shape)
