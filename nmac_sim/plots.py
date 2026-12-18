"""Output plots.

plot_tradeoff      advisories vs NMACs for several policies (the ACAS-style trade-off)
plot_advisory_map  tau-vs-m map of the action your lookup table recommends (f = 0 slice)
"""
from __future__ import annotations

from typing import Callable, Optional, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import BoundaryNorm, ListedColormap  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

from .policy import PolicyTable  # noqa: E402

_PALETTE = ["#f2f2f2", "#4c78a8", "#f58518", "#54a24b", "#e45756", "#72b7b2", "#b279a2", "#9d755d"]


def plot_tradeoff(summaries: Sequence[dict], path: str, title: Optional[str] = None):
    """summaries: dicts from harness.summarize(), each with an optional 'group' key.
    Points sharing a group are joined in order of advisory count, so a sweep (e.g.
    several thresholds, or tables solved with different NMAC penalties) draws as a curve.
    """
    fig, ax = plt.subplots(figsize=(7.5, 5))
    groups = {}
    for s in summaries:
        groups.setdefault(s.get("group") or s["label"], []).append(s)
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    for i, (g, items) in enumerate(groups.items()):
        items = sorted(items, key=lambda s: s["advisories"])
        x = [s["advisories"] for s in items]
        y = [s["nmacs"] for s in items]
        ax.plot(x, y, "o-" if len(items) > 1 else "o", color=colors[i % len(colors)], label=g, ms=7)
        for j, s in enumerate(items):
            ax.annotate(s["label"], (s["advisories"], s["nmacs"]), textcoords="offset points",
                        xytext=(6, 6 + 11 * (j % 3)), fontsize=7,
                        bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.8))
    base = summaries[0]["baseline_nmacs"]
    ax.axhline(base, color="gray", ls="--", lw=1)
    ax.annotate(f"no maneuver: {base} NMACs", (0.995, base), xycoords=("axes fraction", "data"),
                textcoords="offset points", xytext=(0, 4), ha="right", fontsize=8, color="gray")
    ax.set_xlabel("advisories issued (burns commanded)")
    ax.set_ylabel("NMACs")
    n = summaries[0]["n_encounters"]
    ax.set_title(title or f"Advisories vs NMACs over {n} encounters (lower-left is better)")
    xmax = max(s["advisories"] for s in summaries)
    ax.set_xlim(-0.02 * max(1, xmax), 1.12 * max(1, xmax))
    ax.set_ylim(bottom=-0.02 * max(1, ax.get_ylim()[1]))
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _tau_grid_s(table: PolicyTable):
    if "tau" in table.axes:
        return np.asarray(table.grids["tau"]) * table.units["tau_unit_s"]
    return np.asarray(table.grids["k"]) * table.dt_s


def plot_advisory_map(table: PolicyTable, path: str, sigma_km: Optional[object] = None,
                      f: int = 0, nmac_radius_km: Optional[float] = None,
                      traces: Optional[Sequence[Sequence[tuple]]] = None,
                      time_unit: str = "h"):
    """tau (x) vs m (y) map of the recommended action at a given f.

    sigma_km : None -> the middle sigma bin (if the table has a sigma axis);
               float -> that value; callable tau_s -> km -> follow a sigma(tau) curve.
    traces   : optional list of episode traces (harness keep_trace) drawn on top as
               (tau, m) paths, to see where real encounters travel through the map.
    """
    tau_s = _tau_grid_s(table)
    m_km = np.asarray(table.grids["m"]) * table.units["m_unit_km"]
    pol = table.policy
    ax_names = list(table.axes)

    if "f" in ax_names:
        fi = int(np.argmin(np.abs(np.asarray(table.grids["f"]) - f)))
        pol = np.take(pol, fi, axis=ax_names.index("f"))
        ax_names.remove("f")
    # now ax_names is a permutation of {tau|k, m, [sigma]}
    t_name = "tau" if "tau" in ax_names else "k"
    sigma_label = ""
    if "sigma" in ax_names:
        s_ax = ax_names.index("sigma")
        sig_grid = np.asarray(table.grids["sigma"]) * table.units["sigma_unit_km"]
        if callable(sigma_km):
            # follow sigma(tau): pick, for every tau column, the nearest sigma bin
            moved = np.moveaxis(pol, [ax_names.index(t_name), ax_names.index("m"), s_ax], [0, 1, 2])
            idx = [int(np.argmin(np.abs(sig_grid - sigma_km(t)))) for t in tau_s]
            Z = np.stack([moved[i, :, j] for i, j in enumerate(idx)], axis=0)
            sigma_label = ", sigma following sigma(tau)"
        else:
            j = len(sig_grid) // 2 if sigma_km is None else int(np.argmin(np.abs(sig_grid - sigma_km)))
            pol2 = np.take(pol, j, axis=s_ax)
            names2 = [a for a in ax_names if a != "sigma"]
            Z = np.moveaxis(pol2, [names2.index(t_name), names2.index("m")], [0, 1])
            sigma_label = f", sigma = {sig_grid[j]:.2f} km"
    else:
        Z = np.moveaxis(pol, [ax_names.index(t_name), ax_names.index("m")], [0, 1])

    scale = {"h": 3600.0, "d": 86400.0, "s": 1.0}[time_unit]
    n_act = len(table.actions)
    cmap = ListedColormap([_PALETTE[i % len(_PALETTE)] for i in range(n_act)])
    norm = BoundaryNorm(np.arange(-0.5, n_act + 0.5, 1), cmap.N)

    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    ax.pcolormesh(tau_s / scale, m_km, Z.T, cmap=cmap, norm=norm, shading="nearest")
    if nmac_radius_km:
        for s in (-1, 1):
            ax.axhline(s * nmac_radius_km, color="k", ls=":", lw=1)
    if traces:
        for tr in traces:
            rows = []
            for row in tr:                      # row = (t, tau, m, sigma, f_after, action)
                rows.append(row)
                if row[4] >= 1:                 # keep up to and including the burn update
                    break
            a = np.array([(row[1], row[2]) for row in rows])
            ax.plot(a[:, 0] / scale, a[:, 1], "-o", ms=3, lw=1, color="k", alpha=0.6)
    ax.invert_xaxis()
    ax.set_xlabel(f"estimated time to TCA, tau ({time_unit})  (time runs left to right)")
    ax.set_ylabel("estimated miss m (km)")
    ax.set_title(f"Recommended action, f = {f}{sigma_label}")
    ax.legend(handles=[Patch(color=_PALETTE[i % len(_PALETTE)], label=n)
                       for i, n in enumerate(table.actions.names)],
              fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
