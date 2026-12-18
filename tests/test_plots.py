import os

import numpy as np

from nmac_sim.plots import plot_advisory_map, plot_tradeoff
from nmac_sim.policy import ActionSet, PolicyTable

ACTS = ActionSet(["none", "up", "down"], [[0, 0, 0], [0, 0.01, 0], [0, -0.01, 0]])
TAU = np.array([6.0, 12.0, 24.0, 48.0])
M = np.linspace(-4, 4, 17)
SIG = np.array([0.5, 1.0, 2.0])
UN = dict(tau_unit_s=3600.0, m_unit_km=1.0, sigma_unit_km=1.0)


def _pol(shape):
    p = np.zeros(shape, dtype=int)
    p[..., :, :] = 0
    return p


def _check(path):
    assert os.path.getsize(path) > 5000


def test_map_with_all_axes_float_sigma_and_callable_sigma(tmp_path):
    pol = np.zeros((4, 17, 3, 2), dtype=int)
    pol[1:, 9:13, :, 0] = 1
    pol[1:, 4:8, :, 0] = 2
    t = PolicyTable(pol, ("tau", "m", "sigma", "f"), dict(tau=TAU, m=M, sigma=SIG, f=np.array([0.0, 1.0])),
                    ACTS, units=UN)
    plot_advisory_map(t, str(tmp_path / "a.png"), nmac_radius_km=1.0)
    plot_advisory_map(t, str(tmp_path / "b.png"), sigma_km=2.0, f=0)
    plot_advisory_map(t, str(tmp_path / "c.png"), sigma_km=lambda s: 0.5 + s / 86400.0)
    for n in "abc":
        _check(tmp_path / f"{n}.png")


def test_map_for_k_axis_table_without_sigma_or_f(tmp_path):
    pol = np.zeros((4, 17), dtype=int)
    pol[2:, 9:12] = 1
    t = PolicyTable(pol, ("k", "m"), dict(k=np.arange(4.0), m=M), ACTS, dt_s=6 * 3600.0)
    plot_advisory_map(t, str(tmp_path / "k.png"), nmac_radius_km=1.0, time_unit="d")
    _check(tmp_path / "k.png")


def test_map_with_unusual_axis_order_and_traces(tmp_path):
    pol = np.zeros((2, 17, 4, 3), dtype=int)            # f, m, tau, sigma
    pol[0, 9:13, 1:, :] = 1
    t = PolicyTable(pol, ("f", "m", "tau", "sigma"),
                    dict(f=np.array([0.0, 1.0]), m=M, tau=TAU, sigma=SIG), ACTS, units=UN)
    trace = [(0.0, 40 * 3600.0, 1.0, 1.0, 0, 0), (1.0, 30 * 3600.0, 0.5, 1.0, 1, 1), (2.0, 20 * 3600.0, 3.0, 1.0, 1, 0)]
    plot_advisory_map(t, str(tmp_path / "o.png"), traces=[trace])
    _check(tmp_path / "o.png")


def test_map_slice_content_is_correct():
    """The plotted array must equal the table's own lookups (guards axis bookkeeping)."""
    import matplotlib
    matplotlib.use("Agg")
    pol = np.zeros((2, 17, 4, 3), dtype=int)
    pol[0, 9:13, 1:, 0] = 1
    pol[0, 2:5, 2:, 0] = 2
    t = PolicyTable(pol, ("f", "m", "tau", "sigma"),
                    dict(f=np.array([0.0, 1.0]), m=M, tau=TAU, sigma=SIG), ACTS, units=UN)
    import matplotlib.pyplot as plt
    captured = {}
    orig = plt.Axes.pcolormesh

    def spy(self, x, y, Z, *a, **k):
        captured["Z"] = np.array(Z)
        return orig(self, x, y, Z, *a, **k)

    plt.Axes.pcolormesh = spy
    try:
        plot_advisory_map(t, "/tmp/_spy.png", sigma_km=0.5, f=0)
    finally:
        plt.Axes.pcolormesh = orig
    Z = captured["Z"]                       # shape (n_m, n_tau) after the transpose inside the function
    for i, tau in enumerate(TAU):
        for j, m in enumerate(M):
            assert Z[j, i] == t.lookup(tau * 3600, m, 0.5, 0)[0]


def test_tradeoff_plot(tmp_path):
    s = [dict(label="a", group="g1", advisories=10, nmacs=5, baseline_nmacs=20, n_encounters=100),
         dict(label="b", group="g1", advisories=30, nmacs=2, baseline_nmacs=20, n_encounters=100),
         dict(label="c", advisories=18, nmacs=4, baseline_nmacs=20, n_encounters=100)]
    plot_tradeoff(s, str(tmp_path / "t.png"))
    _check(tmp_path / "t.png")
