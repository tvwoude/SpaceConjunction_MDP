"""Evaluate lookup-table policies (and baselines) on an encounter suite.

Examples
  python run_suite.py --table mdp=my_table.npz --suite named --out results
  python run_suite.py --table lowpen=t1.npz --table highpen=t2.npz --suite mc --n 400 --jobs 2

Each --table is label=path. Tables that share the same label prefix before '@'
(e.g. mdp@10=t10.npz, mdp@100=t100.npz) are drawn as one curve in the trade-off plot.
Baselines: no-maneuver is implicit (the dashed line); add --threshold-sweep to also
run a fixed-lead-time threshold rule at several lead times (6, 12, 24, 48 h).
"""
import argparse
import json
import os

from nmac_sim.encounters import DAY, monte_carlo_suite, named_suite
from nmac_sim.harness import SimConfig, TrackerConfig, baseline_outcomes, evaluate, summarize
from nmac_sim.nmac import NMACVolume
from nmac_sim.plots import plot_advisory_map, plot_tradeoff
from nmac_sim.policy import LookupTablePolicy, PolicyTable, ThresholdPolicy


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--table", action="append", default=[], metavar="LABEL=PATH")
    ap.add_argument("--suite", choices=["named", "mc", "both"], default="named")
    ap.add_argument("--n", type=int, default=300, help="Monte Carlo encounters")
    ap.add_argument("--n-noise", type=int, default=20, help="tracker-noise replicates per named case")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--nmac-radius-km", type=float, default=1.0, help="PLACEHOLDER sphere radius")
    ap.add_argument("--update-hours", type=float, default=6.0)
    ap.add_argument("--tracker-mode", choices=["state", "direct"], default="state")
    ap.add_argument("--direct-sigma0-km", type=float, default=None,
                    help="direct mode: sigma of the observed miss at tau = 0 (km)")
    ap.add_argument("--direct-rate-km-per-day", type=float, default=None,
                    help="direct mode: growth of sigma per day of time to TCA (km/day)")
    ap.add_argument("--threshold-sweep", action="store_true",
                    help="also run a fixed-lead-time threshold rule at several lead times")
    ap.add_argument("--threshold-p", type=float, default=1e-3, help="collision-probability threshold for the rule")
    ap.add_argument("--map-sigma-km", type=float, default=None)
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    volume = NMACVolume.sphere(args.nmac_radius_km)
    tracker = TrackerConfig(mode=args.tracker_mode)
    if args.direct_sigma0_km is not None:
        tracker.direct_sigma0_km = args.direct_sigma0_km
    if args.direct_rate_km_per_day is not None:
        tracker.direct_rate_km_per_day = args.direct_rate_km_per_day
    cfg = SimConfig(nmac=volume, update_interval_s=args.update_hours * 3600.0, tracker=tracker)

    suite = []
    if args.suite in ("named", "both"):
        suite += named_suite(volume, n_noise=args.n_noise)
    if args.suite in ("mc", "both"):
        suite += monte_carlo_suite(args.n, volume, seed=args.seed)
    print(f"{len(suite)} encounters; computing no-maneuver truth ...")
    base = baseline_outcomes(suite, cfg, args.jobs)
    print(f"  {sum(b['nmac'] for b in base.values())} are true NMACs without maneuvering")

    tables = {}
    for spec in args.table:
        label, path = spec.split("=", 1)
        tables[label] = PolicyTable.load(path)
    if not tables and not args.threshold_sweep:
        ap.error("give at least one --table or --threshold-sweep")
    actions = next(iter(tables.values())).actions if tables else None
    if args.threshold_sweep and actions is None:
        from make_demo_table import actions  # noqa: F401  (fallback action set)

    runs = []   # (label, group, policy)
    for label, tb in tables.items():
        runs.append((label, label.split("@")[0], LookupTablePolicy(tb, name=label)))
    if args.threshold_sweep:
        for lead_h in (6, 12, 24, 48):
            runs.append((f"lead {lead_h} h", f"threshold rule (p > {args.threshold_p:g})",
                         ThresholdPolicy(lead_h * 3600.0, args.threshold_p, volume.scale_km, actions)))

    summaries, all_results = [], {}
    for label, group, pol in runs:
        print(f"running {label} ...")
        res = evaluate(suite, pol, actions, cfg, baseline=base, n_jobs=args.jobs,
                       keep_trace=(label in tables))
        s = summarize(res, label)
        s["group"] = group
        summaries.append(s)
        all_results[label] = res
        print(f"  advisories {s['advisories']:4d}  NMACs {s['nmacs']:4d} (no-maneuver {s['baseline_nmacs']})  "
              f"resolved {s['resolved']}  induced {s['induced']}  unnecessary {s['unnecessary_advisories']}  "
              f"dv {s['dv_total_mps']:.3f} m/s  out-of-grid lookups {s['out_of_grid_lookups']}")

    with open(os.path.join(args.out, "summary.json"), "w") as fh:
        json.dump(summaries, fh, indent=2)
    plot_tradeoff(summaries, os.path.join(args.out, "advisories_vs_nmacs.png"))
    for label, tb in tables.items():
        traces = [r["trace"] for r in all_results[label][:5]]
        sig = args.map_sigma_km
        plot_advisory_map(tb, os.path.join(args.out, f"advisory_map_{label.replace('@', '_')}.png"),
                          sigma_km=sig, f=0, nmac_radius_km=volume.scale_km, traces=traces)
    print("wrote", os.path.abspath(args.out))


if __name__ == "__main__":
    main()
