"""Run the full experiment matrix:

    scenarios x {PS, RAR, ADAPT} x N in {4, 6, 8} x reps

Writes per-run CSVs and an aggregate summary CSV with bootstrapped 95% CIs.
"""
import os
import sys
import json
import csv
import time
import argparse
import multiprocessing as mp
from pathlib import Path

import numpy as np

if __package__ is None or __package__ == "":
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from src.runner import run_one
    from src.messages import MODE_PS, MODE_RAR
else:
    from .runner import run_one
    from .messages import MODE_PS, MODE_RAR


def bootstrap_ci(data, statistic=np.mean, n_boot=1000, ci=0.95, seed=0):
    rng = np.random.default_rng(seed)
    if len(data) == 0:
        return 0.0, 0.0, 0.0
    arr = np.asarray(data)
    boots = np.array([statistic(rng.choice(arr, size=len(arr), replace=True))
                       for _ in range(n_boot)])
    lo = np.percentile(boots, (1 - ci) / 2 * 100)
    hi = np.percentile(boots, (1 + ci) / 2 * 100)
    return float(statistic(arr)), float(lo), float(hi)


CONFIGS = {
    "PS":    dict(initial_mode=MODE_PS,  adaptive=False),
    "RAR":   dict(initial_mode=MODE_RAR, adaptive=False),
    "ADAPT": dict(initial_mode=MODE_RAR, adaptive=True),
}


def run_matrix(scenarios, n_workers_list, reps, out_dir, max_iter=None, seed_base=1000):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []  # per-run summary rows

    for scen in scenarios:
        scen_name = Path(scen).stem
        for n in n_workers_list:
            for cfg_name, cfg_overrides in CONFIGS.items():
                rep_summaries = []
                for rep in range(reps):
                    overrides = dict(cfg_overrides)
                    overrides["n_workers"] = n
                    overrides["seed"] = seed_base + rep * 7
                    if max_iter is not None:
                        overrides["max_iter"] = max_iter
                    out_csv = out_dir / f"{scen_name}_{cfg_name}_n{n}_r{rep}.csv"
                    print(f"[exp] {scen_name} {cfg_name} n={n} rep={rep} ...", flush=True)
                    t0 = time.time()
                    summary = run_one(scen, out_csv, overrides, log=False)
                    dt = time.time() - t0
                    summary["wall"] = dt
                    summary["scenario"] = scen_name
                    summary["config"] = cfg_name
                    summary["n_workers"] = n
                    summary["rep"] = rep
                    rep_summaries.append(summary)
                    print(f"      iters={summary['n_iters_completed']} "
                          f"mean_iter={summary['mean_iter_time']*1000:.2f}ms "
                          f"switches={summary['n_mode_switches']} "
                          f"({dt:.1f}s)", flush=True)
                # Aggregate across reps
                mean_iters = [s["mean_iter_time"] for s in rep_summaries]
                p95s       = [s["p95_iter_time"] for s in rep_summaries]
                throughputs = [s["throughput_iters_per_sec"] for s in rep_summaries]
                bytes_totals = [s["total_bytes"] for s in rep_summaries]
                recoveries = [s["fail_recovery_sec"] for s in rep_summaries
                              if s["fail_recovery_sec"] is not None]

                m, lo, hi = bootstrap_ci(mean_iters)
                row = dict(
                    scenario=scen_name, config=cfg_name, n_workers=n, reps=reps,
                    mean_iter_ms=m * 1000, mean_iter_lo_ms=lo * 1000, mean_iter_hi_ms=hi * 1000,
                    p95_iter_ms=np.mean(p95s) * 1000,
                    throughput=np.mean(throughputs),
                    total_bytes=int(np.mean(bytes_totals)),
                    n_completed=int(np.mean([s["n_iters_completed"] for s in rep_summaries])),
                    n_switches=float(np.mean([s["n_mode_switches"] for s in rep_summaries])),
                    n_failures=float(np.mean([s["n_failures"] for s in rep_summaries])),
                    fail_recovery_sec=(float(np.mean(recoveries)) if recoveries else None),
                )
                rows.append(row)
                print(f"  -> agg mean={m*1000:.2f} ms [{lo*1000:.2f}, {hi*1000:.2f}]", flush=True)

    # Write aggregate summary
    out_summary = out_dir / "summary.csv"
    fields = list(rows[0].keys())
    with open(out_summary, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    print(f"\n[exp] wrote summary to {out_summary}")
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenarios", nargs="+", default=[
        "scenarios/s1_stable.yaml",
        "scenarios/s2_high_latency.yaml",
        "scenarios/s3_node_failure.yaml",
        "scenarios/s4_dynamic.yaml",
    ])
    ap.add_argument("--n", nargs="+", type=int, default=[4, 6, 8])
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--max-iter", type=int, default=60)
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    run_matrix(args.scenarios, args.n, args.reps, args.out, max_iter=args.max_iter)


if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)
    main()
