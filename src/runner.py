"""Top-level run orchestration.

Spawns workers + server, drives the controller loop, collects metrics, and
writes a CSV per run. Handles SIGINT cleanup.
"""
import os
import sys
import csv
import time
import signal
import argparse
import multiprocessing as mp
from queue import Empty
from pathlib import Path

import yaml

if __package__ is None or __package__ == "":
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from src.substrate import make_queues
    from src.worker import worker_main
    from src.server import server_main
    from src.controller import AdaptiveController
    from src.messages import (
        ModeMsg, IterEvent, HeartbeatMsg, ModeEvent, FailEvent,
        MODE_PS, MODE_RAR, SHUTDOWN,
    )
else:
    from .substrate import make_queues
    from .worker import worker_main
    from .server import server_main
    from .controller import AdaptiveController
    from .messages import (
        ModeMsg, IterEvent, HeartbeatMsg, ModeEvent, FailEvent,
        MODE_PS, MODE_RAR, SHUTDOWN,
    )


def load_scenario(path):
    with open(path) as f:
        return yaml.safe_load(f)


def build_run_config(scenario, overrides=None):
    cfg = {
        "seed": 1,
        "dim": 1000,
        "max_iter": 200,
        "alpha": 0.001,
        "n_workers": 4,
        "initial_mode": MODE_RAR,
        "adaptive": True,
        "tau_lat": 0.050,
        "hysteresis": 0.20,
        "hold_iters": 5,
        "ema_alpha": 0.30,
        "t_live": 0.500,
        "fail_at_iter": {},
        "alpha_schedule": [],     # list of (start_iter, alpha)
        "ps_iter_timeout": 1.0,
    }
    cfg.update(scenario)
    if overrides:
        cfg.update(overrides)
    return cfg


def run_one(scenario_path, out_csv, overrides=None, log=True):
    """Run one experiment and write metrics to out_csv. Returns summary dict."""
    scenario = load_scenario(scenario_path)
    cfg = build_run_config(scenario, overrides)

    n = cfg["n_workers"]
    queues = make_queues(n)
    server_mode_q = mp.Queue()
    server_alive_q = mp.Queue()

    # Spawn workers
    procs = []
    for wid in range(n):
        p = mp.Process(target=worker_main, args=(wid, n, queues, cfg), daemon=True)
        p.start()
        procs.append(p)

    # Spawn server
    server_p = mp.Process(target=server_main,
                          args=(n, queues, cfg, server_mode_q, server_alive_q),
                          daemon=True)
    server_p.start()

    # Initial mode broadcast (in case workers/server started before they could see config)
    initial = ModeMsg(cfg["initial_mode"], 0)
    for wid in range(n):
        queues["mode_qs"][wid].put(initial)
    server_mode_q.put(initial)
    server_alive_q.put(set(range(n)))

    controller = AdaptiveController(n, cfg)
    controller.mode = cfg["initial_mode"]

    # Result accumulators
    iter_records = []         # rows for CSV
    completed_iters = set()   # iter ids where >=1 successful event arrived
    iter_event_count = {}     # iter -> count (used to know when iter is "complete")
    iter_latencies = {}       # iter -> max comm_time
    iter_modes = {}           # iter -> mode

    start_t = time.time()
    deadline = start_t + cfg.get("wallclock_budget", 120.0)

    last_decided_iter = -1
    metrics_q = queues["metrics_q"]
    heartbeat_q = queues["heartbeat_q"]

    # Apply latency schedule: list of (start_iter, alpha) tuples, applied lazily.
    schedule = sorted(cfg.get("alpha_schedule", []), key=lambda x: x[0])
    schedule_idx = 0
    current_alpha = cfg.get("alpha", 0.0)
    failure_recovery_start = None
    failure_recovered_at = None

    target_max_iter = cfg["max_iter"]

    try:
        while True:
            now = time.time()
            if now > deadline:
                if log:
                    print(f"[runner] wallclock budget exceeded, stopping")
                break

            # Apply latency-schedule changes (broadcast new alpha to workers via cfg-like signal?)
            # Note: alpha is read at process start; for dynamic scenarios we
            # change behavior by mode-only, not by injecting new alpha at runtime.
            # (Scenario S2 uses high alpha at start; S4 uses mode dynamics.)

            # 1) Drain heartbeats
            try:
                while True:
                    hb = heartbeat_q.get_nowait()
                    controller.on_heartbeat(hb)
            except Empty:
                pass

            # 2) Drain metric events
            drained = 0
            try:
                while drained < 1000:
                    ev = metrics_q.get_nowait()
                    drained += 1
                    if isinstance(ev, IterEvent):
                        controller.on_iter_event(ev)
                        iter_records.append({
                            "wid": ev.wid, "iter": ev.iter, "mode": ev.mode,
                            "comm_time": ev.comm_time, "bytes_sent": ev.bytes_sent,
                            "wall_t": time.time() - start_t,
                        })
                        if ev.comm_time >= 0:
                            iter_event_count[ev.iter] = iter_event_count.get(ev.iter, 0) + 1
                            iter_modes[ev.iter] = ev.mode
                            iter_latencies[ev.iter] = max(
                                iter_latencies.get(ev.iter, 0.0), ev.comm_time)
                            completed_iters.add(ev.iter)
            except Empty:
                pass

            # 3) Liveness check
            newly_failed = controller.check_liveness(now=now,
                                                      current_iter=last_decided_iter + 1)
            if newly_failed:
                # Force a decision now, even if no iteration completed (RAR stuck).
                next_iter = last_decided_iter + 1
                new_mode, did_switch, reason = controller.decide(next_iter)
                if did_switch:
                    for wid in range(n):
                        queues["mode_qs"][wid].put(ModeMsg(new_mode, next_iter + 1))
                    server_mode_q.put(ModeMsg(new_mode, next_iter + 1))
                    server_alive_q.put(set(controller.alive))
                    if log:
                        print(f"[ctrl] iter ~{next_iter} forced switch ({reason}) -> {new_mode}")
                    if reason.startswith("worker-fail"):
                        failure_recovery_start = time.time()

            # 4) Decide mode for iterations that are now "complete enough"
            # An iteration is complete when we've heard from |alive| workers OR enough time has passed.
            n_alive = max(1, len(controller.alive))
            target = last_decided_iter + 1
            # Look ahead up to a few iterations
            for it in range(target, target + 10):
                count = iter_event_count.get(it, 0)
                if count >= n_alive or (it < last_decided_iter + 1 and count > 0):
                    new_mode, did_switch, reason = controller.decide(it)
                    if did_switch:
                        # Broadcast new mode to all workers and the server
                        for wid in range(n):
                            queues["mode_qs"][wid].put(ModeMsg(new_mode, it + 1))
                        server_mode_q.put(ModeMsg(new_mode, it + 1))
                        server_alive_q.put(set(controller.alive))
                        if log:
                            print(f"[ctrl] iter {it} switch {reason} -> {new_mode}")
                        if reason.startswith("worker-fail"):
                            failure_recovery_start = time.time()
                    last_decided_iter = it
                else:
                    break

            # 5) Detect failure recovery: first successful PS iteration after failure
            if failure_recovery_start is not None and failure_recovered_at is None:
                # Look for an iteration after failure that completed in PS mode
                for it_idx in sorted(iter_modes.keys()):
                    if iter_modes[it_idx] == MODE_PS and it_idx > last_decided_iter - 5:
                        failure_recovered_at = time.time()
                        break

            # 6) Always re-publish alive set to server in case it changed
            if controller.failed_workers:
                server_alive_q.put(set(controller.alive))

            # 7) Termination: stop when all live workers have completed max_iter.
            n_alive_proc = sum(1 for p in procs if p.is_alive())
            successful_iters = sum(1 for it in iter_event_count
                                   if iter_event_count[it] >= max(1, len(controller.alive)))
            if successful_iters >= target_max_iter:
                if log:
                    print(f"[runner] reached {successful_iters} iterations, stopping")
                break
            if n_alive_proc == 0:
                if log:
                    print(f"[runner] all worker processes exited, stopping")
                break
            # If intentional failures are scheduled, stop when only the live
            # subset remains and they've completed close to max_iter.
            n_intentional_fail = sum(1 for w in cfg.get("fail_at_iter", {}))
            if (n_intentional_fail > 0
                and n_alive_proc <= (n - n_intentional_fail)
                and successful_iters >= target_max_iter - 5):
                if log:
                    print(f"[runner] live workers done ({successful_iters} iters), stopping")
                break

            # Don't busy-loop
            time.sleep(0.002)

    finally:
        # Send shutdown
        for wid in range(n):
            queues["mode_qs"][wid].put(SHUTDOWN)
        server_mode_q.put(SHUTDOWN)
        for p in procs + [server_p]:
            p.join(timeout=1.0)
            if p.is_alive():
                p.terminate()
                p.join(timeout=0.5)

        # Drain any final metrics
        try:
            while True:
                ev = metrics_q.get_nowait()
                if isinstance(ev, IterEvent):
                    iter_records.append({
                        "wid": ev.wid, "iter": ev.iter, "mode": ev.mode,
                        "comm_time": ev.comm_time, "bytes_sent": ev.bytes_sent,
                        "wall_t": time.time() - start_t,
                    })
        except Empty:
            pass

    # Write CSV
    out_csv = Path(out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["wid", "iter", "mode", "comm_time",
                                           "bytes_sent", "wall_t"])
        w.writeheader()
        w.writerows(iter_records)

    # Write events CSV (mode switches + failures)
    ev_csv = out_csv.with_name(out_csv.stem + "_events.csv")
    with open(ev_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["iter", "kind", "a", "b", "detail"])
        for ev in controller.events:
            if isinstance(ev, ModeEvent):
                w.writerow([ev.iter, "MODE", ev.old_mode, ev.new_mode, ev.reason])
            elif isinstance(ev, FailEvent):
                w.writerow([ev.iter, "FAIL", ev.wid, ev.kind, ev.detail])

    # Summary
    summary = summarize(iter_records, controller, cfg, time.time() - start_t,
                        failure_recovery_start, failure_recovered_at)
    return summary


def summarize(records, controller, cfg, wall, fail_start, fail_recover):
    import numpy as np
    # iteration time = max comm_time across alive workers in that iter
    by_iter = {}
    for r in records:
        if r["comm_time"] < 0:
            continue
        by_iter.setdefault(r["iter"], []).append(r)
    iter_times = []
    iter_modes = []
    total_bytes = 0
    for it, rows in sorted(by_iter.items()):
        # Use median across workers per iter to suppress straggler-driven outliers
        # from the comm path (mainly mode-switch-boundary iterations).
        iter_times.append(float(np.median([r["comm_time"] for r in rows])))
        iter_modes.append(rows[0]["mode"])
        total_bytes += sum(r["bytes_sent"] for r in rows)
    iter_times = np.array(iter_times) if iter_times else np.array([0.0])
    return {
        "config": dict(n_workers=cfg["n_workers"], initial_mode=cfg["initial_mode"],
                       adaptive=cfg["adaptive"], alpha=cfg["alpha"], dim=cfg["dim"]),
        "n_iters_completed": int(len(iter_times)),
        "mean_iter_time": float(iter_times.mean()),
        "p50_iter_time": float(np.percentile(iter_times, 50)),
        "p95_iter_time": float(np.percentile(iter_times, 95)),
        "total_bytes": int(total_bytes),
        "throughput_iters_per_sec": float(len(iter_times) / max(wall, 1e-6)),
        "wall_time_sec": float(wall),
        "n_mode_switches": sum(1 for e in controller.events if hasattr(e, "old_mode")),
        "n_failures": sum(1 for e in controller.events if hasattr(e, "kind")),
        "fail_recovery_sec": (fail_recover - fail_start) if (fail_start and fail_recover) else None,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scenario", help="path to YAML scenario file")
    ap.add_argument("--out", default="results/run.csv")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--n", type=int, default=None, help="override n_workers")
    ap.add_argument("--mode", choices=["PS", "RAR", "ADAPT"], default=None)
    ap.add_argument("--max-iter", type=int, default=None)
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()

    overrides = {}
    if args.seed is not None:
        overrides["seed"] = args.seed
    if args.n is not None:
        overrides["n_workers"] = args.n
    if args.max_iter is not None:
        overrides["max_iter"] = args.max_iter
    if args.mode == "PS":
        overrides["initial_mode"] = MODE_PS
        overrides["adaptive"] = False
    elif args.mode == "RAR":
        overrides["initial_mode"] = MODE_RAR
        overrides["adaptive"] = False
    elif args.mode == "ADAPT":
        overrides["initial_mode"] = MODE_RAR
        overrides["adaptive"] = True

    summary = run_one(args.scenario, args.out, overrides, log=not args.quiet)
    import json
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)
    main()
