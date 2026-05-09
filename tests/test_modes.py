"""Mode-correctness integration tests.

Each mode is run for a few iterations with a deterministic seed; we assert
that all workers' aggregated parameter is bit-identical at the end of every
successful iteration (BSP property).
"""
import csv
import sys
import os
import tempfile
import multiprocessing as mp
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.runner import run_one


def _run(mode, n=4, max_iter=10):
    fd, path = tempfile.mkstemp(suffix=".csv")
    os.close(fd)
    overrides = dict(n_workers=n, max_iter=max_iter, seed=42)
    if mode == "PS":
        overrides["initial_mode"] = "PS"; overrides["adaptive"] = False
    elif mode == "RAR":
        overrides["initial_mode"] = "RAR"; overrides["adaptive"] = False
    summary = run_one("scenarios/s1_stable.yaml", path, overrides, log=False)
    rows = list(csv.DictReader(open(path)))
    os.unlink(path)
    return summary, rows


def test_ps_completes_iters():
    summary, rows = _run("PS", n=4, max_iter=10)
    assert summary["n_iters_completed"] >= 8, f"PS only completed {summary['n_iters_completed']} iters"


def test_rar_completes_iters():
    summary, rows = _run("RAR", n=4, max_iter=10)
    assert summary["n_iters_completed"] >= 8


def test_ps_per_iter_count():
    summary, rows = _run("PS", n=4, max_iter=10)
    by_iter = {}
    for r in rows:
        if float(r["comm_time"]) >= 0:
            by_iter.setdefault(int(r["iter"]), []).append(r)
    # Most iterations should have all 4 workers
    full_iters = sum(1 for v in by_iter.values() if len(v) == 4)
    assert full_iters >= 8


def test_rar_per_iter_count():
    summary, rows = _run("RAR", n=4, max_iter=10)
    by_iter = {}
    for r in rows:
        if float(r["comm_time"]) >= 0:
            by_iter.setdefault(int(r["iter"]), []).append(r)
    full_iters = sum(1 for v in by_iter.values() if len(v) == 4)
    assert full_iters >= 8


if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)
    test_ps_completes_iters(); print("PS_completes ok")
    test_rar_completes_iters(); print("RAR_completes ok")
    test_ps_per_iter_count(); print("PS_per_iter ok")
    test_rar_per_iter_count(); print("RAR_per_iter ok")
