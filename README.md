# Adaptive Distributed SGD Framework

Single-host simulation comparing **Parameter Server (PS)**, **Ring AllReduce (RAR)**,
and a proposed **Adaptive Hybrid** that switches between them at runtime based on
measured per-iteration latency and worker liveness.

CS-347 Parallel & Distributed Computing — Final Project
Saim Kaleem Arain (460353), Ali Hussain (477193), Labib Kamran (467183)

## Quick start

```bash
pip install -r requirements.txt
# One run on a chosen scenario
python -m src.runner scenarios/s4_dynamic.yaml --mode ADAPT --max-iter 50 --out results/run.csv
# Full experiment matrix (scenarios x configs x N x reps)
python -m src.experiments --reps 3 --n 4 6 --max-iter 50 --out results
# Plots and Markdown summary
python -m src.analyze
# Unit tests
python tests/test_controller.py
python tests/test_modes.py
```

## Layout

```
src/
  substrate.py      # Queue topology + latency injection (alpha)
  worker.py         # Worker process: PS comm + Ring AllReduce + heartbeat thread
  server.py         # Parameter Server aggregator (active in PS mode)
  controller.py     # Adaptive FSM: EMA latency, hysteresis, hold-time, fail-stop detector
  messages.py       # Named-tuple message types and constants
  runner.py         # Orchestrates one run; spawns processes, drives controller, writes CSVs
  experiments.py    # Sweep over scenarios x configs x N x reps; bootstrap CIs
  analyze.py        # Plots + Markdown summary report
scenarios/
  s1_stable.yaml          # Low latency, no failure
  s2_high_latency.yaml    # 10ms alpha; barrier-bound RAR loses
  s3_node_failure.yaml    # Worker 2 dies at iter 30
  s4_dynamic.yaml         # High latency + delayed failure (the headline scenario)
tests/
  test_controller.py      # Unit tests for the adaptive FSM
  test_modes.py           # Integration smoke tests for PS and RAR
```

## Mode summary

| Mode | Communication | Per-iter messages | Tolerates fail-stop |
|------|---------------|-------------------|---------------------|
| PS   | star, server-mediated | 2N | yes (skip worker) |
| RAR  | ring, scatter-reduce + allgather | 2(N-1) per worker | no (ring breaks) |
| ADAPT | starts in RAR; FSM switches to PS on high latency or worker death | inherits active mode | yes (via switch) |

## Adaptive FSM

```
RAR --[ema_lat > tau OR worker missing]--> PS
PS  --[ema_lat < tau*(1-h) AND all alive]-> RAR
```

with hysteresis `h=0.20` and minimum hold-time `k=4..5` iterations.
Switches commit at iteration boundaries (boundary-only transitions).

## Reproducibility

- Each run takes a single top-level seed (`seed`). Workers derive sub-seeds.
- Failure schedule is per-worker `fail_at_iter` map.
- Provenance fields recorded in every output CSV.
