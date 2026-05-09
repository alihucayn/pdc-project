"""Worker process loop.

Each worker generates a synthetic gradient per iteration and exchanges it via
the substrate using the mode dictated by the controller. Mode is read from a
non-blocking control channel at the top of each iteration; a directive
published during iteration i takes effect at iteration i+1.
"""
import os
import sys
import time
import signal
import threading
from queue import Empty

import numpy as np

# Allow running directly or as a module
if __package__ is None or __package__ == "":
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from src.messages import (
        GradMsg, ParamMsg, RingMsg, HeartbeatMsg, ModeMsg,
        IterEvent, MODE_PS, MODE_RAR, SHUTDOWN,
    )
    from src.substrate import send, recv
else:
    from .messages import (
        GradMsg, ParamMsg, RingMsg, HeartbeatMsg, ModeMsg,
        IterEvent, MODE_PS, MODE_RAR, SHUTDOWN,
    )
    from .substrate import send, recv


# ---------------------------------------------------------------------------
# Ring AllReduce (peer-to-peer)
# ---------------------------------------------------------------------------

def _split_chunks(vec, n):
    """Split vec into n contiguous chunks (last chunk absorbs remainder)."""
    base = len(vec) // n
    chunks = []
    for i in range(n):
        lo = i * base
        hi = lo + base if i < n - 1 else len(vec)
        chunks.append(vec[lo:hi].copy())
    return chunks


def ring_allreduce(grad, wid, n, queues, alpha, step_timeout=0.4):
    """Bandwidth-optimal scatter-reduce + allgather over a logical ring.

    Returns the averaged gradient vector, or raises RuntimeError on a
    step timeout (interpreted upstream as the ring breaking).
    """
    chunks = _split_chunks(grad, n)
    right = (wid + 1) % n
    left_in_q = queues["ring_in_qs"][wid]
    right_in_q = queues["ring_in_qs"][right]

    # Scatter-reduce: N-1 steps. Worker i sends chunk (i-step) and accumulates
    # into chunk (i-step-1).
    for step in range(n - 1):
        send_idx = (wid - step) % n
        recv_idx = (wid - step - 1) % n
        send(right_in_q, RingMsg("SR", step, send_idx, chunks[send_idx]), alpha)
        msg = recv(left_in_q, 0.0, timeout=step_timeout)
        if msg is None:
            raise RuntimeError(f"worker {wid}: ring scatter-reduce step {step} timeout")
        chunks[msg.chunk_idx] = chunks[msg.chunk_idx] + msg.data

    # All-gather: N-1 steps. Worker i sends chunk (i-step+1), overwrites chunk (i-step).
    for step in range(n - 1):
        send_idx = (wid - step + 1) % n
        recv_idx = (wid - step) % n
        send(right_in_q, RingMsg("AG", step, send_idx, chunks[send_idx]), alpha)
        msg = recv(left_in_q, 0.0, timeout=step_timeout)
        if msg is None:
            raise RuntimeError(f"worker {wid}: ring allgather step {step} timeout")
        chunks[msg.chunk_idx] = msg.data

    return np.concatenate(chunks) / n


# ---------------------------------------------------------------------------
# PS communication path (worker side)
# ---------------------------------------------------------------------------

def ps_exchange(grad, wid, it, queues, alpha, timeout=10.0):
    send(queues["grad_q"], GradMsg(wid, it, grad), alpha)
    msg = recv(queues["param_qs"][wid], 0.0, timeout=timeout)
    if msg is None:
        raise RuntimeError(f"worker {wid}: PS broadcast timeout iter {it}")
    return msg.param


# ---------------------------------------------------------------------------
# Worker main
# ---------------------------------------------------------------------------

def worker_main(wid, n, queues, config):
    """Worker process entry point.

    Parameters
    ----------
    wid : int            Worker id, 0..n-1
    n : int              Total worker count
    queues : dict        Queue topology from substrate.make_queues
    config : dict        Run config (seed, dim, max_iter, alpha, initial_mode,
                          fail_at_iter, fail_after_seconds)
    """
    # Ignore SIGINT; the runner handles cleanup.
    signal.signal(signal.SIGINT, signal.SIG_IGN)

    rng = np.random.default_rng(config["seed"] + 1000 * wid)
    dim = config["dim"]
    max_iter = config["max_iter"]
    initial_alpha = config.get("alpha", 0.0)
    current_mode = config.get("initial_mode", MODE_RAR)
    metrics_q = queues["metrics_q"]
    mode_q = queues["mode_qs"][wid]
    heartbeat_q = queues["heartbeat_q"]

    # Failure injection: worker self-terminates at the configured iteration.
    fail_at = config.get("fail_at_iter", {}).get(wid, None)

    # Bytes-per-message accounting (used by metrics)
    bytes_per_grad = dim * 8

    start_time = time.time()

    # Background heartbeat thread keeps emitting liveness signals even when
    # the main loop is blocked on a ring get() call.
    hb_iter_box = [0]
    hb_stop = threading.Event()

    def _hb_loop():
        while not hb_stop.is_set():
            try:
                heartbeat_q.put_nowait(HeartbeatMsg(wid, hb_iter_box[0], time.time()))
            except Exception:
                pass
            time.sleep(0.05)

    hb_thread = threading.Thread(target=_hb_loop, daemon=True)
    hb_thread.start()

    try:
        _run_loop(wid, n, queues, config, mode_q, current_mode, rng, dim,
                  max_iter, initial_alpha, fail_at, bytes_per_grad, metrics_q,
                  hb_iter_box)
    finally:
        hb_stop.set()
    return


def _run_loop(wid, n, queues, config, mode_q, current_mode, rng, dim,
              max_iter, initial_alpha, fail_at, bytes_per_grad, metrics_q,
              hb_iter_box):
    for it in range(max_iter):
        hb_iter_box[0] = it
        # 1) Failure injection (self-termination, simulates fail-stop)
        if fail_at is not None and it >= fail_at:
            # Emit a final iteration-loss event then exit.
            metrics_q.put(IterEvent(wid, it, "FAIL", -1.0, 0))
            os._exit(7)  # hard exit; mimics a crashed process

        # 2) Drain mode messages (last one wins)
        new_mode = None
        while True:
            try:
                msg = mode_q.get_nowait()
                if msg == SHUTDOWN:
                    return
                if isinstance(msg, ModeMsg):
                    new_mode = msg.mode
            except Empty:
                break
        if new_mode is not None:
            current_mode = new_mode

        # 3) Heartbeat handled by background thread.

        # 4) Generate synthetic gradient
        grad = rng.standard_normal(dim).astype(np.float64)

        # 5) Communicate
        t0 = time.perf_counter()
        try:
            if current_mode == MODE_PS:
                _ = ps_exchange(grad, wid, it, queues, initial_alpha)
                bytes_sent = bytes_per_grad  # one push (broadcast leg shared)
            elif current_mode == MODE_RAR:
                _ = ring_allreduce(grad, wid, n, queues, initial_alpha)
                bytes_sent = 2 * (n - 1) * (bytes_per_grad // n)
            else:
                raise RuntimeError(f"unknown mode {current_mode!r}")
        except RuntimeError as e:
            metrics_q.put(IterEvent(wid, it, current_mode + "_ERR", -1.0, 0))
            # On RAR step timeout, drop into a soft-stall and wait for a mode change.
            # Drain and discard any straggler ring messages so the next iteration starts clean.
            time.sleep(0.05)
            _drain(queues["ring_in_qs"][wid])
            continue
        t1 = time.perf_counter()

        # 6) Emit metrics
        metrics_q.put(IterEvent(wid, it, current_mode, t1 - t0, bytes_sent))

    # Done.
    return


def _drain(q):
    """Discard everything currently in q (best-effort)."""
    try:
        while True:
            q.get_nowait()
    except Empty:
        pass
