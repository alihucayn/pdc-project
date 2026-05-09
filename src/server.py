"""Parameter Server process.

Active only when the active mode is PS. In RAR mode the server idles (no
gradients arrive on grad_q). The server tracks active workers via heartbeats
relayed by the controller through its own mode_q channel: a worker that is
declared failed is dropped from the per-iteration roster.
"""
import os
import sys
import signal
import time
from queue import Empty
import numpy as np

if __package__ is None or __package__ == "":
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from src.messages import ParamMsg, ModeMsg, MODE_PS, MODE_RAR, SHUTDOWN
    from src.substrate import send
else:
    from .messages import ParamMsg, ModeMsg, MODE_PS, MODE_RAR, SHUTDOWN
    from .substrate import send


def server_main(n, queues, config, server_mode_q, server_alive_q):
    """Server entry point.

    server_mode_q       receives ModeMsg / set([alive_wids]) / SHUTDOWN
    server_alive_q      receives the latest set of alive worker ids
    """
    signal.signal(signal.SIGINT, signal.SIG_IGN)

    alpha = config.get("alpha", 0.0)
    dim = config["dim"]
    grad_q = queues["grad_q"]
    param_qs = queues["param_qs"]
    current_mode = config.get("initial_mode", MODE_RAR)
    alive = set(range(n))

    pending = {}  # iter -> {wid: grad}
    last_iter_done = -1

    while True:
        # Drain control messages
        try:
            while True:
                msg = server_mode_q.get_nowait()
                if msg == SHUTDOWN:
                    return
                if isinstance(msg, ModeMsg):
                    current_mode = msg.mode
                elif isinstance(msg, set):
                    alive = msg
        except Empty:
            pass

        # Drain alive set updates
        try:
            while True:
                alive = server_alive_q.get_nowait()
        except Empty:
            pass

        if current_mode != MODE_PS:
            time.sleep(0.005)
            continue

        # Wait for at least one gradient (with timeout so we can re-check mode)
        try:
            msg = grad_q.get(timeout=0.05)
        except Empty:
            continue

        bucket = pending.setdefault(msg.iter, {})
        bucket[msg.wid] = msg.grad

        # Try to flush any iteration whose roster is satisfied.
        # An iteration is satisfied when we've received gradients from every
        # currently-alive worker.
        flushed = []
        for it_idx in sorted(pending.keys()):
            b = pending[it_idx]
            # In PS we accept partial rosters: any alive worker whose grad we
            # already have is counted. After a small wait window, we flush.
            satisfied = alive.issubset(b.keys())
            stale = (time.time() - b.get("__t0", time.time())) > config.get("ps_iter_timeout", 1.0)
            if "__t0" not in b:
                b["__t0"] = time.time()
            if satisfied or stale:
                # average
                grads = [g for w, g in b.items() if w != "__t0"]
                if not grads:
                    continue
                avg = np.mean(np.stack(grads, axis=0), axis=0)
                # broadcast to alive workers
                for wid in alive:
                    try:
                        send(param_qs[wid], ParamMsg(it_idx, avg), alpha)
                    except Exception:
                        pass
                flushed.append(it_idx)
        for it_idx in flushed:
            del pending[it_idx]
