"""Communication substrate: queue topology + latency injection.

Latency is injected uniformly inside the substrate (not in workers) so the same
worker code runs in both PS and RAR modes. The substrate exposes:

- Star topology (PS): grad_q (workers -> server), param_qs[i] (server -> worker i).
- Ring topology (RAR): ring_in_qs[i] (left neighbor -> worker i).
- Control plane: mode_qs[i], heartbeat_q.
- Metrics plane: metrics_q.
"""
import multiprocessing as mp
import time
from queue import Empty


def _sleep(alpha):
    if alpha and alpha > 0:
        time.sleep(alpha)


def send(q, msg, alpha=0.0):
    """Latency-injecting put. Models per-message α from the α/β model."""
    _sleep(alpha)
    q.put(msg)


def recv(q, alpha=0.0, timeout=None):
    """Latency-injecting get with optional timeout. Returns None on timeout."""
    try:
        msg = q.get(timeout=timeout)
    except Empty:
        return None
    _sleep(alpha)
    return msg


def make_queues(n_workers):
    """Construct the full queue topology for an n-worker run."""
    return {
        # PS topology
        "grad_q": mp.Queue(),
        "param_qs": [mp.Queue() for _ in range(n_workers)],
        # Ring topology - one inbound queue per worker
        "ring_in_qs": [mp.Queue() for _ in range(n_workers)],
        # Control plane
        "mode_qs": [mp.Queue() for _ in range(n_workers)],
        "heartbeat_q": mp.Queue(),
        # Metrics
        "metrics_q": mp.Queue(),
    }
