"""Adaptive controller.

Runs in the parent (runner) process. Subscribes to heartbeats and per-iteration
metric events and emits ModeMsg directives at iteration boundaries.

State machine:
    RAR  --[avg latency > tau_high  OR  worker missing]--> PS
    PS   --[avg latency < tau_low   AND all workers alive]-> RAR

with hysteresis margin h (tau_low = tau_high * (1 - h)) and minimum hold-time
k iterations. SWITCHING is implicit: the next iteration runs under the new mode.
"""
import time
from collections import defaultdict, deque

from .messages import ModeMsg, ModeEvent, FailEvent, MODE_PS, MODE_RAR


class AdaptiveController:
    def __init__(self, n, config):
        self.n = n
        self.tau = config.get("tau_lat", 0.050)        # seconds
        self.h = config.get("hysteresis", 0.20)         # fraction
        self.k = config.get("hold_iters", 5)
        self.t_live = config.get("t_live", 0.500)      # heartbeat timeout, seconds
        self.ema_alpha = config.get("ema_alpha", 0.30)
        self.adaptive = config.get("adaptive", True)
        self.mode = config.get("initial_mode", MODE_RAR)
        self.last_switch_iter = -10**9
        self.iter_seen = -1
        self.ema_lat = 0.0
        # Heartbeat tracking
        self.last_seen = {wid: time.time() for wid in range(n)}
        self.alive = set(range(n))
        self.failed_workers = set()
        # event log buffer
        self.events = []
        # per-iteration latency sample buffer (max over alive workers per iter)
        self._iter_max_lat = defaultdict(float)
        self._iter_count = defaultdict(int)

    # ------------------------------------------------------------------
    # Telemetry inputs
    # ------------------------------------------------------------------
    def on_heartbeat(self, hb):
        self.last_seen[hb.wid] = hb.ts

    def on_iter_event(self, ev):
        # Only count successful iterations
        if ev.comm_time < 0:
            return
        # Track the slowest worker per iteration
        if ev.comm_time > self._iter_max_lat[ev.iter]:
            self._iter_max_lat[ev.iter] = ev.comm_time
        self._iter_count[ev.iter] += 1

    # ------------------------------------------------------------------
    # Liveness check (call periodically from runner)
    # ------------------------------------------------------------------
    def check_liveness(self, now=None, current_iter=0):
        now = now or time.time()
        newly_failed = []
        for wid in list(self.alive):
            if now - self.last_seen[wid] > self.t_live:
                self.alive.discard(wid)
                self.failed_workers.add(wid)
                newly_failed.append(wid)
                self.events.append(FailEvent(current_iter, wid, "fail-stop",
                                             f"missed heartbeat for {now - self.last_seen[wid]:.2f}s"))
        return newly_failed

    # ------------------------------------------------------------------
    # Decide and emit mode at iteration boundary
    # ------------------------------------------------------------------
    def decide(self, completed_iter):
        """Update EMA from completed iteration's max-latency sample, decide mode.

        Returns (new_mode, did_switch, reason).
        """
        # Update EMA from completed_iter sample if we have a full or near-full sample
        if completed_iter in self._iter_max_lat and self._iter_count[completed_iter] > 0:
            sample = self._iter_max_lat[completed_iter]
            self.ema_lat = (self.ema_alpha * sample +
                            (1 - self.ema_alpha) * self.ema_lat) if self.ema_lat > 0 else sample

        if not self.adaptive:
            return self.mode, False, "static"

        old_mode = self.mode
        reason = "no-change"

        # Hold-time guard
        in_hold = (completed_iter - self.last_switch_iter) < self.k
        any_failed = len(self.failed_workers) > 0

        tau_high = self.tau
        tau_low = self.tau * (1 - self.h)

        if old_mode == MODE_RAR:
            # Switch to PS if latency is too high OR a worker has died (ring is broken).
            if any_failed and not in_hold:
                self.mode = MODE_PS
                reason = "worker-fail"
            elif self.ema_lat > tau_high and not in_hold:
                self.mode = MODE_PS
                reason = f"latency {self.ema_lat:.4f} > tau {tau_high:.4f}"
            elif any_failed:
                # Force switch despite hold-time - failure overrides
                self.mode = MODE_PS
                reason = "worker-fail-override"
        elif old_mode == MODE_PS:
            # Switch back to RAR only if latency is well below threshold AND all workers alive
            if self.ema_lat > 0 and self.ema_lat < tau_low and not any_failed and not in_hold:
                self.mode = MODE_RAR
                reason = f"latency {self.ema_lat:.4f} < tau_low {tau_low:.4f}"

        did_switch = self.mode != old_mode
        if did_switch:
            self.last_switch_iter = completed_iter
            self.events.append(ModeEvent(completed_iter + 1, old_mode, self.mode, reason))
        return self.mode, did_switch, reason

    def cleanup_iter_buffer(self, completed_iter):
        # keep buffers small
        cutoff = completed_iter - 50
        for k in list(self._iter_max_lat.keys()):
            if k < cutoff:
                del self._iter_max_lat[k]
                self._iter_count.pop(k, None)
