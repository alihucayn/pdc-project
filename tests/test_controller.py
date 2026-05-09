"""Unit tests for the adaptive controller FSM."""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.controller import AdaptiveController
from src.messages import HeartbeatMsg, IterEvent, MODE_PS, MODE_RAR


def make_ctrl(**cfg):
    base = dict(tau_lat=0.040, hysteresis=0.20, hold_iters=3,
                t_live=0.500, ema_alpha=1.0, adaptive=True,
                initial_mode=MODE_RAR)
    base.update(cfg)
    return AdaptiveController(4, base)


def test_static_mode_stays():
    c = make_ctrl(adaptive=False)
    for it in range(10):
        for w in range(4):
            c.on_iter_event(IterEvent(w, it, MODE_RAR, 0.500, 8000))  # high
        mode, switched, _ = c.decide(it)
        assert mode == MODE_RAR
        assert not switched


def test_high_latency_triggers_ps():
    c = make_ctrl(hold_iters=0)
    for it in range(5):
        for w in range(4):
            c.on_iter_event(IterEvent(w, it, MODE_RAR, 0.080, 8000))
        mode, switched, _ = c.decide(it)
    assert c.mode == MODE_PS, f"expected PS, got {c.mode}"


def test_low_latency_returns_to_rar():
    c = make_ctrl(hold_iters=0)
    # First push to PS via high latency
    for it in range(3):
        for w in range(4):
            c.on_iter_event(IterEvent(w, it, MODE_RAR, 0.100, 8000))
        c.decide(it)
    assert c.mode == MODE_PS
    # Then drop latency
    for it in range(3, 10):
        for w in range(4):
            c.on_iter_event(IterEvent(w, it, MODE_PS, 0.005, 8000))
        c.decide(it)
    assert c.mode == MODE_RAR, f"expected RAR after low latency, got {c.mode}"


def test_hold_time_prevents_oscillation():
    c = make_ctrl(hold_iters=10)
    # High latency for 3 iters
    for it in range(3):
        for w in range(4):
            c.on_iter_event(IterEvent(w, it, MODE_RAR, 0.100, 8000))
        c.decide(it)
    assert c.mode == MODE_PS
    switch_iter = c.last_switch_iter
    # Low latency immediately - should NOT switch back due to hold
    for it in range(3, 5):
        for w in range(4):
            c.on_iter_event(IterEvent(w, it, MODE_PS, 0.001, 8000))
        c.decide(it)
    assert c.mode == MODE_PS, "should still be PS during hold time"


def test_worker_failure_forces_ps():
    c = make_ctrl(t_live=0.05, hold_iters=0)
    # Set last-seen timestamps in the past for one worker
    now = time.time()
    for w in range(4):
        c.last_seen[w] = now
    c.last_seen[2] = now - 1.0  # worker 2 stale
    failed = c.check_liveness(now=now)
    assert 2 in failed
    mode, switched, reason = c.decide(0)
    assert c.mode == MODE_PS
    assert "fail" in reason


if __name__ == "__main__":
    test_static_mode_stays(); print("static_mode_stays ok")
    test_high_latency_triggers_ps(); print("high_latency_triggers_ps ok")
    test_low_latency_returns_to_rar(); print("low_latency_returns_to_rar ok")
    test_hold_time_prevents_oscillation(); print("hold_time_prevents_oscillation ok")
    test_worker_failure_forces_ps(); print("worker_failure_forces_ps ok")
    print("all controller tests pass")
