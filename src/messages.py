"""Message types and constants used across the substrate."""
from collections import namedtuple

# Worker -> Server (PS mode)
GradMsg = namedtuple("GradMsg", "wid iter grad")
# Server -> Worker (PS mode)
ParamMsg = namedtuple("ParamMsg", "iter param")
# Ring step (worker -> right neighbor)
RingMsg = namedtuple("RingMsg", "phase step chunk_idx data")
# Worker -> Controller
HeartbeatMsg = namedtuple("HeartbeatMsg", "wid iter ts")
# Controller -> Worker
ModeMsg = namedtuple("ModeMsg", "mode effective_iter")
# Per-iteration metric event (worker -> metrics)
IterEvent = namedtuple("IterEvent", "wid iter mode comm_time bytes_sent")
# Mode-change event (controller -> metrics)
ModeEvent = namedtuple("ModeEvent", "iter old_mode new_mode reason")
# Failure event (controller -> metrics)
FailEvent = namedtuple("FailEvent", "iter wid kind detail")

# Mode constants
MODE_PS = "PS"
MODE_RAR = "RAR"

# Sentinel for shutdown
SHUTDOWN = "__SHUTDOWN__"
