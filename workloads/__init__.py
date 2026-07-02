"""Workload traces.

Shared JSON schema with AI-MLFQ (github.com/Lenoplus42/AI-MLFQ), so the
same traces can drive both the simulator and Pagoda's engine.

Each trace entry has: request_id, arrival_time, prompt_len, gen_len.

This package also defines the runtime `Request` object (see request.py),
deliberately placed here as a dependency-graph leaf so runner / scheduler
/ engine can all share it without import cycles.
"""

from .request import Request, RequestStatus
from .synthetic import build_demo_workload

__all__ = ["Request", "RequestStatus", "build_demo_workload"]
