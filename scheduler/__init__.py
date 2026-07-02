"""Scheduler.

Pure policy, no tensor access. Each iteration decides:

    - which queued requests to prefill
    - which running requests to decode
    - which running requests to preempt (their KV blocks get evicted)

Starts with FCFS; MLFQ (ported from AI-MLFQ) follows once FCFS works
end-to-end. Preemption is not implemented yet (next step).
"""

from .base import Scheduler, SchedulerOutput
from .fcfs import FCFSScheduler

__all__ = ["Scheduler", "SchedulerOutput", "FCFSScheduler"]
