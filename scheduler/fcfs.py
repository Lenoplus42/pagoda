"""First-come-first-served scheduler (the baseline policy).

Requests are admitted in arrival order. No proactive preemption: if the
head of the waiting queue doesn't fit, it (and everyone behind it) simply
waits -- "doesn't fit, then wait", we never evict someone already
running to make room. Forced eviction is the next step.

INVARIANT (shared with the engine): `running` may *transiently* contain
FINISHED requests. The engine marks a request FINISHED and frees its
blocks the moment it hits EOS, but does not remove it from `running` --
that's this scheduler's job. `schedule()` reaps them at the top of each
call, and every other place that reads `running` filters on
`status != FINISHED`. `running` has exactly one owner: the scheduler.
"""

from collections import deque

from kvcache import KVCacheManager
from workloads import Request, RequestStatus

from .base import Scheduler, SchedulerOutput


class FCFSScheduler(Scheduler):
    def __init__(self) -> None:
        self.waiting: deque[Request] = deque()  # arrival-ordered (FCFS)
        self.running: list[Request] = []

    def add_request(self, request: Request) -> None:
        self.waiting.append(request)

    def has_unfinished(self) -> bool:
        if self.waiting:
            return True
        return any(r.status != RequestStatus.FINISHED for r in self.running)

    def schedule(self, kvcache: KVCacheManager) -> SchedulerOutput:
        # (1) Reap requests the engine finished last iteration. After this,
        #     `running` holds only live requests.
        self.running = [r for r in self.running if r.status != RequestStatus.FINISHED]

        # We hand out blocks against a running budget so several grants in
        # one schedule() account for each other (no over-commit). We only do
        # integer math on opaque block counts from kvcache.blocks_needed --
        # never touch blocks. When eviction lands, this budget is where
        # "can't fit" turns from raise/wait into a preempt decision.
        remaining = kvcache.num_free_blocks()

        # (2) Capacity check for running requests about to decode. Checked
        #     here (not in the engine), and first -- in-flight requests have
        #     priority over admitting new ones. This step raises if a running
        #     request can't grow; forced eviction is the next step.
        decode = [r for r in self.running if r.is_prefilled]
        for r in decode:
            need = kvcache.blocks_needed(r.total_tokens, request_id=r.request_id)
            if need > remaining:
                raise NotImplementedError(
                    f"request {r.request_id} needs to grow its KV cache but "
                    f"the pool is full; forced eviction is the next step"
                )
            remaining -= need

        # (3) FCFS admission: pull from the head of waiting while the prompt
        #     fits in the remaining budget. A fresh request has no blocks
        #     yet, so we ask for its whole prompt (no request_id). Head-of-
        #     line blocking is intentional under FCFS.
        while self.waiting:
            head = self.waiting[0]
            need = kvcache.blocks_needed(head.prompt_len)
            if need > remaining:
                break  # doesn't fit -> it waits (we don't skip ahead)
            remaining -= need
            self.waiting.popleft()
            head.status = RequestStatus.RUNNING
            self.running.append(head)

        # (4) Build the decision. Newly admitted requests (num_generated == 0)
        #     need prefill; the rest decode. `decode` was computed in (2)
        #     before admission, so it correctly excludes this round's
        #     new arrivals.
        prefill = [r for r in self.running if not r.is_prefilled]
        return SchedulerOutput(prefill=prefill, decode=decode)
