"""Synchronous engine control loop -- orchestration only, no decisions.

Each iteration the engine: asks the scheduler for a decision, allocates
KV blocks for it, runs the mock runner, then advances world state
(append tokens, detect EOS, free finished requests). It never decides
*which* requests run or who fills a freed slot -- that is entirely the
scheduler's call on its next schedule(). Continuous batching emerges
from calling schedule() every iteration, not from any one function.

Ownership recap:
  - waiting / running        -> scheduler (engine never touches them)
  - the clock + arrival feed -> engine (hands arrivals over via add_request)
  - allocate / free          -> engine (the mechanism it drives)
  - EOS detection            -> engine marks FINISHED + frees; scheduler
                                reaps from running next schedule() (the
                                "running may transiently hold FINISHED"
                                invariant lives in fcfs.py).
"""

from kvcache import KVCacheManager
from runner import MockModelRunner
from scheduler import Scheduler
from workloads import Request, RequestStatus


class Engine:
    def __init__(
        self,
        scheduler: Scheduler,
        runner: MockModelRunner,
        kvcache: KVCacheManager,
    ) -> None:
        self.scheduler = scheduler
        self.runner = runner
        self.kvcache = kvcache
        self._pending: list[Request] = []  # arrived-from-outside, not yet released
        self.clock = 0

    def add_workload(self, requests: list[Request]) -> None:
        # Sort by arrival so the clock can release them in order.
        self._pending = sorted(requests, key=lambda r: r.arrival_time)

    def step(self) -> list[int]:
        """Run exactly one iteration. Returns the request ids that hit EOS."""
        # 1. Release any requests whose arrival time has come, handing them
        #    to the scheduler. This is the "outside world" arriving -- not a
        #    scheduling decision -- so it's the engine's job, but it goes
        #    through add_request rather than poking the waiting queue.
        while self._pending and self._pending[0].arrival_time <= self.clock:
            self.scheduler.add_request(self._pending.pop(0))

        # 2. Ask for this iteration's decision.
        decision = self.scheduler.schedule(self.kvcache)

        # 3. Reserve blocks. allocate takes the *current total* token count:
        #    prefill reserves the prompt; decode reserves prompt + tokens so
        #    far (grows by one block only when crossing a block boundary).
        for r in decision.prefill:
            self.kvcache.allocate(r.request_id, r.prompt_len)
        for r in decision.decode:
            self.kvcache.allocate(r.request_id, r.total_tokens)

        # 4. Run the (mock) forward passes.
        outputs = self.runner.prefill(decision.prefill)
        outputs += self.runner.decode(decision.decode)

        # 5. Advance world state: apply each output, detect EOS, free.
        by_id = {r.request_id: r for r in decision.prefill + decision.decode}
        eos_ids: list[int] = []
        for out in outputs:
            r = by_id[out.request_id]
            r.num_generated += 1
            r.output_tokens.append(out.token)
            if out.is_eos:
                r.status = RequestStatus.FINISHED
                self.kvcache.free(r.request_id)
                eos_ids.append(r.request_id)

        self._print_trace(decision, eos_ids)
        self.clock += 1
        return eos_ids

    def run(self) -> None:
        """Drive iterations until all work is done."""
        while self._pending or self.scheduler.has_unfinished():
            self.step()

    def _print_trace(self, decision, eos_ids) -> None:
        prefill_ids = [r.request_id for r in decision.prefill]
        decode_ids = [r.request_id for r in decision.decode]
        running = sum(
            1 for r in self.scheduler.running if r.status != RequestStatus.FINISHED
        )
        waiting = len(self.scheduler.waiting)
        print(
            f"iter {self.clock:02d} | t={self.clock} | "
            f"prefill={prefill_ids} decode={decode_ids} eos={eos_ids} | "
            f"run={running} wait={waiting} "
            f"free={self.kvcache.num_free_blocks()}/{self.kvcache.num_blocks}"
        )
