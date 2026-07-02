"""Runtime request object, shared by runner / scheduler / engine.

This lives in `workloads/` on purpose: it is the one data type all three
modules need, and `workloads/` is a leaf package (it imports nothing
internal), so putting it here keeps the dependency graph acyclic --
crucially, the runner can stay ignorant of the scheduler.

The static fields (request_id, arrival_time, prompt_len, gen_len) come
straight from the workload trace schema. The rest is mutable runtime
state advanced by the engine as generation proceeds.
"""

from dataclasses import dataclass, field
from enum import Enum, auto


class RequestStatus(Enum):
    WAITING = auto()   # arrived, handed to scheduler, not yet admitted
    RUNNING = auto()   # admitted; being prefilled or decoded
    FINISHED = auto()  # hit EOS; blocks freed


@dataclass
class Request:
    # --- static, from the workload trace ---
    request_id: int
    arrival_time: int
    prompt_len: int
    gen_len: int  # how many tokens to generate before EOS (mock stand-in
                  # for the model's own EOS decision)

    # --- runtime state, advanced by the engine ---
    num_generated: int = 0
    status: RequestStatus = RequestStatus.WAITING
    output_tokens: list[int] = field(default_factory=list)

    @property
    def total_tokens(self) -> int:
        """Current KV footprint: prompt plus everything generated so far.

        This is exactly the "current total" value handed to
        kvcache.allocate -- not an increment.
        """
        return self.prompt_len + self.num_generated

    @property
    def is_prefilled(self) -> bool:
        """A request is still un-prefilled until it has produced its first
        token. prefill (feeding the whole prompt) yields token #1, so
        num_generated == 0 means "needs prefill", > 0 means "needs decode".
        """
        return self.num_generated > 0
