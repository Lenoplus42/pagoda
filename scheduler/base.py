"""Scheduler interface -- pure policy.

A Scheduler owns the request queues (`waiting`, `running`) and, once per
engine iteration, decides which requests to prefill and which to decode.
It never touches tensors and never touches physical blocks: its only
contact with the KV cache is read-only queries (`num_free_blocks`,
`blocks_needed`) used to keep an admission budget. This is the hard
policy/mechanism boundary -- no allocate/free/block id ever appears in a
scheduler; it only does integer math on opaque block counts.

The abstract base exists so MLFQ can later drop in as another subclass
with different admission/ordering logic, leaving the engine untouched.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field

from kvcache import KVCacheManager
from workloads import Request


@dataclass
class SchedulerOutput:
    """One iteration's decision. prefill = newly admitted requests that
    still need their prompt processed; decode = already-running requests
    advancing by one token.
    """
    prefill: list[Request] = field(default_factory=list)
    decode: list[Request] = field(default_factory=list)


class Scheduler(ABC):
    @abstractmethod
    def add_request(self, request: Request) -> None:
        """Hand a newly-arrived request to the scheduler (enters waiting).

        The engine calls this when a request's arrival_time is reached; it
        is the only way requests enter the scheduler. The engine never
        manipulates the waiting queue directly -- waiting belongs to the
        scheduler.
        """

    @abstractmethod
    def schedule(self, kvcache: KVCacheManager) -> SchedulerOutput:
        """Decide this iteration's prefill/decode sets."""

    @abstractmethod
    def has_unfinished(self) -> bool:
        """True while any request is still waiting or running (not FINISHED)."""
