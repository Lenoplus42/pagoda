"""Paged KV cache manager -- bookkeeping only.

This module is the *mechanism* in the policy/mechanism split: it owns a
pool of fixed-size physical blocks and hands them out / takes them back.
It makes no scheduling decisions (that's `scheduler/`) and touches no GPU
tensors (a "physical block" here is just an integer id; the tensor pool
comes later). The analogy throughout is OS paged virtual memory:

    logical block   <-> a page in a process's virtual address space
    physical block  <-> a page frame in physical RAM
    BlockTable      <-> a process's page table
    free list       <-> the free-frame list
    allocate(total) <-> a process declaring its current size; the VM maps
                        whatever pages are still missing
"""

import math
from collections import deque

from .config import ModelConfig


class KVCacheOutOfMemory(Exception):
    """Raised when the free list cannot satisfy an allocation.

    This step has no eviction/swapping, so a full pool is simply a hard
    error. The scheduler is expected to call `can_allocate` first and
    avoid ever triggering this in normal operation.
    """


class BlockTable:
    """Per-request logical->physical block mapping (a page table).

    `physical_blocks[i]` is the physical block id backing this request's
    i-th logical block, so the list is already in logical order. Pure
    bookkeeping: it knows nothing about the free list or scheduling.
    """

    def __init__(self) -> None:
        self.physical_blocks: list[int] = []
        self.num_tokens: int = 0

    @property
    def num_blocks(self) -> int:
        return len(self.physical_blocks)

    def append(self, physical_id: int) -> None:
        self.physical_blocks.append(physical_id)

    def get_physical_blocks(self) -> list[int]:
        """Physical block ids in logical order (defensive copy)."""
        return list(self.physical_blocks)


class KVCacheManager:
    """Owns the physical block pool and the per-request block tables."""

    def __init__(
        self,
        model_config: ModelConfig,
        total_gpu_bytes: int,
        gpu_memory_utilization: float = 0.9,
        block_size: int = 16,
        dtype_bytes: int = 2,  # fp16
    ) -> None:
        self.model_config = model_config
        self.block_size = block_size

        # KV per token = layers * (K + V) * heads * head_dim * dtype_bytes.
        # heads * head_dim = hidden layer embeddings
        # GPT-2 XL: 48 * 2 * 25 * 64 * 2 = 307200 B = 300 KB.
        self.kv_bytes_per_token = (
            model_config.n_layer
            * 2
            * model_config.n_head
            * model_config.head_dim
            * dtype_bytes
        )
        self.block_bytes = block_size * self.kv_bytes_per_token

        # num_blocks is derived at runtime: how many blocks fit in the
        # share of GPU memory we're allowed to use. `total_gpu_bytes` is
        # supplied by the caller (free VRAM measured after the model is
        # loaded); the manager never touches CUDA itself.
        usable_bytes = int(total_gpu_bytes * gpu_memory_utilization)
        self.num_blocks = usable_bytes // self.block_bytes

        # Free list: every physical block id starts available. A physical
        # block is just an integer here -- no tensor backing it yet.
        self.free_blocks: deque[int] = deque(range(self.num_blocks))
        self.tables: dict[int, BlockTable] = {}

    # --- queries (for the future scheduler; it asks "is there room?",
    # --- never touches blocks, preserving the policy/mechanism split) ---

    def num_free_blocks(self) -> int:
        return len(self.free_blocks)

    def can_allocate(self, num_tokens: int, request_id: int | None = None) -> bool:
        """Dry-run of `allocate`: would it succeed right now?

        With `request_id` for an existing request, accounts for the blocks
        it already holds (the decode-growth case); without it, asks whether
        a brand-new request of `num_tokens` total tokens would fit.
        """
        return self._blocks_needed(num_tokens, request_id) <= self.num_free_blocks()

    def blocks_needed(self, num_tokens: int, request_id: int | None = None) -> int:
        """How many *additional* blocks an allocate(num_tokens) would pull
        from the free list (0 if the request's current blocks already cover
        it). Lets the scheduler keep a cumulative admission budget across
        several grants in one pass -- integer math on opaque block counts,
        never touching blocks itself.
        """
        return self._blocks_needed(num_tokens, request_id)

    # --- mechanism ---

    def allocate(self, request_id: int, num_tokens: int) -> list[int]:
        """Ensure `request_id` is backed by enough blocks for `num_tokens`.

        `num_tokens` is the request's *current total* token count, not an
        increment. We compute how many blocks that needs, compare against
        what the request already holds, and pull only the deficit from the
        free list. During decode (num_tokens grows by 1 each step) the
        deficit is 0 on most steps -- the half-full last block absorbs the
        new token -- and is 1 only on the step that crosses a block
        boundary. That reuse is exactly what makes paging memory-efficient.
        """
        # Check capacity *before* mutating anything, so a failed allocate
        # leaves no half-registered request behind.
        deficit = self._blocks_needed(num_tokens, request_id)
        if deficit > self.num_free_blocks():
            raise KVCacheOutOfMemory(
                f"request {request_id} needs {deficit} more block(s) for "
                f"{num_tokens} tokens, but only {self.num_free_blocks()} free"
            )

        table = self.tables.get(request_id)
        if table is None:
            table = BlockTable()
            self.tables[request_id] = table

        for _ in range(deficit):
            table.append(self.free_blocks.popleft())
        table.num_tokens = num_tokens
        return table.get_physical_blocks()

    def free(self, request_id: int) -> None:
        """Return all of a request's physical blocks to the free list."""
        table = self.tables.pop(request_id)
        self.free_blocks.extend(table.physical_blocks)

    # --- shared helper: the single source of truth for "how many blocks
    # --- would this allocation consume" (keeps allocate/can_allocate in sync) ---

    def _blocks_needed(self, num_tokens: int, request_id: int | None) -> int:
        needed = math.ceil(num_tokens / self.block_size)
        table = self.tables.get(request_id) if request_id is not None else None
        have = table.num_blocks if table is not None else 0
        return max(0, needed - have)
