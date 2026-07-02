"""Tests for the FCFS scheduler (pure policy, real KVCacheManager)."""

import pytest

from kvcache import KVCacheManager, ModelConfig
from scheduler import FCFSScheduler
from workloads import Request, RequestStatus

GPT2_XL = ModelConfig(n_layer=48, n_head=25, n_embd=1600)
BLOCK_BYTES = 4915200  # 16 tokens * 307200 B/token, hand-computed


def make_kvcache(num_blocks: int) -> KVCacheManager:
    return KVCacheManager(
        GPT2_XL,
        total_gpu_bytes=BLOCK_BYTES * num_blocks,
        gpu_memory_utilization=1.0,
        block_size=16,
    )


def req(rid: int, prompt_len: int = 16, gen_len: int = 3, arrival: int = 0) -> Request:
    return Request(rid, arrival_time=arrival, prompt_len=prompt_len, gen_len=gen_len)


def test_admits_in_fcfs_order():
    kv = make_kvcache(num_blocks=10)
    sched = FCFSScheduler()
    for rid in (0, 1, 2):
        sched.add_request(req(rid, prompt_len=16))  # 1 block each

    out = sched.schedule(kv)
    # All three admitted, and prefill order follows arrival order.
    assert [r.request_id for r in out.prefill] == [0, 1, 2]
    assert out.decode == []
    assert all(r.status == RequestStatus.RUNNING for r in sched.running)
    assert len(sched.waiting) == 0


def test_capacity_gating_keeps_request_waiting():
    # Gating is evaluated against genuinely-free blocks. We fill the pool
    # via a prior (engine-simulated) iteration, then a new request that
    # doesn't fit must wait. (can_allocate is a per-request snapshot, so
    # this is tested across iterations, mirroring the real loop where the
    # engine allocates between schedules -- see the over-commit note below.)
    kv = make_kvcache(num_blocks=2)
    sched = FCFSScheduler()

    r0 = req(0, prompt_len=24, gen_len=2)  # 2 blocks -> fills the pool
    sched.add_request(r0)
    sched.schedule(kv)
    kv.allocate(r0.request_id, r0.prompt_len)  # engine would do this
    r0.num_generated = 1                        # past prefill; free now 0

    sched.add_request(req(1, prompt_len=16))    # needs 1 block, none free
    out = sched.schedule(kv)
    assert [r.request_id for r in out.prefill] == []  # not admitted
    assert [r.request_id for r in sched.waiting] == [1]


def test_head_of_line_blocking():
    kv = make_kvcache(num_blocks=2)
    sched = FCFSScheduler()
    sched.add_request(req(0, prompt_len=48))  # needs 3 blocks -> never fits in 2
    sched.add_request(req(1, prompt_len=16))  # would fit, but is behind 0

    out = sched.schedule(kv)
    assert out.prefill == []  # nobody admitted: head blocks the queue
    assert [r.request_id for r in sched.waiting] == [0, 1]


def test_continuous_batching_admits_after_free():
    kv = make_kvcache(num_blocks=2)
    sched = FCFSScheduler()

    r0 = req(0, prompt_len=24, gen_len=2)  # 2 blocks -> fills the pool
    sched.add_request(r0)
    sched.schedule(kv)                      # admit + prefill req 0
    kv.allocate(r0.request_id, r0.prompt_len)
    r0.num_generated = 1                    # past prefill; free now 0

    sched.add_request(req(1, prompt_len=16))  # waits: nothing free
    out = sched.schedule(kv)
    assert [r.request_id for r in out.prefill] == []
    assert [r.request_id for r in sched.waiting] == [1]

    # req 0 hits EOS: engine marks it FINISHED and frees its blocks.
    r0.num_generated = 2
    r0.status = RequestStatus.FINISHED
    kv.free(r0.request_id)

    # Next iteration: the finished request is reaped out of running and the
    # freed slot is filled by the waiting request -- continuous batching.
    out2 = sched.schedule(kv)
    assert [r.request_id for r in out2.prefill] == [1]
    assert [r.request_id for r in sched.running] == [1]  # req 0 reaped out
    assert len(sched.waiting) == 0


def test_prefill_decode_split():
    kv = make_kvcache(num_blocks=10)
    sched = FCFSScheduler()
    sched.add_request(req(0, prompt_len=16))
    sched.schedule(kv)  # admit + prefill req 0

    # Engine advances req 0 past prefill.
    sched.running[0].num_generated = 1

    sched.add_request(req(1, prompt_len=16))  # new arrival
    out = sched.schedule(kv)
    # req 0 (already prefilled) decodes; req 1 (fresh) prefills.
    assert [r.request_id for r in out.decode] == [0]
    assert [r.request_id for r in out.prefill] == [1]


def test_decode_growth_guard_raises_when_full():
    # Pool of exactly 1 block. A request that crosses a block boundary
    # during decode needs a 2nd block, but none is free -> this step raises
    # (forced eviction is the next step).
    kv = make_kvcache(num_blocks=1)
    sched = FCFSScheduler()
    r = req(0, prompt_len=16, gen_len=5)  # prompt fills the 1 block exactly
    sched.add_request(r)
    sched.schedule(kv)                    # admit + prefill
    kv.allocate(r.request_id, r.prompt_len)
    r.num_generated = 1                   # now total_tokens = 17 -> needs 2 blocks

    with pytest.raises(NotImplementedError):
        sched.schedule(kv)


def test_has_unfinished():
    kv = make_kvcache(num_blocks=10)
    sched = FCFSScheduler()
    assert sched.has_unfinished() is False

    sched.add_request(req(0, prompt_len=16, gen_len=1))
    assert sched.has_unfinished() is True

    sched.schedule(kv)
    sched.running[0].status = RequestStatus.FINISHED
    assert sched.has_unfinished() is False  # only a FINISHED request remains
