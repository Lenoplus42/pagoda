"""Tests for the synchronous engine loop and the mock runner."""

from engine import Engine
from kvcache import KVCacheManager, ModelConfig
from runner import MockModelRunner
from scheduler import FCFSScheduler
from workloads import Request, RequestStatus, build_demo_workload

GPT2_XL = ModelConfig(n_layer=48, n_head=25, n_embd=1600)
BLOCK_BYTES = 4915200


def make_engine(num_blocks: int) -> Engine:
    kv = KVCacheManager(
        GPT2_XL,
        total_gpu_bytes=BLOCK_BYTES * num_blocks,
        gpu_memory_utilization=1.0,
        block_size=16,
    )
    return Engine(FCFSScheduler(), MockModelRunner(), kv)


# --- mock runner -----------------------------------------------------------

def test_runner_emits_eos_at_gen_len():
    runner = MockModelRunner()
    r = Request(0, arrival_time=0, prompt_len=16, gen_len=2)

    (out1,) = runner.prefill([r])   # produces token #1
    assert out1.is_eos is False
    r.num_generated = 1

    (out2,) = runner.decode([r])    # produces token #2 == gen_len -> EOS
    assert out2.is_eos is True


def test_runner_eos_on_prefill_when_gen_len_one():
    runner = MockModelRunner()
    r = Request(0, arrival_time=0, prompt_len=16, gen_len=1)
    (out,) = runner.prefill([r])
    assert out.is_eos is True


# --- engine end-to-end -----------------------------------------------------

def test_demo_workload_all_finish_and_pool_restored():
    workload = build_demo_workload()  # keep references; the engine mutates them
    eng = make_engine(num_blocks=5)
    eng.add_workload(workload)
    eng.run()

    # Everyone finished and generated exactly gen_len tokens.
    for r in workload:
        assert r.status == RequestStatus.FINISHED
        assert r.num_generated == r.gen_len

    # No block leak: the pool is fully restored.
    assert eng.kvcache.num_free_blocks() == eng.kvcache.num_blocks


def test_eos_frees_blocks_mid_run():
    # One request, 2-token gen, prompt = 1 block. After it finishes the
    # pool must return to full.
    eng = make_engine(num_blocks=4)
    eng.add_workload([Request(0, arrival_time=0, prompt_len=16, gen_len=2)])

    eng.step()  # iter 0: prefill, allocate 1 block
    assert eng.kvcache.num_free_blocks() == 3

    eos = eng.step()  # iter 1: decode -> EOS -> free
    assert eos == [0]
    assert eng.kvcache.num_free_blocks() == 4


def test_continuous_batching_end_to_end():
    # pool of 2, single-block requests. 0 and 1 fill the pool; 2 arrives
    # while it's full, must wait, then gets picked up automatically once 0
    # frees its block. prompt_len 8 keeps each at 1 block across decode (no
    # boundary crossing), so the decode-growth guard isn't involved.
    eng = make_engine(num_blocks=2)
    eng.add_workload([
        Request(0, arrival_time=0, prompt_len=8, gen_len=2),
        Request(1, arrival_time=0, prompt_len=8, gen_len=3),
        Request(2, arrival_time=1, prompt_len=8, gen_len=2),
    ])

    eng.step()  # iter 0: admit 0 and 1 (fills pool); 2 hasn't arrived
    eng.step()  # iter 1: 2 arrives but pool full -> waits; 0 hits EOS, frees
    assert [r.request_id for r in eng.scheduler.waiting] == [2]

    eng.step()  # iter 2: 0 reaped, freed slot lets 2 in -> prefilled
    assert 2 in [r.request_id for r in eng.scheduler.running]
    assert len(eng.scheduler.waiting) == 0

    eng.run()  # finish the rest
    assert eng.kvcache.num_free_blocks() == eng.kvcache.num_blocks


def test_admission_budget_prevents_overcommit():
    # Three 1-block requests arrive together into a 2-block pool. The
    # scheduler's admission budget accounts for each grant, so it admits
    # exactly two and gates the third -- no over-commit, no crash.
    eng = make_engine(num_blocks=2)
    eng.add_workload([
        Request(0, arrival_time=0, prompt_len=8, gen_len=2),
        Request(1, arrival_time=0, prompt_len=8, gen_len=2),
        Request(2, arrival_time=0, prompt_len=8, gen_len=2),  # 3rd into a 2-pool
    ])

    eng.step()
    assert [r.request_id for r in eng.scheduler.waiting] == [2]  # gated, not crashed
    assert eng.kvcache.num_free_blocks() == 0                    # both blocks in use

    eng.run()
    assert eng.kvcache.num_free_blocks() == eng.kvcache.num_blocks
