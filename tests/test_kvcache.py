"""Tests for the KV cache manager bookkeeping (no GPU involved)."""

import pytest

from kvcache import KVCacheManager, KVCacheOutOfMemory, ModelConfig

# GPT-2 XL. head_dim = 1600 // 25 = 64.
GPT2_XL = ModelConfig(n_layer=48, n_head=25, n_embd=1600)

BLOCK_SIZE = 16
DTYPE_BYTES = 2  # fp16

# Hand-computed, independent of the implementation:
#   kv/token = 48 * 2 * 25 * 64 * 2 = 307200 bytes
#   block    = 16 * 307200          = 4915200 bytes
KV_BYTES_PER_TOKEN = 307200
BLOCK_BYTES = 4915200


def make_manager(num_blocks: int) -> KVCacheManager:
    """A manager with exactly `num_blocks` blocks (util=1.0, exact bytes)."""
    return KVCacheManager(
        GPT2_XL,
        total_gpu_bytes=BLOCK_BYTES * num_blocks,
        gpu_memory_utilization=1.0,
        block_size=BLOCK_SIZE,
        dtype_bytes=DTYPE_BYTES,
    )


# --- ModelConfig -----------------------------------------------------------

def test_head_dim():
    assert GPT2_XL.head_dim == 64


def test_n_embd_must_divide_n_head():
    with pytest.raises(ValueError):
        ModelConfig(n_layer=48, n_head=24, n_embd=1600)  # 1600 % 24 != 0


# --- capacity calculation --------------------------------------------------

def test_byte_math():
    mgr = make_manager(num_blocks=10)
    assert mgr.kv_bytes_per_token == KV_BYTES_PER_TOKEN
    assert mgr.block_bytes == BLOCK_BYTES


def test_num_blocks_from_memory_budget():
    # 9 GiB at 90% utilization, hand-computed:
    #   int(9 * 1024**3 * 0.9) // 4915200 = 1769
    mgr = KVCacheManager(
        GPT2_XL,
        total_gpu_bytes=9 * 1024**3,
        gpu_memory_utilization=0.9,
        block_size=BLOCK_SIZE,
        dtype_bytes=DTYPE_BYTES,
    )
    assert mgr.num_blocks == 1769
    assert mgr.num_free_blocks() == 1769


# --- allocate across multiple blocks ---------------------------------------

def test_allocate_spans_multiple_blocks():
    mgr = make_manager(num_blocks=10)
    blocks = mgr.allocate(request_id=1, num_tokens=33)  # ceil(33/16) = 3
    assert len(blocks) == 3
    assert len(set(blocks)) == 3  # all distinct physical ids
    assert mgr.num_free_blocks() == 7


def test_allocate_returns_blocks_in_logical_order():
    mgr = make_manager(num_blocks=10)
    first = mgr.allocate(request_id=1, num_tokens=16)  # 1 block
    grown = mgr.allocate(request_id=1, num_tokens=33)  # now 3 blocks
    # Existing blocks keep their position; new ones are appended.
    assert grown[: len(first)] == first
    assert len(grown) == 3


# --- decode-style incremental growth ---------------------------------------

def test_decode_only_consumes_block_on_boundary():
    mgr = make_manager(num_blocks=10)

    mgr.allocate(1, 16)                       # exactly 1 full block
    assert mgr.num_free_blocks() == 9

    mgr.allocate(1, 17)                       # crosses 16->17, takes block 2
    assert mgr.num_free_blocks() == 8

    for total in range(18, 33):               # 18..32 stay within 2 blocks
        mgr.allocate(1, total)
        assert mgr.num_free_blocks() == 8
        assert mgr.tables[1].num_blocks == 2

    mgr.allocate(1, 33)                       # crosses 32->33, takes block 3
    assert mgr.num_free_blocks() == 7
    assert mgr.tables[1].num_blocks == 3


def test_block_table_tracks_token_count():
    mgr = make_manager(num_blocks=10)
    mgr.allocate(1, 20)
    assert mgr.tables[1].num_tokens == 20


# --- free ------------------------------------------------------------------

def test_free_restores_free_list():
    mgr = make_manager(num_blocks=10)
    mgr.allocate(1, 40)   # 3 blocks
    mgr.allocate(2, 20)   # 2 blocks
    assert mgr.num_free_blocks() == 5

    mgr.free(1)
    assert mgr.num_free_blocks() == 8
    assert 1 not in mgr.tables

    mgr.free(2)
    assert mgr.num_free_blocks() == 10  # fully restored


# --- out of memory ---------------------------------------------------------

def test_allocate_over_capacity_raises():
    mgr = make_manager(num_blocks=3)
    with pytest.raises(KVCacheOutOfMemory):
        mgr.allocate(1, 49)  # ceil(49/16) = 4 > 3


def test_failed_allocate_has_no_side_effects():
    mgr = make_manager(num_blocks=3)
    with pytest.raises(KVCacheOutOfMemory):
        mgr.allocate(1, 49)
    assert mgr.num_free_blocks() == 3   # nothing consumed
    assert 1 not in mgr.tables          # request not registered


# --- can_allocate boundary -------------------------------------------------

def test_can_allocate_fresh_request_boundary():
    mgr = make_manager(num_blocks=3)
    assert mgr.can_allocate(48) is True    # ceil(48/16) = 3 == 3 free
    assert mgr.can_allocate(49) is False   # ceil(49/16) = 4 >  3 free


def test_can_allocate_accounts_for_existing_request():
    mgr = make_manager(num_blocks=3)
    mgr.allocate(1, 16)  # request 1 holds 1 block, 2 free

    # From scratch, 48 tokens needs 3 blocks -> doesn't fit in 2 free.
    assert mgr.can_allocate(48) is False
    # For request 1 (already 1 block), 48 tokens needs 2 more -> fits.
    assert mgr.can_allocate(48, request_id=1) is True
    # 49 tokens needs 4 total, 3 more than it holds -> doesn't fit.
    assert mgr.can_allocate(49, request_id=1) is False
