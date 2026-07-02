"""Demo: run the synthetic workload through the mock engine.

Pure Python end-to-end -- no model, no GPU, no real attention. Prints one
scheduling-trace line per iteration so you can watch continuous batching
happen: requests flow in and out of the running set as capacity frees up.
"""

from engine import Engine
from kvcache import KVCacheManager, ModelConfig
from runner import MockModelRunner
from scheduler import FCFSScheduler
from workloads import build_demo_workload

# GPT-2 XL geometry (only used to size blocks; no weights loaded).
GPT2_XL = ModelConfig(n_layer=48, n_head=25, n_embd=1600)
BLOCK_SIZE = 16

# Inject a tiny budget: exactly 5 blocks, so capacity gating is visible.
# (KVCacheManager is pure bookkeeping -- it never touches CUDA.)
kv_bytes_per_token = GPT2_XL.n_layer * 2 * GPT2_XL.n_head * GPT2_XL.head_dim * 2
block_bytes = BLOCK_SIZE * kv_bytes_per_token

kvcache = KVCacheManager(
    GPT2_XL,
    total_gpu_bytes=5 * block_bytes,
    gpu_memory_utilization=1.0,
    block_size=BLOCK_SIZE,
)
print(f"KV cache pool: {kvcache.num_blocks} blocks of {BLOCK_SIZE} tokens each\n")

engine = Engine(
    scheduler=FCFSScheduler(),
    runner=MockModelRunner(),
    kvcache=kvcache,
)
engine.add_workload(build_demo_workload())
engine.run()

print(f"\nall requests finished; free blocks back to "
      f"{kvcache.num_free_blocks()}/{kvcache.num_blocks}")
