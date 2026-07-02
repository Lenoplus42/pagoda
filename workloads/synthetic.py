"""Hand-written synthetic workloads to drive the mock engine.

Same field schema as the AI-MLFQ trace format:
{request_id, arrival_time, prompt_len, gen_len}. No Azure trace here --
just a few requests chosen to make the scheduling trace interesting.
"""

from .request import Request


def build_demo_workload() -> list[Request]:
    """Four requests with staggered arrivals and varied sizes.

    Sized to be run against a 5-block pool (block_size 16) so the printed
    trace shows capacity gating (req 2 can't fit while 0 and 1 occupy the
    pool, so it waits) followed by continuous batching (req 2 and 3 get
    admitted the iteration after req 0 hits EOS and frees its blocks).

    Each request's block count stays constant across its decode steps
    (prompt and prompt+gen_len round up to the same number of blocks), so
    the decode-growth guard is never exercised here -- that path is for
    the eviction step.
    """
    return [
        Request(request_id=0, arrival_time=0, prompt_len=20, gen_len=3),  # 2 blocks
        Request(request_id=1, arrival_time=0, prompt_len=18, gen_len=4),  # 2 blocks
        Request(request_id=2, arrival_time=1, prompt_len=30, gen_len=2),  # 2 blocks
        Request(request_id=3, arrival_time=2, prompt_len=8, gen_len=5),   # 1 block
    ]
