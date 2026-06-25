"""KV Cache Manager.

Paged GPU memory for attention key/value tensors. Mechanism only --
no scheduling decisions live here (that's `scheduler/`), and at this
step no real GPU tensors either (physical blocks are just integer ids).

See `manager.py` for the OS-paging analogy that guides the design.
Capacity is derived at runtime from measured free VRAM, not hardcoded:
the caller passes `total_gpu_bytes` and the manager divides by the
per-block byte cost (itself derived from `ModelConfig`).
"""

from .config import ModelConfig
from .manager import BlockTable, KVCacheManager, KVCacheOutOfMemory

__all__ = ["ModelConfig", "BlockTable", "KVCacheManager", "KVCacheOutOfMemory"]
