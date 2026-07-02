"""Phase 0 environment check: CUDA, HF_HOME, GPU memory."""

import os

os.environ.setdefault("HF_HOME", "D:\\hf_cache")

import torch

print(f"HF_HOME = {os.environ['HF_HOME']}")
print(f"torch version = {torch.__version__}")
print(f"CUDA available = {torch.cuda.is_available()}")

if torch.cuda.is_available():
    print(f"CUDA version (torch build) = {torch.version.cuda}")
    print(f"device = {torch.cuda.get_device_name(0)}")
    free_bytes, total_bytes = torch.cuda.mem_get_info(0)
    print(f"GPU memory: {free_bytes / 1024**3:.2f} GB free / {total_bytes / 1024**3:.2f} GB total")
