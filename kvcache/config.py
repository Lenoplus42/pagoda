"""Model architecture parameters needed to size the KV cache.

Only structural fields live here -- the things you could read off a
HuggingFace model config. How the model is *loaded* (dtype, device) is
not part of the architecture and is configured on the manager instead.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class ModelConfig:
    n_layer: int  # number of transformer blocks (GPT-2 XL: 48)
    n_head: int   # attention heads per block   (GPT-2 XL: 25)
    n_embd: int   # hidden size                 (GPT-2 XL: 1600)

    def __post_init__(self) -> None:
        if self.n_embd % self.n_head != 0:
            raise ValueError(
                f"n_embd ({self.n_embd}) must be divisible by n_head ({self.n_head})"
            )

    @property
    def head_dim(self) -> int:
        """Per-head dimension. GPT-2 XL: 1600 // 25 = 64."""
        return self.n_embd // self.n_head
