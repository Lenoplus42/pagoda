"""Engine.

The control loop that ties everything together:

    schedule -> allocate -> forward -> handle EOS -> free

First implementation is synchronous (one iteration = one step, no
overlap between scheduling and the GPU forward pass).
"""

from .loop import Engine

__all__ = ["Engine"]
