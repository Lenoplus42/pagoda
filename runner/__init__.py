"""Model Runner.

Stateless forward-pass wrapper around the HF model. Two entry points:

    prefill(prompts)        -> logits, past_key_values
    decode(tokens, caches)  -> logits, past_key_values

No scheduling and no memory management here -- those belong to
`scheduler/` and `kvcache/`. Keep this module thin.

For now only the mock runner exists (no real model wired up yet).
"""

from .mock import MockModelRunner, RunnerOutput

__all__ = ["MockModelRunner", "RunnerOutput"]
