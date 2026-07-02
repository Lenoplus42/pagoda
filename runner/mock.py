"""Mock model runner.

A stand-in for the real ModelRunner with the same interface shape
(prefill a batch, decode a batch) but no attention and no tensors. It is
the most passive component in the system: it knows nothing about the
scheduler, blocks, the free list, or batching. It just turns "process
this request one step" into a placeholder next token, and fakes the
model's EOS decision using the request's preset gen_len.
"""

from dataclasses import dataclass

from workloads import Request


@dataclass
class RunnerOutput:
    """One step's result for one request. The runner does not mutate the
    Request -- the engine applies these (append token, bump counters,
    handle EOS), keeping the runner side-effect free.
    """
    request_id: int
    token: int      # placeholder next token
    is_eos: bool


class MockModelRunner:
    def prefill(self, requests: list[Request]) -> list[RunnerOutput]:
        """Feed each prompt, emit its first generated token (token #1)."""
        return [self._step(r) for r in requests]

    def decode(self, requests: list[Request]) -> list[RunnerOutput]:
        """Advance each running request by one token."""
        return [self._step(r) for r in requests]

    def _step(self, r: Request) -> RunnerOutput:
        # This step produces the (num_generated + 1)-th token. EOS fires
        # once we've produced gen_len tokens -- this can happen even on a
        # prefill when gen_len == 1.
        n_after = r.num_generated + 1
        token = -(n_after)  # placeholder content; sign marks "fake token"
        is_eos = n_after >= r.gen_len
        return RunnerOutput(request_id=r.request_id, token=token, is_eos=is_eos)
