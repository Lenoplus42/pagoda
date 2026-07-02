# CLAUDE.md — Pagoda

Read this before doing anything. This file encodes contracts settled over weeks of
design review. They are not suggestions. If a task appears to require violating a
contract, STOP and report the conflict — do not code around it.

## What this project is

Pagoda is a from-scratch Python LLM inference engine: paged KV cache, continuous
batching, pluggable scheduling policies. It is Part 2 of a two-stage project with
AI-MLFQ (github.com/Lenoplus42/AI-MLFQ, a Go discrete-event scheduling simulator):
the simulator validates scheduling policies fast; Pagoda implements and validates
them end-to-end. The two share a workload trace schema.

Primary purpose: an interview portfolio artifact. The owner must be able to explain
every design decision in the core modules (kvcache, scheduler) and rebuild them from
understanding. Therefore: contract integrity and verifiable behavior > feature count
> code volume. A feature whose correctness cannot be demonstrated by tests and demo
trajectories is worth nothing here.

## Environment

- Windows laptop, RTX 4080 Laptop GPU, 12GB VRAM.
- `HF_HOME=D:\hf_cache`. C: drive is nearly full (~2GB free) — never install, cache,
  or download anything large to C:. Virtual env and pip cache live on D:.
- **Python: use the project venv at `.venv` (Python 3.12).** The machine's default
  `python` is 3.14, which has no stable torch wheels — never use it for this project.
- **pip must be forced onto D:** or it fills C: and fails mid-download (this already
  broke a torch install once). Set `PIP_CACHE_DIR=D:\pip_cache TMP=D:\tmp TEMP=D:\tmp`
  for every pip command. See "Setup & commands".
- Git remote: `git@github.com:Lenoplus42/pagoda.git`, branch `main`, SSH configured.
- Dev model: GPT-2 XL (1.5B). `n_layer=48, n_head=25, n_embd=1600, head_dim=64`.
  fp32 on disk ≈ 6GB, loaded as fp16 ≈ 3GB VRAM.
- KV cache math (derive, don't memorize): per token = 48 layers × 2 (K,V) × 1600 ×
  2B (fp16) ≈ 300KB. Block = 16 tokens ≈ 4.69 MiB.

## Setup & commands

The venv already exists at `.venv` (Python 3.12). Run everything through it
explicitly (Windows paths; the Bash tool is available for the env-var syntax below,
in PowerShell set `$env:VAR` first):

- Tests:      `.venv/Scripts/python.exe -m pytest -q`
- Demo:       `.venv/Scripts/python.exe scripts/run_mock_engine.py`
- Env check:  `.venv/Scripts/python.exe scripts/check_env.py`

Reinstalling deps (only if needed) — torch is a separate CUDA-build install, and all
pip traffic must be redirected to D::

    PIP_CACHE_DIR=D:\pip_cache TMP=D:\tmp TEMP=D:\tmp \
      .venv/Scripts/python.exe -m pip install torch==2.11.0 \
      --index-url https://download.pytorch.org/whl/cu128
    PIP_CACHE_DIR=D:\pip_cache TMP=D:\tmp TEMP=D:\tmp \
      .venv/Scripts/python.exe -m pip install -e ".[dev]"

Pinned versions (reproducibility on this machine): torch 2.11.0+cu128,
transformers 5.11.0, numpy 2.4.6, Python 3.12. `pip install -e .` makes
`from kvcache import ...` etc. work — never use `sys.path` hacks.

## Architecture: five modules, strict role separation

| Module      | Role      | Its world contains        | Must NEVER touch |
|-------------|-----------|---------------------------|------------------|
| `workloads/`| data      | request format, generators, trace schema `{request_id, arrival_time, prompt_len, gen_len}` | any internal module (it is a leaf; everyone imports it, it imports nothing internal) |
| `runner/`   | compute   | tensors, forward passes   | requests, queues, scheduling, batching — it doesn't know they exist |
| `kvcache/`  | mechanism | physical blocks, free list, block tables | decisions about WHICH request to act on |
| `scheduler/`| policy    | request metadata (arrival, num_generated, priority) | tensors, physical block ids, allocate/free |
| `engine/`   | glue      | the control loop          | policy decisions, block internals, the waiting queue |

The runtime `Request` object lives in `workloads/` on purpose: it is the one type all
three of runner/scheduler/engine share, and `workloads/` being a leaf keeps the import
graph acyclic (crucially, runner never imports scheduler).

Litmus test for any new line of code: is it a decision (→ scheduler), bookkeeping
(→ kvcache), orchestration (→ engine), or computation (→ runner)? If it straddles
two, the design is wrong — stop and reconsider.

Preemption is the canonical cross-cutting test: scheduler decides WHO, kvcache
executes the swap, runner is oblivious (the request simply isn't in its next batch).
If implementing a cross-cutting feature requires more than one touchpoint per
module, the boundary has leaked.

## Hard contracts

1. **Scheduler ↔ kvcache surface is queries only**: `can_allocate(...)`,
   `num_free_blocks()`, `blocks_needed(...)`. No `allocate`, no `free`, no block
   ids anywhere in `scheduler/`.
2. **`waiting` and `running` are owned solely by the scheduler.** Engine never
   reads or mutates them. Engine hands new arrivals over via
   `scheduler.add_request(r)`; from that moment the request belongs to the
   scheduler.
3. **EOS split**: engine detects the fact (marks `status=FINISHED`, calls
   `kvcache.free(id)`); scheduler reclaims FINISHED items out of `running` at the
   TOP of the next `schedule()`. Invariant: `running` may briefly contain FINISHED
   items; every reader of `running` must filter `status != FINISHED`. This
   invariant is documented at the top of `scheduler/fcfs.py` — keep it there.
4. **`allocate(request_id, num_tokens)` takes the request's CURRENT TOTAL token
   count** (prompt + generated so far), never a delta. The manager computes
   `deficit = ceil(total / block_size) − blocks already held`. Callers are
   stateless about what they were previously granted. (OS analogy: a process
   states its required address-space size; the VM computes the page delta.)
5. **Check-then-mutate**: a failed `allocate` has zero side effects — no
   half-registered requests, free list untouched. There is a test pinning this.
6. **Admission budget (no over-commit)**: within one `schedule()` call, admissions
   are decided against a running budget — `remaining = num_free_blocks()` at the
   start, each admitted request deducts its `blocks_needed`, the next candidate is
   judged against the deducted value. `can_allocate` alone is a single-request
   snapshot and MUST NOT be the sole admission gate for multiple admissions.
   Engine-level OOM on allocate is a backstop that should never fire.
7. **Decode-growth capacity check lives inside `schedule()`**, not in engine.
   It currently raises `NotImplementedError` when a running request needs a new
   block and none is free. The evict step upgrades THIS SAME SITE into a
   preemption decision. Engine requires zero changes for that upgrade — that is
   the whole point.
8. **prefill vs decode is derived, not stored**: `num_generated == 0` → prefill;
   `> 0` → decode (exposed as `Request.is_prefilled`). No redundant flags;
   illegal states must be unrepresentable.
9. **Capacity is injected or measured, never hardcoded.** `KVCacheManager` takes
   `total_gpu_bytes` from the caller and never imports `torch.cuda`. Experiment
   entry points pass a pinned constant (reproducibility on this machine);
   the future production path measures via `torch.cuda.mem_get_info()` after
   model load. `gpu_memory_utilization` (default 0.9), `block_size` (default 16,
   vLLM's default), and `dtype_bytes` (default 2, fp16) are configurable params.
10. **Architecture params come from model config** (`head_dim = n_embd // n_head`),
    never hand-written constants. And: NO abstraction layers for hypothetical
    other models/GPUs (YAGNI). One model, done excellently. Generalize only when
    a real second case exists.
11. **Continuous batching is the loop rhythm, not a function.** It emerges from
    engine calling `schedule()` every iteration so membership flows one request
    at a time. Do not implement it "inside" any single module.

## Current status (all done, 26 tests green)

- Phase 0: repo structure, env verification scripts, minimal GPT-2 XL generation
  loop with manually managed `past_key_values` (`scripts/minimal_loop.py`).
- `kvcache/` bookkeeping layer: `ModelConfig` (frozen dataclass), `BlockTable`
  (per-request list-based page table), `KVCacheManager` (deque free list,
  allocate/free/can_allocate/blocks_needed sharing `_blocks_needed` as single
  source of truth). No evict yet. Physical blocks are integer ids only — no GPU
  tensors.
- `scheduler/` FCFS + base ABC, `engine/` synchronous loop, `runner/` mock
  (emits EOS at each request's `gen_len`), synthetic workload, demo script
  printing per-iteration trajectory (`scripts/run_mock_engine.py`).
- Admission budget fix landed; over-commit prevented at admission, test asserts
  the positive guarantee (`test_admission_budget_prevents_overcommit`).

## Roadmap (in order; one task card at a time)

1. **evict + forced preemption** — logical evict in kvcache (mark swapped, return
   blocks to free list, define the restore path); upgrade the `schedule()` wall
   site from raise → preemption decision. Mock-level only; no tensor movement.
2. **MLFQ scheduler** — port the policy from AI-MLFQ. MUST only add/modify files
   under `scheduler/`. If engine or kvcache changes seem necessary, STOP and
   report — that means a contract leaked, and the owner needs to know.
3. **Metrics + workloads** — TTFT/P99/throughput collection; Poisson arrivals,
   bimodal/Zipfian length distributions; Azure LLM inference trace ingestion
   (same schema as AI-MLFQ).
4. **Mock benchmark: FCFS vs MLFQ** — reproduce AI-MLFQ's conclusions in the mock
   engine. This produces the project's first real scheduling data.
5. **Real runner** — GPT-2 XL with paged attention, GPU tensor pool, physical
   evict/swap. LAST. Not suitable for unattended loops (GPU debugging needs the
   owner present).

## Working agreements for agent loops

- **Model tiers**: coordinator = Fable 5 (task decomposition, contract
  enforcement, design judgment, review). Implementation subagents = Sonnet 5.
  Mechanical verification (running tests, collecting demo output) = Haiku 4.5.
  Spend expensive tokens on judgment, not on file I/O.
- **Every task ships with objective acceptance criteria** (which tests must pass,
  what the demo trajectory must show, which numbers must reproduce). Done means
  criteria met — not "code written."
- **Tests are the trust mechanism.** The owner will often read data before code;
  the tests are what make that safe. Core-module changes require tests pinning
  the new invariants. All pre-existing tests must stay green — a task that breaks
  them is not done, and weakening/deleting an existing test to get green requires
  explicit owner approval.
- Tests live in `tests/test_<module>.py`. Imports via `pip install -e .` — never
  `sys.path` hacks.
- **Contract conflict protocol**: stop, state which contract blocks you and why,
  propose options. Never silently code around a contract.
- **Core modules (kvcache, scheduler) require a design discussion before code**:
  present the design, answer the owner's scrutiny, reach agreement, then implement
  and explain per-class. Glue (engine, runner mock, scripts) may be written
  directly.
- No cross-module refactors without explicit approval.
- **Commits**: conventional style (`feat(scope): ...`, `test(scope): ...`), small
  logical units, precise `git add` (never `-A`), never commit weights, caches, or
  anything from `D:\hf_cache`. No `Co-Authored-By` trailer (owner preference).
  Test names state positive guarantees ("prevents_overcommit"), not defensive
  mechanics ("caught_by_backstop").
- Keep the engine thin. Boring glue is correct glue.

## Never do

- Real-model / GPU work in unattended loops.
- Widen the scheduler's kvcache surface beyond read-only queries.
- Add generality for hypothetical future needs.
- Rewrite or restructure passing modules "for cleanliness" unprompted.
- Assume conversation history exists — this file and the repo ARE the history.
