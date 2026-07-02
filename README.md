# Pagoda

A teaching-grade but engineering-serious Python LLM inference engine: paged KV cache, continuous batching, and pluggable scheduling policies.

Companion implementation to [AI-MLFQ](https://github.com/Lenoplus42/AI-MLFQ) — AI-MLFQ validates scheduling policies (FCFS, MLFQ) in a discrete-event simulator; Pagoda implements and verifies the same policies on real GPU inference.
