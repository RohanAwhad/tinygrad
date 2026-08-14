# tinygrad Deep Research — Index

> Generated: 2026-08-13 | Commit: 95ca5081f (master) | Version: v0.13.0
> Total: 12 files, ~2,246 chapter lines + master report | 213 py files / ~34k LOC analyzed
> All chapters cite `file:line` verified against the checked-out tree; no web sources.

| File | Title | Lines | What it covers |
|---|---|---|---|
| `00_master_report.md` | Deep Research Report (this index's master) | — | TL;DR, overview, 8 key findings, practical guide, gotchas, hardware notes, architecture map, sources |
| `01_repo_structure.md` | Repo Structure | 116 | directory map, pyproject/entry points, CI workflows, size stats (~34k core / ~74k test LOC), git history |
| `02_tensor_autograd.md` | Tensor & Autograd | 182 | mixin chain over UOp, `_apply_uop` hot path, registry-based backward (no tape, no requires_grad), creation flows, 2 worked traces |
| `03_uop_schedule.md` | UOps IR & Scheduler | 188 | UOp fields/hash-consing, 81-op Ops enum, symbolic system, UPat/PatternMatcher, create_schedule RAW/WAR Kahn, rangeify fusion, TLSF memory planner, multi/allreduce |
| `04_codegen_renderer.md` | Codegen & Renderer | 228 | full_rewrite_to_sink 26 stages, OptOps/beam_search/hand-coded opts, expander→coalesce vectorization, decomp catalog, 20-renderer inventory |
| `05_device_runtime.md` | Device & Runtime | 237 | _Device singleton discovery, 17-backend table, pm_exec launch path, CUDA/Metal/HCQ graph capture, compiler infra, 7 cache layers, env-var table |
| `06_nn_optim_jit.md` | NN, Optimizers, State & JIT | 135 | nn layer catalog, LARS/LAMB optimizers + FUSE_OPTIM, state/safetensors/torch_load, ONNX protobuf parser, TinyJit 3-phase capture |
| `07_dtype_multi_llm.md` | DTypes, Multi-Tensor & LLM | 215 | DType lattice/weak dtypes, sharding (UNSHARD/multi_pm/allreduce), LLM model.py/gguf.py/cli.py/serve.py, symbolic shape primer |
| `08_execution_end_to_end.md` | End-to-End Execution Trace | 308 | verified `rand→@→relu→sum→numpy` run (3 kernels, 1012.2587), all 11 stages file:line, boundary data structures, caching summary, gotchas |
| `09_opt_pipeline_deepdive.md` | Optimizer Pipeline Deep Dive | 166 | beam-search VERDICT (iterative, off by default), opt legality via exceptions, coalescing algorithm, TC catalogs, planner internals, git archaeology of the refactor |
| `10_backends_comparison.md` | Backend & Compiler Chain Comparison | 198 | 17-backend matrix + maturity, allocators, HCQ/PM4 packet detail, Metal/CUDA/AMD compile chains, autogen, graph capture matrix, add-a-backend checklist |
| `11_testing_tooling.md` | Testing, CI & Tooling | 273 | test suite map (333 files), full CI job matrix, sz.py token budget, viz profiler commands, debug env-var table, extra/examples catalogs, quality gates |

## Reading order

1. **00** — this master report: the synthesis, architecture map, gotchas (everything at a glance)
2. **08** — end-to-end trace: the single best mental model of the whole pipeline (one worked example, every stage)
3. **03** — UOp IR + scheduler: the core abstraction everything else assumes
4. **04** — codegen stages: what happens to a kernel after scheduling
5. **09** — optimizer deep dive: beam-search verdict + why opts work the way they do
6. **10** — backends & compiler chains: the runtime side + "add a backend" checklist
7. **02** — Tensor & autograd frontend
8. **06** — nn/optim/state + TinyJit
9. **07** — dtypes, sharding, LLM module
10. **05** — device/runtime/caching reference (tables)
11. **11** — testing/CI/tooling reference (tables)
12. **01** — repo structure & CI overview (context)

## Ground rules

- Chapters are frozen snapshots at commit `95ca5081f`; line refs may drift as master moves.
- Every claim in `00_master_report.md` is compiled from the 11 chapters (no new claims); citations are given as `chapter:line` or the underlying `file:line` exactly as the chapters cite them.
