# tinygrad Codebase — Deep Research Report
> Generated: 2026-08-13 | Commit: 95ca5081f (master) | Version: v0.13.0
> Topics: tinygrad, codebase, deep-learning, gpu, compiler
> Sources: 0 web + 11 code-chapter files (~2,246 lines, 213 py files / ~34k LOC analyzed)

## TL;DR

- **v0.13.0 zero-dep**: end-to-end DL stack (eager Tensor + autograd + compiler + JIT + nn/optim/datasets), "something between PyTorch and micrograd", MIT, Python >=3.11, **zero runtime dependencies**, no console scripts — the LLM CLI is `python -m tinygrad.llm` (01:5, 01:33-35).
- **Everything is UOp graph rewriting**: `ScheduleItem`, `Kernel`, `Linearizer`, `ExecItem`, `LazyBuffer` are all refactored away (0 grep hits) — the "tensor graph", "kernel graph", "schedule" and "program" are one hash-consed UOp DAG, whose only boundaries are spec PatternMatchers and SINK→LINEAR→PROGRAM body types (03:167-170, 04:7, 05:91, 09:4).
- **Tensor = mixin chain over a weakref-hash-consed UOp IR**: `Tensor(RandMixin)` with `__slots__ = "uop","is_param","grad"`; no `requires_grad` — autograd is a symbolic reverse-mode PatternMatcher over the UOp graph, and the weakref registry `all_tensors` is the "tape" (02:9-11, 02:91-94, 02:163).
- **17 runtime backends, 5 HCQ raw-driver giants**: AMD/NV/QCOM/CPU/RDMA share the HCQ hardware-queue runtime (raw PM4 packets on AMD, GPFifo+QMD on NV, kgsl CP packets on QCOM — even CPU emulates an HCQ ring with a worker thread); CUDA/HIP/CL/Metal/WebGPU are ctypes-API driven (05:64-85, 10:11-28, 10:79, 05:219).
- **SQLite binary cache + real (but iterative) beam search + hand-coded opts**: binaries cached in `cache.db` keyed by source string; beam search still exists (compile+time each candidate on device, top-k width, disk-cached) but is OFF by default (BEAM=0) and is greedy per-step, not exhaustive; `hand_coded_optimizations` is the default opt path (09:34, 09:45-49, 05:157-162, 09:42).

## Overview

tinygrad at `95ca5081f` (Aug 2026) is a complete deep-learning stack: an eager `Tensor` library whose ops build an immutable, hash-consed **UOp** DAG (chapters 02–03); a scheduler that fuses that graph into kernels (`Ops.SINK` with `KernelInfo`) and linearizes them into an `Ops.LINEAR` of `CALL`s with a graph-substitution memory planner (chapter 03, 08); a codegen layer that rewrites each kernel SINK through a ~29-stage `full_rewrite_to_sink` (opt → expander → coalesce → decomps → CFG → render → compile) into device binaries (chapters 04, 09); a runtime layer of 17 auto-discovered device backends that executes `Ops.PROGRAM`/`Ops.COPY` calls, five of them through a common HCQ hardware-queue driver (chapters 05, 10); plus a JIT (`TinyJit`), an nn/optim/state stack, and a full LLM inference CLI/server with its own GGUF parser (chapters 06–07). Testing is a >2:1 test-to-core ratio with a CI-enforced 26,000-line token budget via `sz.py` (chapters 01, 11).

Why the refactor matters: the entire compiler was rebuilt on a single IR. The old class-based pipeline (`ScheduleItem(ast, bufs, metadata)` → `Kernel` → `Linearizer` → `ExecItem`) is gone; its roles now live as dataclass args on UOp nodes — the kernel body is a `SINK`, buffers are `CALL` args, metadata is `KernelInfo`/`ProgramInfo` (03:139, 04:62-65). Git archaeology shows this landed incrementally: lowerer deleted 2025-10-08, ScheduleItem removed 2025-12-19, `schedule.py` became a package 2026-04-15, the new memory coalescer 2026-06-23, decomp split 2026-06-25 (09:148-156).

Where each chapter fits: 01 repo map & CI, 02 Tensor/autograd frontend, 03 UOp IR + scheduler + memory planner, 04 codegen stages + renderer inventory, 05 device abstraction + backends + caching, 06 nn/optim/state + TinyJit, 07 dtypes/sharding/LLM, 08 a full verified end-to-end trace (`rand→@→relu→sum→numpy`, 3 kernels), 09 optimizer-pipeline deep dive with the beam-search verdict, 10 backend/compiler-chain comparison + "add a backend" checklist, 11 testing/CI/tooling/sz.py.

## Key Findings

### 1. The UOp IR & mixin Tensor

`UOp` is a 5-field slotted dataclass (`op, dtype, src, arg, tag`), interned by `UOpMetaClass.__call__` through a weakref cache keyed `(op, dtype, src, arg, tag)` — identical constructions return the same object, and `eq=False` makes equality identity-based, so canonical equality is free (03:8-29). Dtypes are derived from `(op, src, arg)` when omitted, and `SPEC==2` verifies explicit dtypes against those production rules at construction (03:21). `Tensor` is `class Tensor(RandMixin)` with `__slots__ = "uop", "is_param", "grad"` — shape/dtype/device are delegated properties of the wrapped UOp; every op flows through the single hot path `_apply_uop` (02:7-18). Mixins (`dtype/movement/creation/elementwise/reduce/rand/op`) provide the op catalog over 4 abstract hooks (`alu`, `_uop`, `_wrap_uop`, `const`) that both `Tensor` and `UOp` implement, so mixin methods double as UOp methods (02:39-66).

- 81-entry `Ops` IntEnum; enum declaration order drives toposort order (`tinygrad/uop/__init__.py:12`) (03:46).
- Symbolic ints ARE UOps: `sint = int|UOp`, `Variable = UOp`; shapes ride as STACK uops in `src[1:]` of movement ops (03:70-77, 03:174).
- The rewrite engine: `UPat` patterns compile to Python source at runtime (`upat.py`), `graph_rewrite` drives bottom-up fixed-point + top-down passes (03:87-88).
- No explicit tape: `backward()` finds in-scope float non-CONST tensors via the `all_tensors` weakref registry and runs `compute_gradient` (PatternMatcher) in reversed topo order; there is no `requires_grad` anywhere (02:25, 02:91-101, 02:163).
- `Tensor.rand` is fully deterministic threefry with per-device seed/counter **tensors** mutated via `assign` — the counter update schedules as its own kernel (02:168, 08:22-28).

### 2. Schedule pipeline & memory planner

Scheduling is graph rewriting: `Tensor.realize` → `linear_with_vars` → `transform_to_call` (builds `CALL(SINK, PARAM×n)` + buffer_map) → `create_linear_with_vars` (08:43-66). `create_schedule` builds the kernel dependency DAG from AFTER uops with **RAW** (producer→consumer) and **WAR** (reader→superseding writer) edges, then Kahn's algorithm produces `Ops.LINEAR(src=(CALL, CALL, ...))`; a cycle raises `RuntimeError` (03:121-125, 08:68-81). Fusion: `run_rangeify` decides which nodes realize, turns movement ops into index arithmetic, gives REDUCE a fresh reduce axis, and `split_kernels` cuts one kernel per top-level STORE (03:127-135, 08:85-98).

- `schedule_cache` keys on `function.key` (sha256 structural hash) (08:61, 08:273-276).
- Memory planning is **graph substitution, not codegen**: a per-(device,lane) `TLSFAllocator` (256-byte blocks) suballocates from liveness open/close events, and each internal buffer becomes `arena[offset:offset+nbytes].bitcast(dtype)` — a SHRINK view into a shared int8 arena, so aliasing is visible in the UOp graph (03:141-145, 09:110-114, 08:294).
- Copy buffers get a separate lane from compute buffers to avoid dep chains (03:143, 09:112).
- Multi-device is UOp-level: `UNSHARD`/`MSTACK`/`MSELECT`/`COPY`/`ALLREDUCE`; `multi_pm` pushes UNSHARD through every op type; allreduce lowers to naive, **ring**, or **all2all** above `RING_ALLREDUCE_THRESHOLD=256_000` elements (03:149-153, 07:102-133).
- `pm_limit_bufs` caps kernel buffers per device (METAL 31, WEBGPU 8, CPU 31) by inserting bufferize boundaries (03:177, 08:108).

### 3. Codegen opt pipeline incl. beam-search verdict

`to_program` runs `full_rewrite_to_sink` — a 29-stage PatternMatcher chain: apply_opts → expander2 → gpudims → devectorize → memory_coalescing → decomps → gates → implicit barriers → CFG (04:29-58, 08:126-157). `pm_to_program` is then a **state machine by pattern**: the PROGRAM's src tuple grows SINK → +LINEAR → +SOURCE → +BINARY, each rule firing in order (04:213, 08:159).

- Opts are `OptOps` (TC, UPCAST, UNROLL, LOCAL, GROUP, GROUPTOP, THREAD, NOLOCALS, PADTO, SWAP); legality is via exceptions (`KernelOptError`) that beam search swallows per candidate — no opt-validity model (04:74-75, 04:214).
- **Beam-search verdict: exists and is real, but iterative — not exhaustive — and OFF by default (BEAM=0)**. It compiles+t**imes** each single-step candidate on-device, keeps top-`amt` (beam width), repeats; caches in the `beam_search` diskcache table. `opts_to_apply` from the scheduler bypasses search entirely (09:34, 09:45-49).
- Default path is `hand_coded_optimizations`: TC → matvec → GROUPTOP → masked upcasts → heuristic upcasts (stride cost model) → UNROLL → LOCALS → THREAD (04:112-123).
- `float4_axis` is gone: UPCAST axes become constant vectors via expander2, then `memory_coalescing` folds consecutive-offset scalar loads into one SHRINK vector load (09:61-68).
- Real software math: Payne-Hanek/Cody-Waite sin, 13-term exp2, log2 — as UOp graphs — fired only when the renderer lacks the native op; int64→2×int32 (TAOCP 4.3.1) and fp8/half emulation live in codegen decomp, not renderers (04:136-142, 04:217-218).
- `fast_idiv` magic-number division still exists but is **disabled on Metal** (compiler bug) (04:216).

### 4. Runtime backends & HCQ/PM4

Backends are **filesystem-discovered**: any `runtime/ops_<x>.py` with `<X>Device` becomes a device automatically (05:221, 10:9). 17 backends: AMD (1107 LOC), NV (848), QCOM (415), DSP (297), PYTHON (239), CPU (221), WEBGPU (221), METAL (192), DISK (141), CUDA (134), CL (130), TINYFS (128), RDMA (106), HIP (70), NULL (57), NPY (11) (10:30).

- Five HCQ devices (AMD/NV/QCOM/CPU/RDMA) share `support/hcq.py`: HWQueue with symbolic sint support patched at submit, 16-byte value+timestamp signals, timeline synchronization, fault recovery (`can_recover`) (05:128-135, 10:79).
- AMD is the flagship: raw PM4 packets (SET_SH_REG, WAIT_REG_MEM, RELEASE_MEM, DISPATCH_DIRECT, SDMA_OP_COPY), 3 interfaces (KFD/PCIe/USB), SQTT shader traces + PMC counters, multi-XCC, AQL queues (10:13, 10:86-95).
- NV: GPFifo + QMD v3/v5 descriptors, NVCopyQueue (DMA), PMA profiling, Blackwell `sm_120` (05:71, 10:14).
- **CPU is an HCQ device** — ring buffer + worker thread; signal/wait/timestamp/quit are tiny compiled kernels; it participates in HCQGraphs (05:74, 05:219).
- Execution dispatch is `pm_exec`: `CALL(COPY)` → `exec_copy` (transfer→disk-stream→copyout→copyin), `CALL(PROGRAM)` → `exec_kernel` (launch dims via `sym_infer`-compiled python) (05:95-98).
- Graph capture is per-backend: CUDA driver graphs, Metal ICB, and a hand-rolled cross-device `HCQGraph` for HCQ backends with SDMA fan-out and cross-peer-group RDMA (05:107-111, 10:137-143).
- Metal compiles via Apple's **private** `MTLCodeGenServiceBuildRequest` block-callback API; QCOM compilation shells out to qemu/docker on non-ARM hosts (05:225).

### 5. Caching layers

Seven layers, four on-disk: (1) sqlite binary cache `~/.cache/tinygrad/cache.db` (tables versioned `{cachekey}_22`, **VERSION=22** global invalidation, values pickled, key = exact source string, arch-scoped table names like `compile_nvrtc_sm_86`); (2) BEAM disk cache (`beam_search_22`); (3) in-memory `schedule_cache` (function.key); (4) `to_program_cache` (ast.key + renderer + 10 env knobs); (5) `runtime_cache[(ast.key, device)]`; (6) `local_size_cache` (auto workgroup-size tuning, `MAX_WORKGROUP=1024`); (7) weakref `graph_cache` (08:271-284, 05:155-163).

- `CACHELEVEL` gates the disk cache (0=off, 1=no load, 2=full); `CCACHE=0` disables compiler binary cache; `ASSERT_COMPILE` errors on cache misses; no size eviction policy — the DB grows unboundedly (05:172-173, 05:237).
- Disk cache is also used for weight downloads (`~/.cache/tinygrad/downloads`, md5-keyed, sha256 verify) (02:157).

### 6. TinyJit + nn/optim/state

`TinyJit` is a 3-phase state machine: call 1 eager, call 2 **captures** (a global `capturing` list intercepts every LINEAR mid-`create_linear_with_vars`), call ≥3 replays — Python `fxn` is never called again, inputs are validated, only buffer pointers/vals/dims are patched (06:84-87, 08:198-199). JIT is on by default (`JIT=1`); returns the *captured* return object, mutating its buffer in place (06:125-126).

- The whole training loop — forward, backward, and the optimizer step — is one captured LINEAR; `TRAINING=1` is required or `schedule_step` raises (06:109-114).
- `.data()`/`.item()` during capture raises `JitError("cannot access tensor data during JIT capture")` (06:93).
- Optimizers are all presets over exactly two classes: `LARS` (SGD/Muon) and `LAMB` (Adam/AdamW); `FUSE_OPTIM=1` concatenates all params+grads into one flat tensor (06:36-40, 06:120-121).
- `nn` layers compose from fused Tensor primitives (`x.layernorm`, `x.conv2d`, `x.linear`); no `MultiheadAttention`/`Transformer`/`GRU` — attention is duplicated per model file (06:8-24, 06:130).
- `state.py` ships a real torch `.pth` deserializer (3 pickle archive layouts) and lazy safetensors over a `disk:` tensor — loading is just header parsing + slicing (06:50-52, 06:122).

### 7. LLM module

`python -m tinygrad.llm` is a full inference stack: `model.py` (Transformer + MLA + GatedDeltaNet blocks, MoE via `ExpertWeights`), hand-written GGUF parser (`gguf.py` — every quant format Q4_0…MXFP4 dequantized as *lazy graph ops*, weights stay on disk), pure-Python BPE tokenizer (`cli.py`, 8 presets), OpenAI-compatible server (`serve.py`, `/v1/chat/completions` + SSE streaming) (07:135-178).

- Gumbel-max sampling is baked into `Transformer.forward` — no Sampler class (07:200).
- Symbolic chunked generation: `UOp.variable("start_pos", 0, max_context-1)` bound per step, so one compiled kernel serves all `(start_pos, n_toks)` — two JITs per model (`prefill_jit`/`rollout_jit`) (07:149-152, 07:187-196).
- KV-cache writes use `Tensor(cache.uop.after(store))` because `@function` can't express in-place state (07:202).
- No runtime quantization (dequant-only), no batched inference in serve.py (07:210-211).

### 8. Testing, CI & sz.py token budget

Tests outweigh core >2:1 (74,459 test LOC vs ~34k core) (01:105). All plain `unittest` — no pytest markers, no importorskip; skipping via `unittest.skipIf(Device.DEFAULT == ...)` (11:62, 11:269). Correctness is torch-vs-tinygrad parity with `np.testing.assert_allclose` and deterministic seeds (11:63).

- `sz.py` **counts tokens, not lines** — whitelisted OP/NAME/NUMBER/STRING tokens on unique source lines, excluding autogen/viz-assets; CI gate `MAX_LINE_COUNT=26000 python sz.py` forces tinygrad to stay small; `szdiff.yml` makes every +line paid for by a −line (11:110-113, 11:273).
- CI matrix (test.yml, 669 lines): docs, torchbackend, bepython (PYTHON emulated TC archs), linter (mypy lineprecision + TYPED=1), nulltest (SPEC=2), unittest, spec (2 groups), fuzzing, testopenclimage, testopenpilot, testonnxcpu, testoptim, testllm (llama3.2/qwen3.5/qwen3 e2e), testmodels, testdsp (MOCKDSP), testlinux (CPU:CLANG/LLVM/LVP/X86, CL, WEBGPU), testamdasm, hcq2, testmockam, testamd (gfx1100/1201/950), testnvidia, compiletests (NULL:IR3/QCOMCL/NAK) (01:56, 11:71-94).
- Most "GPU" CI never touches hardware: MOCKPCI/MOCKKFD/MOCKUSB/MOCK+NV are first-class (11:270); real-hardware jobs live on self-hosted tinybox runners (benchmark.yml/mlperf.yml) (11:103-105).
- `conftest.py` wraps every test in a 300s SIGABRT watchdog (01:51); pre-commit = ruff → test_tiny → mypy → example → pytest subset with `-n=6` (01:53).

## Practical Guide

- **Tests**: `python -m pytest test/null/test_dtype.py -x -q -n12` (xdist for speed; AGENTS.md contract) (11:262). Full backend suite: `DEV=CPU python test/backend/test_ops.py`; compile-only: `DEV=NULL` (11:41, 11:61).
- **Typecheck**: `python -m mypy tinygrad/`; CI adds `--lineprecision-report` and a `TYPED=1` runtime pass (11:262, 11:258).
- **Lint**: `python -m ruff check .` (line-length 150, py311 target) (11:262, 11:257).
- **Profiling/rewrite debugging**: `VIZ=1` runs the pipeline and auto-opens `tinygrad/viz/serve.py` on http://127.0.0.1:8000; `VIZ=2` adds AMD SQTT/PMC hardware counters; CLI: `python -m tinygrad.viz.cli --json`, `-s TINY` filter, `--ls` list passes; DEBUG levels 3=AST, 4=source, 5=rewrite steps, 6=all graphs, 7=all rewrites (11:117-124).
- **Key debug env vars** (chapter 11 table): `DEBUG=0..7`, `DEV=[IFACE+]DEV[:RENDERER[:ARCH]]`, `BEAM=N`, `NOOPT=1`, `CACHELEVEL=0/1/2`, `CCACHE=0`, `JIT=0/1/2`, `SPEC=2`, `CHECK_OOB=1`, `TRANSCENDENTAL=2`, `DISABLE_FAST_IDIV`, `VALIDATE_WITH_CPU=1`, `ASSERT_COMPILE=1` (11:132-184). Note env vars are read once at import — set before importing tinygrad or use `Context(...)` (11:267).
- **LLM CLI**: `python -m tinygrad.llm --model llama3.2-1b [--max_context 4096] [--serve [PORT]] [--benchmark [COUNT]]` — presets fetch GGUF from HuggingFace, local paths pass through (07:163-169, 01:35).
- **Adding a backend** (chapter 10 checklist): (1) create `tinygrad/runtime/ops_<name>.py` with `<Name>Device(Compiled)` — auto-discovered; (2) implement allocator (`_alloc/_copyin/_copyout/_offset`); (3) `Program` subclass with `__call__(*bufs, global_size, local_size, vals, wait)`; (4) only `Ops.PROGRAM` and `Ops.COPY` hit the device; (5) `Renderer` subclass with `code_for_op`/`render` + `Compiler`; (6) optional `GraphRunner`; (7) activate via `DEV=NAME[:RENDERER[:ARCH]]`; (8) smallest examples: `ops_npy.py` (11 LOC), `ops_hip.py` (70 LOC) (10:152-165).
- **Reproduce chapter 08's trace**: `DEV=PYTHON CACHELEVEL=0 DEBUG=3 python -c "from tinygrad import Tensor; x=Tensor.rand(16,16); print((x@x).relu().sum().numpy())"` → 3 kernels (`E_2` counter, `E_4_32_2` rand, `r_16_16_16` matmul+relu+sum), result `1012.2587` (08:3-14).

## Gotchas & Pitfalls

1. **Removed env vars**: `GRAPH=`, `PRUNE=`, `KOPT=`, `EMULATE_METAL=`, `DISABLE_CONST_COLLAPSE=`, `PRINT_PROGRAM=`, `EARLY_STOPPING=` do not exist anymore — docs referencing them are stale; kernel counting moved to `test/helpers.py` (11:266).
2. **There is no GEMM/MATMUL op** — `x @ x` is RESHAPE/PERMUTE + MUL + REDUCE(ADD); tensor cores appear only if codegen applies the TC opt (08:289).
3. **`.numpy()`/`.item()`/`.tolist()`/`.data()` force realize** (the only paths to device memory), and during JIT capture `.data()`/`.item()` raise `JitError` — keep them outside jitted functions (08:291, 06:93).
4. **`requires_grad` is gone** — `Tensor.rand(2,3, requires_grad=True)` raises TypeError; every in-scope float Tensor in the weakref registry gets a `.grad` on backward (02:163).
5. **Beam search is iterative top-k, not exhaustive** — one action per candidate per iteration, compile+time on device, and it's OFF by default (`BEAM=0`); `hand_coded_optimizations` runs instead (09:34, 09:45-49).
6. **CPU is an HCQ device** — a ring buffer consumed by a worker thread, with signal/wait as compiled kernels; always scheduled last in HCQGraphs (05:219).
7. **The disk cache pickles values** and has no eviction policy — `CACHELEVEL=0` disables reads+writes; `VERSION=22` invalidates everything; `diskcache_clear()` is manual (10:171-179, 05:237).
8. **Weak dtypes can't be realized** — `linear_with_vars` raises; `bitcast` refuses weak dtypes (02:173, 07:94).
9. **`Tensor.rand` mutates global state**: the counter update is a real `assign` that becomes its own kernel and busts schedule-cache hits across draws (08:290).
10. **Metal fast_idiv is disabled** (compiler bug); `DISABLE_FAST_IDIV` defaults to 1 (on) (04:216, 11:268).
11. **JIT returns the captured object** — replay mutates its buffer rather than producing a new Tensor; inputs that are also written get copied out to defeat planner aliasing (06:124, 06:89).
12. **Env vars are read once at import** (`ContextVar.__init__`) — mutate before import or via `Context(...)`; the codebase asserts against a dozen deprecated env vars (`GPU=1`, `{DEV}_CC`, `{DEV}_IFACE`, ...) (11:267, 05:224).
13. **`sz.py` counts tokens, not lines** — "26000 lines" is unique source lines carrying OP/NAME/NUMBER/STRING tokens, excluding autogen/viz-assets and (from core) llm/nn/renderer/runtime/viz (11:273, 11:110).
14. **Mixed-device graphs are restricted**: `MultiGraphRunner` requires one device class; HCQ graphs require all-HCQ + same peer group or RDMA (10:147).

## Hardware / Environment Considerations

- **Python**: >=3.11, **zero runtime dependencies** (pyproject.toml:11-12); build via setuptools>=77; everything optional (linting/testing/docs extras) (01:33).
- **Backend support matrix** (10:11-28): GPUs — AMD (HIP C++, AMDGPU LLVM IR, or raw PM4 via KFD/PCIe/USB), NV (PTX/nvJitLink, NAK, or GPFifo+QMD open driver), QCOM Adreno (kgsl CP packets, a630 IR3/QCOMCL), CUDA (ctypes driver API), HIP (70-LOC thin runtime), Metal (Apple private MTLCompiler), WebGPU (WGPU C API); CPU — Clang C → x86-64/aarch64 JIT, LLVM (LVP/gallivm), hand-assembled x86 ISA; storage/network — DISK (mmap/io_uring), TINYFS, RDMA (ConnectX-5); emulators — PYTHON (uop interpreter), NULL, NPY, DSP (Hexagon fastrpc).
- **macOS/Metal notes**: Metal is *not* HCQ — per-kernel command buffers; MTLCompiler needs `tinygrad.runtime.autogen.llvm` preloaded to avoid symbol clashes; `MTLCodeGenServiceBuildRequest` callback is an Apple Block faked via `ctypes.byref(callback, -0x10)` (10:101-105, 10:183-184). CPU JIT needs `MAP_JIT` + `pthread_jit_write_protect_np` on Apple Silicon (05:74, 10:196). M1/M2 ICB crash workaround: zero-size dispatches via `FIX_METAL_ICB` (05:108, 10:194). Disk cache lands in `~/Library/Caches/tinygrad` on macOS (05:157).
- **CI coverage**: 24 jobs in test.yml covering NULL/PYTHON/CPU(CLANG/LLVM/LVP/X86)/CL/WEBGPU/METAL(platform.yml)/mock AMD·NV·QCOM·DSP + compile-only IR3/QCOMCL/NAK; real-hardware on self-hosted tinybox (benchmark.yml, mlperf.yml, benchmark_search.yml); macOS covered by platform.yml `unittestmacos`/`testmetal`/`testmacos` (01:56-60, 11:71-105).
- **AMD constraints**: host-visible VRAM requires resizable BAR (explicit error); profile mode needs stable clocks via sudo `power_dpm_force_performance_level`; KFD/PCIe/USB interfaces selectable via `DEV=AMD:KFD|PCI|USB` (10:13, 10:195, 05:70).
- **Memory**: `LRUAllocator` (keyed `(size, BufferSpec)`, gated by `LRU`) + HCQ allocator with batched staging; `MAX_BUFFER_SIZE` guards absurd allocs; TLSF is used both for the schedule memory planner and the AM/NV VA allocators (10:36-67).
- **Zero deps achieved how**: hand-rolled protobuf parser for ONNX, custom pickle unpickler for torch `.pth`, pure-Python BPE tokenizer, ctypes bindings generated by libclang (`REGEN=1`) and committed to the repo (~149k–203k LOC autogen) so users never touch clang (06:62-63, 07:205, 10:120-127).

## Architecture Map

```
Tensor(RandMixin→OpMixin→{ElementwiseMixin,ReduceMixin})            [02:39-50]
  │  every op → _apply_uop (single hot path, tensor.py:332)          [02:17]
  ▼
UOp DAG — 5 fields, weakref hash-consed, symbolic shapes (sint=UOp)  [03:8-42]
  │  .numpy()/.realize() → transform_to_call → CALL(SINK, PARAM×n)   [08:43-58]
  ▼
create_linear_with_vars (schedule/__init__.py:174)                   [03:113-119, 08:59-66]
  ├─ pm_schedule → create_schedule(get_kernel_graph(...))            [03:115]
  │    get_kernel_graph: multi_pm → earliest_rewrites → run_rangeify  [03:127-135]
  │      (realize/fusion, REDUCE axes, STAGE/INDEX) → split_kernels
  │      (STORE → SINK(KernelInfo).call(*bufs))                       [08:85-98]
  │    create_schedule: AFTER→RAW/WAR edges → Kahn → Ops.LINEAR(CALLs)[03:121-125, 08:68-81]
  ├─ pm_resolve_linear_call → pm_copy_from_store → var_vals          [08:61-65]
  ├─ JIT capture hook (capturing[0].add_linear)                       [08:198-199, 06:86]
  └─ memory_plan_rewrite: TLSF lanes → SHRINK views into int8 arenas [03:141-145, 09:110-114]
  ▼
run_linear (engine/realize.py:276) → compile_linear → pm_compile     [05:93-98]
  │  to_program (codegen/__init__.py:484, cached)                     [08:120-122]
  │    full_rewrite_to_sink — 29 stages:                              [04:29-58, 08:126-157]
  │      apply_opts (beam or hand-coded) → expander2 → gpudims        [09:34-42, 04:98-125]
  │      → devectorize → memory_coalescing (float4 SHRINKs)           [09:61-68]
  │      → early/dtype/late decomps (transcendental, fast_idiv)       [04:136-142]
  │      → gates → implicit barriers → CFG → number params
  │    pm_to_program: linearize → estimates → render → compile        [08:159, 04:214]
  ▼
pm_exec (realize.py:256): COPY → exec_copy | PROGRAM → exec_kernel    [05:95-98]
  │  get_runtime → Device[dev].runtime(ast.to_elf()) → TinyELF        [08:175-181]
  ▼
runtime backends (17, auto-discovered ops_*.py)                       [05:64-85, 10:11-28]
  ├─ HCQ giants: AMD(PM4/SDMA) NV(GPFifo/QMD) QCOM(kgsl CP)           [10:13-15, 10:86-95]
  │             CPU(ring+worker thread) RDMA(MLX5 QPs)                [05:219, 10:24]
  ├─ ctypes-API: CUDA, HIP, CL, METAL(ObjC), WEBGPU(WGPU)             [10:16-21]
  ├─ emulators: PYTHON (uop interpreter), NULL, NPY, DSP              [10:22-23, 10:27-28]
  └─ storage: DISK(io_uring), TINYFS(TCP blob store)                  [10:25-26]
  └─ allocator (LRU/HCQ/TLSF) → Buffer → device memory                [10:36-67]
Graph capture: CUDA cuGraph | Metal ICB | HCQGraph (all HCQ+RDMA)    [05:107-111, 10:137-143]
```

## Sources

**The 11 chapter files** (all in `.dingllm/deepresearch/`):

1. `01_repo_structure.md` — repo layout, packaging, CI workflows, size stats, git history (116 lines)
2. `02_tensor_autograd.md` — Tensor/mixin frontend, autograd mechanics, creation flows (182 lines)
3. `03_uop_schedule.md` — UOp IR, symbolic system, UPat/PatternMatcher, scheduler, memory planner (188 lines)
4. `04_codegen_renderer.md` — 26-stage pipeline, OptOps catalog, beam search, decomps, renderer inventory (228 lines)
5. `05_device_runtime.md` — device abstraction, 17 backends, launch path, graph capture, caching, env vars (237 lines)
6. `06_nn_optim_jit.md` — nn layers, LARS/LAMB optimizers, state save/load, ONNX/torch, TinyJit (135 lines)
7. `07_dtype_multi_llm.md` — DType system, multi-tensor sharding, LLM module, symbolic shapes (215 lines)
8. `08_execution_end_to_end.md` — verified end-to-end trace (rand→@→relu→sum→numpy, 3 kernels), boundaries, cache table (308 lines)
9. `09_opt_pipeline_deepdive.md` — optimizer deep dive, beam-search verdict, coalescing, TC, planner, git archaeology (166 lines)
10. `10_backends_comparison.md` — backend matrix, allocators, HCQ/PM4, compiler chains, autogen, backend checklist (198 lines)
11. `11_testing_tooling.md` — test suite map, CI matrix, sz.py budget, viz how-to, env-var table, extra/examples (273 lines)

**Key source files cited throughout**: `tinygrad/tensor.py`, `tinygrad/uop/ops.py`, `tinygrad/uop/symbolic.py`, `tinygrad/codegen/__init__.py`, `tinygrad/codegen/opt/{postrange,search,heuristic,tc}.py`, `tinygrad/codegen/{simplify,decomp,late}/`, `tinygrad/schedule/{__init__,rangeify,memory,indexing,multi,allreduce}.py`, `tinygrad/engine/{jit,realize}.py`, `tinygrad/renderer/cstyle.py`, `tinygrad/device.py`, `tinygrad/dtype.py`, `tinygrad/helpers.py`, `tinygrad/runtime/ops_*.py` + `support/{hcq,hcq2,compiler_*,am/}`, `tinygrad/nn/{__init__,optim,state,onnx}.py`, `tinygrad/llm/{model,gguf,cli,serve}.py`, `tinygrad/viz/{serve,cli}.py`, `sz.py`, `.github/workflows/test.yml`, `pyproject.toml`.
