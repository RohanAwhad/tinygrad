# 11 — Testing, CI & Tooling

Research snapshot of tinygrad's test suite, CI pipelines, profiler (viz), debug env vars, extra/ catalog, examples, docs, and quality gates. All claims verified against the checked-out tree at commit-time of this research.

## Test suite map (dirs, frameworks, LOC)

Root test harness files:
- `conftest.py` (10 LOC) — single pytest hook: `pytest_runtest_call` wrapper starts a 300s `threading.Timer` that SIGABRTs the process per test (env `TEST_TIMEOUT` overrides). **No pytest.ini-style test classes/markers registration** (conftest.py:3-10).
- `test/README` (5 lines): three CI groups — `backend` (run per backend), `null` (no backend), `unit` (single backend in CI).
- `test/helpers.py` (147 LOC): shared helpers (slow decorator, kernel-count assertions, JIT assertions, UOp eval).
- `test/test_tiny.py` (165 LOC): self-contained `unittest` smoke tests of the *external* API — always runs (pre-commit "tiny" hook). Uses `getenv("SUM_N", 256)`, `GEMM_N` etc. to scale problem sizes; skips `BEAM` test on WEBGPU/OSX (test_tiny.py:99), image test unless CL (test_tiny.py:157).

Subdirectory LOC (all `.py`; totals via `wc -l`, 333 test files, 74,459 total lines):

| Dir | LOC | Purpose / framework |
|---|---|---|
| `test/backend/` | 14,280 | torch-vs-tinygrad parity; `unittest`; runs on every backend |
| `test/null/` | 14,230 | no backend needed (NULL/CPU); `unittest` |
| `test/amd/` | 16,717 | AMD renderer/asm; `pytest`-style `unittest` classes; hw/ subdir = raw instruction tests |
| `test/unit/` | 9,609 | newest framework — pure `unittest`, single-backend CI |
| `test/external/` | 8,788 | non-CI ad-hoc tests/benchmarks/fuzzers (external_*) + mlperf replicas |
| `test/mockgpu/` | 5,839 | fake GPU drivers (MOCKPCI/MOCKKFD/MOCK+NV/MOCKUSB) |
| `test/testextra/` | 1,750 | tests for extra/ code (test_tk.py 988 LOC) |
| `test/models/` | 853 | model parity vs torch/onnx (bert, mnist, whisper...) |
| `test/device/` | 875 | runtime/device-interface tests (test_hcq.py 660, test_hcq2.py) |
| `test/opt/` | 736 | optimizer/pattern tests (test_tensor_cores.py, test_kernel_opts.py) |
| `test/speed/` | 470 | speed tests (see below) |
| `test/web/` | — | single `test_webgpu.js` |
| `test/` root | ~3,650 | test_ops.py is under backend/; test_tiny.py + helpers.py |

Biggest single files: `test/amd/hw/test_vop3.py` 3,656; `test/backend/test_ops.py` 3,431 (427 test methods); `test/mockgpu/amd/emu.py` 2,328; `test/null/test_schedule.py` 2,062 (284 tests).

### The `test/unit/` subframework
- No custom base class: plain `unittest.TestCase` classes per file, no pytest fixtures, `if __name__ == '__main__': unittest.main()` tail in each file (e.g. test/unit/test_jit_cases.py:1-80).
- Uses `unittest.mock.patch` for mocking (test/unit/test_llm_server.py:2,26).
- Device-gated at class level: `@unittest.skipIf(Device.DEFAULT != "CPU", ...)` (test/unit/test_cpu.py:11).
- Covers: jit (capturing semantics footguns), dtype weak/spec, disk_tensor, shm_tensor, tinyfs, llm server/router, function/assign, indexing.
- 44 files; runs `DEV=CPU` in CI (test.yml:215).

### `test/null/` and `test/backend/`
- Both `unittest` + numpy/torch comparisons. `null` tests run with `DEV=NULL` (no runtime execution) and check schedules/UOps; `backend` runs on real devices.
- Key shared helpers (test/helpers.py):
  - `slow` decorator: `unittest.skipUnless(os.getenv("RUN_SLOW"), ...)` (test/helpers.py:18)
  - `check_schedule(t, allowed, ...)` — compiles the linear and asserts kernel count, raises `KernelCountException` (test/helpers.py:43-62)
  - `assert_kernel_count(expected)` (test/helpers.py:64), `assert_jit_cache_len(fxn, expected_len)` (test/helpers.py:84)
  - `rand_for_dtype`, `min_normal` (subnormal-zeroing for fp8/bf16) (test/helpers.py:97-109)
  - `eval_uop` — runs a UOp on the PYTHON backend (test/helpers.py:116)
  - `needs_second_gpu` decorator — skip if `DEV:1` unrealizable (test/helpers.py:140-147)
- `test/backend/test_ops.py` extras: `FORWARD_ONLY = getenv("FORWARD_ONLY", 0)`, `PRINT_TENSORS = getenv("PRINT_TENSORS", 0)`, `COMPILE_ONLY = Device.DEFAULT == "NULL"`, `slow_test` decorator keyed on `SKIP_SLOW_TEST`, `TINY_BACKEND = getenv("TINY_BACKEND")` which routes torch ops through tinygrad (test/backend/test_ops.py:8-22).

### Speed tests
- `test/speed/external_test_speed_v_torch.py` (~200 LOC): head-to-head torch vs tinygrad timing; env `CNT=8`, `IN_CHANS="4,16,64"`, `HALF`, `MPS`, `TORCHCUDA`; single-threaded torch (`torch.set_num_threads(1)`, OMP/NUMEXPR/MKL env locks at lines 2-8); cache-defeat via ±1 realize and 32MB global memory scrub.
- Others: `external_test_copy_speed.py`, `external_test_device_speed.py`, `external_test_specific_conv.py` — standalone scripts (not pytest), **not run in CI**.
- `test/external/speed_v_theoretical.py` + `external_test_speed_theoretical.py` compare achieved GB/s vs theoretical peaks.
- No dedicated benchmark harness in test/; CI perf-ish checks live in `benchmark.yml`.

## Device selection & correctness conventions

- `DEV` env: `tinygrad/helpers.py:231` — `_DEV` ContextVar; syntax `[IFACE+][DEV[:RENDERER[:ARCH]]]`, `Target.parse` at helpers.py:200-209; semicolon separates multi-device. Docs table in docs/env_vars.md:53-61 (e.g. `AMD:LLVM`, `NV:CUDA:sm_70`, `USB+AMD`, `CPU:LLVM:x86_64,znver2,avx2`).
- **MOCK interfaces** (no hardware): `test/mockgpu/mockgpu.py:9-11` maps `MOCKPCI+AMD→AMDriver`, `MOCKKFD+AMD→AMDDriver`, `MOCKUSB+AMD→AMUSBDriver`, `MOCK+NV→NVDriver`; tracking memoryviews validate accesses (OOB via `CHECK_OOB`).
- **Compile-only**: `DEV=NULL` — COMPILE_ONLY branch in test_ops.py:10 skips runtime comparisons; CI compiletests use `NULL:IR3:a630`, `NULL:QCOMCL:a630`, `NULL:NAK:sm_120`.
- Skip conventions: `unittest.skipIf(Device.DEFAULT == ...)`, `unittest.skipUnless(getenv("RUN_SLOW"))`/`SKIP_SLOW_TEST`; per-backend/arch conditions like `DEV.renderer == "NAK"` (test_ops.py:907), `IMAGE>0` skips (test_ops.py:1403). **No `pytest.mark.*` custom markers, no `pytest.importorskip` anywhere in test/** (grep verified).
- Correctness: torch reference via `helper_test_op(shps, torch_fxn, tinygrad_fxn=None, atol=1e-6, rtol=1e-3, grad_atol=1e-4, grad_rtol=1e-3, forward_only=False, vals=None, low=-2, high=2)` (test_ops.py:20-21). `compare()` (test_ops.py:41-56): asserts shape+dtype match, floats → `np.testing.assert_allclose(atol, rtol)`, ints/bools → `np.testing.assert_equal`; `np.random.seed(0)` deterministic inputs (test_ops.py:81). Gradients checked via `torch.autograd.grad` vs `tinygrad.gradient()` (test_ops.py:60-70).
- Exception parity: `helper_test_exception` asserts both raise same exception type/message (test_ops.py:92-99).
- CI env for determinism: `CHECK_OOB=1` (test.yml:8); pytest filters known warnings in pyproject [tool.pytest.ini_options] filterwarnings (pyproject.toml:163-180); `-n auto` (pytest-xdist) everywhere; `--durations=20`; `pytest-split --splits 2 --group N` for the SPEC job (test.yml:243).

## CI pipelines (test.yml job matrix table)

`.github/workflows/test.yml` (669 lines). Shared env: `CACHE_VERSION: '19'`, `CAPTURE_PROCESS_REPLAY` (only when PR title contains `[pr]`), `GH_TOKEN`, `PYTHONPATH`, `CHECK_OOB: 1` (test.yml:2-8). Triggers: push master, pull_request, workflow_dispatch; concurrency group per PR with cancel-in-progress. All jobs share `runs-on` expression → collaborator PRs get `namespace-profile-tinygrad` runners, else `ubuntu-24.04`.

| Job | Device/Env | What runs | Extra deps/flags |
|---|---|---|---|
| `docs` | — | wheel build, external-package use, `mkdocs build --strict`, abstractions3.py, README/quickstart code fences exec'd, efficientnet C compile, `DEBUG=100` smoke | deps: docs, pydeps capstone+torch |
| `torchbackend` | `DEV=CPU:LLVM TINY_BACKEND=1` | torch_backend example, torch test class, `test/backend/test_ops.py` via torch, custom torch_backend tests (`GPUS=4`) | pillow torchvision expecttest, llvm, ninja |
| `bepython` | `DEV=PYTHON` (+ emulated TC archs `PYTHON::METAL`, `::gfx1100/gfx1201/gfx950/sm_75/sm_80/sm_89`) | backend dtype/ops/uops/symbolic/renderer_failures subset; IMAGE=1 smoke; extra/gemm/simple_matmul.py per-arch; `test/opt/test_tensor_cores.py` | deps: testing_unit, `SKIP_SLOW_TEST=1` |
| `linter` | python 3.11 | pylint W0311/C0303, pre-commit (SKIP tiny/tests/example/mypy), targeted ruff, mypy `--lineprecision-report`, `TYPED=1 test_tiny` | deps: linting |
| `nulltest` | `DEV=NULL`, `SPEC=2` | all `test/null/`, VIZ=1 null/test_viz, viz cli json, mlperf SD clip tests, AMD-emulated BERT train on NULL | llvm+amd, python 3.11 |
| `unittest` | `DEV=CPU` | pre-commit test hooks, Device.DEFAULT==CPU assert, `test/unit/` full, external_uop_gc, benchmark_schedule, process-replay action, **`MAX_LINE_COUNT=26000 python sz.py`** | pydeps pre-commit |
| `spec` (matrix group 1,2) | `SPEC=2` | test/unit + test/backend + test/opt split 2 ways, `--maxfail=10`, excludes custom_kernel/hashing + 2 slow tests | llvm |
| `fuzzing` | — | `fuzz_symbolic`, `fuzz_symbolic_div`, `fuzz_fast_idiv`, `fuzz_shape_ops` in parallel | testing_unit |
| `testopenclimage` | `DEV=CL IMAGE=1` | all backend/test_ops + end2end linear_mnist | opencl |
| `testopenpilot` | `DEV=CL::IMAGE_PITCH_ALIGNMENT=64 IMAGE=1 FLOAT16=1`, also `CPU:LLVM` | openpilot compile3.py with kernel-count/gate asserts (123 kernels, 1361 reads), fp32 selftest + pickle replay | opencl+llvm |
| `testonnxcpu` | `DEV=CPU` | external_test_onnx_backend/runner/ops + test_quantize_onnx | llvm, deps: testing |
| `testoptim` | `DEV=CL` | extra/optimization/test_beam_search.py (IGNORE_BEAM_CACHE=1), mlperf lr/losses/metrics/datasets tests, `DEV=NULL` beautiful_mnist_multigpu, BERT/llama3-1B/gpt-oss training smoke | opencl |
| `testllm` | `MAX_BUFFER_SIZE=0` | tinygrad.llm CLI end-to-end: llama3.2:1b (q4), qwen3.5:0.8b, qwen3:0.6b — grep rooster/hen | deps: apps_llm |
| `testmodels` | `DEV=CPU` | all `test/models/` | llvm |
| `testdsp` | `MOCKDSP=1 DEV=DSP` | test_tiny + transcendental + quantize_onnx | qemu |
| `testlinux` (matrix) | `CPU:CLANG`, `CPU:LLVM`, `CPU:LVP`, `CPU:X86`, `CL`, `WEBGPU` | full `test/backend/` per device | mesa for LVP; CPU_COUNT=2 for CLANG |
| `testamdasm` | `DEV=MOCKKFD+AMD` (also `:LLVM`) | full `test/amd/` twice, autogen up-to-date diff, SQTT profiling tests (`PROFILE=1 SQTT=1`), `DEV=NULL:HIP:gfx950` testextra/test_tk, amd_asm_matmul on MOCKKFD | amd, llvm-21, rocprof decoder |
| `hcq2` | `HCQ_RUNTIME_DEV=PYTHON HCQ2=1 DEV=MOCKKFD+AMD FORWARD_ONLY=1` | test_tiny, multitensor, jit, test_hcq2 | amd |
| `testmockam` | `DEV=MOCKPCI+AMD`, also MOCKUSB | test_tiny, test_hcq, disk copies, remote device via `extra/remote/serve.py` (`REMOTE=127.0.0.1:6667`) | amd |
| `testamd` (matrix backend×arch) | `DEV=MOCKKFD+AMD[:LLVM]:{gfx1100,gfx1201,gfx950}`, `SKIP_SLOW_TEST=1` | backend subset (ops/dtype/linearizer/randomness/jit/graph/multitensor) + test_hcq + external_test_am + asm_gemm; `TRANSCENDENTAL=2` math tests; gfx950 MXFP4 llama profile | amd+llvm |
| `testnvidia` (matrix ptx/nv) | `DEV=MOCK+CUDA:PTX` / `DEV=MOCK+NV` | full test/backend minus multitensor; `VIZ=-1 PMA=1` test_add | cuda+ocelot, FORWARD_ONLY=1 |
| `compiletests` (matrix) | `NULL:IR3:a630`, `NULL:QCOMCL:a630`, `NULL:NAK:sm_120`; `IMAGE=1` for a630 | compile-only test_ops (grep isam), NULL_ALLOW_COPYOUT=1 | mesa+qemu(QCOMCL) |

Shared actions: `.github/actions/setup-tinygrad` (uv-based env, cache `key`, `deps` groups: testing_minimal/unit/testing/linting/docs, optional opencl/amd/cuda/llvm/qemu/webgpu flags) and `.github/actions/process-replay` (captures program-level replay used by `AssertionError: process replay` checks).

Other workflows (one-liners):
- `autogen.yml` — regenerates `tinygrad/runtime/autogen/**` (path-triggered), fails if dirty.
- `benchmark.yml` — "normal laptop" benchmark runs + perf regression tables on master/update_benchmark.
- `benchmark_search.yml` — BEAM/kernel-search benchmarks on self-hosted tinybox, 100 min timeout.
- `docs.yml` — deploys mkdocs to GH Pages on master/mkdocs push.
- `mlperf.yml` — full MLPerf training submission on self-hosted tinybox, 720 min, manual/branch trigger.
- `platform.yml` — platform-specific tests (same env header as test.yml, CACHE_VERSION '19').
- `python-publish.yml` — twine upload to PyPI on release.
- `szdiff.yml` — on `pull_request_target`, diffs `sz.py` line counts between PR head and base, enforces budget (see below).

## sz.py token budget

`sz.py` (95 LOC) tokenizes `tinygrad/**/*.py` and `*.js` (skipping `tinygrad/runtime/autogen` and `tinygrad/viz/assets`) with Python's `tokenize` module; counts **only whitelisted token types** `[token.OP, token.NAME, token.NUMBER, token.STRING]` and drops docstrings (sz.py:10-13). Line count = number of unique source lines containing such tokens. Output per file: lines + tokens/line; grouped dir sizes; prints `ops: len(Ops)`, `flags: len(ContextVar._cache)`, `core lines` (excludes NONCORE_DIRS = tinygrad/llm, nn, renderer, runtime, viz — sz.py:59), and `total lines`.

- CI gate: `MAX_LINE_COUNT=26000 python sz.py` in the `unittest` job (test.yml:223); final `assert max_line_count == -1 or total_lines <= max_line_count` (sz.py:94-95) — the mechanism forcing tinygrad to stay a "small" codebase.
- `szdiff.yml` prints a "Changes" table (`sz.py old new`) — +lines must be paid for by -lines elsewhere.

## viz/ profiler how-to (with commands)

`tinygrad/viz/README.md` (93 lines) is the canonical manual. Architecture: `tinygrad/helpers.py` collects `ProfileRangeEvent`/`ProfilePointEvent` (cpu_profile ctx-manager helpers.py:370-376, `profile_marker` helpers.py:378); `tinygrad/device.py:390-399` saves `profile.pkl` at exit (cpu + Compiled + Buffer events); `tinygrad/uop/ops.py:1594,1604-1614` saves `rewrites.pkl` and `launch_viz()` re-execs `tinygrad/viz/serve.py` in interactive shells (auto-opens on `BROWSER`).

- Run with `VIZ=1` (saves pkls, launches server on http://127.0.0.1:8000, `PORT=` to change). `VIZ=2` adds SQTT/PMC hardware counters (AMD only). VIZ implies PROFILE; PROFILE works without VIZ (helpers.py:264-266).
- CLI: `python -m tinygrad.viz.cli [--json]` — full timeline; `-s TINY` filter; `-t` aggregate; `--interval "train @ 2" "train @ 3"` between `profile_marker`s; `--ls` list rewrite passes.
- DEBUG levels in the VIZ stream (README:15-21): 3=base AST, 4=generated source, 5=rewrite steps+kernel graph, 6=all UOp graphs, 7=all rewrites. `NO_COLOR=1` disables color.
- Rewrite debugging: find pass names (`-s TINY "Schedule 6 Kernels n1" --ls`), input graphs (`DEBUG=6 ...`), every rewrite (`DEBUG=7 ... "earliest rewrites"`).
- Kernel timing: per-kernel `FLOPS`, `B/s mem`, `B/s lds` computed in serve.py:239-241 from `KernelInfo.estimates` and the "exec" event duration; timeline packed as binary structs, decoded by `cli.py decode_profile`.
- Hardware traces: AMD SQTT packets (`-s "kernel SQTT SE:0 PKTS" --json`), bank conflicts (`-s "gemm PMC" | rg -A16 SQC_LDS_BANK_CONFLICT`), OCC occupancy; NV PMA (serve.py:496-521); `MAX_SQTT_PKTS` default 50,000 cap (serve.py:515).
- Web UI (serve.py endpoints): `/` index.html; `/ctxs` list of contexts/steps; `/get_profile` binary timeline; `/graph-rewrites?ctx=&step=` SSE stream of per-rewrite UOp graph diffs; `/uops`, `/code`, `/asm` (capstone/llvm-objdump disasm or AMD CFG); `/all-pmc`, `/prg-pmc`, `/sqtt-{SE}`, `/amd-sqtt-occ`, `/prg-pma-pkts`. `KernelInfo`/early-stop: the UI reconstructs UOps from `trace.uop_fields` (serve.py:172-178); no KOPT var exists anymore (see Gotchas).
- Profiling examples from README: `DEBUG=3 python -m tinygrad.viz.cli --json > /tmp/events.jsonl`; markers listed via `| rg MARKER`.

## Debug env var table (var | effect | file:line)

All defined via `ContextVar` (helpers.py:174-189) — value read from env once, mutable via `Context(...)` / `.value=`.

| Var | Default | Effect | file:line |
|---|---|---|---|
| `DEBUG` | 0 | 1 devices, 2 kernel timings, 3 AST/opts, 4 source, 5 UOps, 6 linearized UOps+all graphs, 7 asm/all rewrites | tinygrad/helpers.py:231; breakdown docs/env_vars.md:67-73, viz/README.md:15-21 |
| `DEV` | "" | target `[IFACE+]DEV[:RENDERER[:ARCH]]` (multi via `;`) | helpers.py:231, 200-229 |
| `BEAM` | 0 | beam-search count for kernel opts | helpers.py:231 |
| `NOOPT` | 0 | disable all kernel opts | helpers.py:231 |
| `IMAGE` | 0 | 2d image-specific optimizations | helpers.py:232 |
| `FLOAT16` | 0 | float16 images | helpers.py:232 |
| `OPENPILOT_HACKS` | 0 | openpilot-specific hacks | helpers.py:232 |
| `JIT` / `JIT_BATCH_SIZE` | 1 / 32 | JIT mode (2=no graph) / batch | helpers.py:233 |
| `WINO` | 0 | Winograd conv | helpers.py:235 |
| `CAPTURING` | 1 | JIT capturing | helpers.py:235 |
| `TRACEMETA` | 1 | ≥2 attaches code-loc metadata to UOps (shown in VIZ) | helpers.py:235; serve.py:162 |
| `NO_COLOR` | 0 | strip ANSI color | helpers.py:235 |
| `TC`/`TC_SELECT`/`TC_OPT` | 1/-1/0 | use tensor cores / selection / opt | helpers.py:237 |
| `TRANSCENDENTAL` / `NOLOCALS` | 1/0 | math lib accuracy (2 = ultra-accurate CI mode) / disable locals | helpers.py:238 |
| `SPLIT_REDUCEOP` / `NO_MEMORY_PLANNER` / `LRU` | 1/0/1 | reduce-op split / planner off / LRU caching | helpers.py:239 |
| `RING`/`ALL2ALL`/`ALLREDUCE_CAST` | 1/0/1 | allreduce strategy | helpers.py:240 |
| `CACHELEVEL` / `IGNORE_BEAM_CACHE` | 2/0 | disk cache level (0 off, 1 get only, 2 full) / beam cache | helpers.py:241 |
| `VALIDATE_WITH_CPU` | 0 | cross-check kernels vs CPU | helpers.py:242 |
| `DISABLE_FAST_IDIV` | 1 | off by default = fast idiv enabled | helpers.py:244 |
| `ALLOW_DEVICE_USAGE` / `MAX_BUFFER_SIZE` / `MAX_KERNEL_BUFFERS` | 1/0/0 | guard device opens / cap sizes | helpers.py:246-247 |
| `EMULATED_DTYPES` | "" | emulate fp8 etc. | helpers.py:248 |
| `DEFAULT_FLOAT` / `DEFAULT_INT` | float32/int32 | default dtypes | helpers.py:249 |
| `CAPTURE_PROCESS_REPLAY` | 0 | record program-level replay (CI `[pr]` titles) | helpers.py:250; test.yml:5 |
| `NUM_CPU_THREADS` | cgroup count | thread count | helpers.py:262 |
| `NULL_ALLOW_COPYOUT` | 0 | let NULL backend copy out data | helpers.py:263 |
| `VIZ` / `PROFILE` | 0/`abs(VIZ)` | VIZ implies PROFILE | helpers.py:265-266 |
| `SPEC` | 1 | >1 runs uop spec verification (pyrender of sink) | helpers.py:267; tinygrad/uop/spec.py:37 |
| `CHECK_OOB` | 0 | out-of-bounds memory checks (mockgpu) | helpers.py:269; CI sets 1 (test.yml:8) |
| `PCONTIG`, `DEBUG_RANGEIFY`, `TUPLE_ORDER` | 0/0/1 | rangeify/sort internals | helpers.py:270-273 |
| `CCACHE` / `SCACHE` | 1/1 | compiler/scheduler caches | helpers.py:275,279 |
| `ALLOW_TF32` | 0 | NVIDIA TF32 tensor cores | helpers.py:277 |
| `USE_ATOMICS` | 0 | atomic embedding backward | helpers.py:281 |
| `DISALLOW_BROADCAST` | 0 | ban broadcasting | helpers.py:283 |
| `DEBUG_GC` | 0 | gc phase events into profile | helpers.py:381-388 |
| `CACHEDB` / `XDG_CACHE_HOME` | ~/.cache/tinygrad/cache.db | sqlite disk cache | helpers.py:392-393 |
| `TRACK_MATCH_STATS` | 2 if VIZ else 0 | rewrite-match timing capture | tinygrad/uop/ops.py:1471 |
| `REWRITE_STACK_LIMIT` | 250000 | recursion budget | tinygrad/uop/ops.py:1472 |
| `SQTT`/`PMC` | `abs(VIZ)>=2` | AMD SQTT trace / PMC counters | tinygrad/runtime/ops_amd.py:24,27 |
| `SQTT_ITRACE_SE_MASK`, `SQTT_LIMIT_SE`, `SQTT_SIMD_SEL`, `SQTT_TOKEN_EXCLUDE`, `SQTT_EVENT`, `NOSKIP` | various | SQTT config | ops_amd.py:26; renderer/amd/sqtt.py:726,739 |
| `PMA` | `abs(VIZ)>=2` | NV PMA sampling | tinygrad/runtime/ops_nv.py:22 |
| `HCQ_RUNTIME_DEV` | "CPU" | HCQ2 emulated runtime | tinygrad/runtime/support/hcq2.py:23 |
| `MOCKDSP` | 0 | DSP mock mode | tinygrad/runtime/ops_dsp.py:88,135 |
| `ASSERT_COMPILE` | 0 | fail if recompilation occurs | tinygrad/device.py:308 |
| `THREADS` | 1 | C-style renderer threading | renderer/cstyle.py:261, isa/x86.py:806, llvmir.py:206 |
| `EXPAND_SSA` / `ALIGNED` | 0/1 | renderer output style | renderer/cstyle.py:242,286 |
| `DEBUGONNX` / `ONNXLIMIT` | 0/-1 | onnx import debug/limit | tinygrad/nn/onnx.py:366-367 |
| `OPTIM_DTYPE` / `CONST_LR` | float32/0 | optimizer dtype / const lr | tinygrad/nn/optim.py:17,20 |
| `SUM_DTYPE` | float32 | reduce sum accumulator | tinygrad/dtype.py:217 |
| `TINY_BACKEND` | 0 | run torch tests through tinygrad | test/backend/test_ops.py:8 |
| `SKIP_SLOW_TEST` / `RUN_SLOW` / `FORWARD_ONLY` / `PRINT_TENSORS` / `MOVE_TENSOR` | 0 | test control | test_ops.py:18-33; test/helpers.py:18 |
| `TEST_TIMEOUT` | 300 s | per-test SIGABRT | conftest.py:5 |

**Removed/renamed vs old tinygrad:** `GRAPH`, `PRUNE`, `KOPT`, `PRINT_PROGRAM`, `EMULATE_METAL`, `DISABLE_CONST_COLLAPSE`, `EARLY_STOPPING` **no longer exist** anywhere in tinygrad/ (grep-verified). Kernel-count debugging is now `check_schedule`/`assert_kernel_count` (test/helpers.py:43,64); early-stop was replaced by the `BottomUpGate`/`RewriteContext` rewrite engine (tinygrad/uop/ops.py:1613+). VIZ early-stop/opt data comes from `KernelInfo` in `trace.uop_fields`.

## extra/ catalog table

`extra/` = non-core experiments, drivers, tools (26,028 LOC python). Top-level files:

| Entry | Purpose (deps) |
|---|---|
| `archprobe.py` | probe device arch properties |
| `bench_log.py` | wall-time/bench event logging for llm cli (`BENCHMARK_LOG`) |
| `benchmark_llm.py` | llm inference benchmarking |
| `export_model.py` (303 LOC) | export torch models → tinygrad states/onnx |
| `f16_decompress.py` | decompress fp16 weights |
| `gemm_fragment.py` | GEMM fragment IR experiments |
| `gradcheck.py` | numeric gradient checking |
| `hip_large_kernel.py` | HIP large-kernel launch experiments |
| `hook_cuda.py` | monkey-patch CUDA torch kernels into tinygrad |
| `introspection.py` | dtype/ops introspection |
| `lr_scheduler.py` | LR schedulers (Linear/Cosine etc.) |
| `multitensor.py` | multi-GPU Tensor helpers (allreduce/shard) |
| `onnx_helpers.py` | ONNX import helpers (weights extraction) |
| `thneed.py` (287 LOC) | CommaAI THNEED format encoder |
| `training.py` | training loop helpers (TrainStep) |
| `weekly_commits_table.py` | stats table generator |
| `cl_android.sh`, `setup_*_osx.sh` (7) | one-time toolchain setup scripts (hipcc/hipcomgr/mock devices/nvcc/tinygpu) |
| `runbook_digitalocean_mi350x.md` | MI350X cloud runbook |
| `test_mi350.sh` | MI350X test script |
| `nvJitLink.h`, `tinydreno.h` | C headers for NV JIT link / Qualcomm Adreno |

Subdirs:
- `gemm/` (largest, ~6k+ LOC): hand-written matmuls — `amd_asm_matmul.py`, `amd_copy_matmul.py`, `amd_uop_matmul.py`, `cdna_asm_gemm.py`, `cuda_matmul.py`, `hip_matmul.py`, `metal_matmul.py`, `simple_matmul.py` (emulated tensor cores via `DEV=PYTHON::<arch>`), `gemm_mxfp4.py` (4,124 LOC — biggest extra file), `max_matmul.py`, `moe_gemm.py`, `halide_gemm.py`, `gemm.c`.
- `optimization/`: `extract_dataset.py`, `generate_dataset.sh`, `test_beam_search.py` (BEAM search test — run in CI testoptim).
- `datasets/`: `__init__.py`, imagenet (+download/preprocess/fake), wikipedia(+download), librispeech, squad, openimages, kits19 (deps: boto3, pandas...).
- `sqtt/`: AMD SQTT trace decoder — `roc.py`, `rgptool.py`, `sqtt.h`, `install_rocprof_decoder.py`.
- `fp8/`: `fp8_linear.py`.
- `torch_backend/`: tinygrad as torch private-use1 backend — `backend.py` (790), `backend2.py`, `example.py`, `torch_tests.py`, tests (test.py 1032 LOC), `wrapped_tensor.cpp`.
- `models/`: bert, clip, convnext, efficientnet, inception, llama, mask_rcnn (1,214), resnet, retinanet, rnnt, t5, transformer, unet(+3d), vit — extra model zoo (older versions).
- `hcq/`, `hcq2/`, `hcqfuzz/` (fuzzer/spec/tools), `perfetto/` (chrome trace exporter), `tinyfs/`, `mesa/`, `remote/` (serve.py + bench.py for `REMOTE=`), `webgpu/`, `viz/kernel_graph.py`, `amdpci/am_smi.py`, `qcom_gpu_driver/msm_kgsl.py` (1,037), `nv_gpu_driver/nv_ioctl.py`, `mlx_driver/`, `hiprtc/`, `hip_gpu_driver/`, `usbgpu/`, `hevc/hevc.py` (video decode), `dsp/` (invoke scripts), `testsig/` (generate_testsig.py).
- No `extra/onnx` or `extra/quantization` dirs anymore — ONNX lives in `tinygrad/nn/onnx.py`; quantization in `tinygrad/dtype.py` (truncate/lu_dtype) + `test/backend/test_quantize_onnx.py`; old `extra/optimizers` folded into `tinygrad/nn/optim.py` (SGD/Adam/AdamW/LAMB/Lion/Signum/Adafactor/Muon).

## examples/ catalog table

`examples/` (6,014 LOC, 44 .py files):

| File | LOC | One-liner |
|---|---|---|
| `llama3.py` | 529 | LLaMA-3.x inference (all sizes, sharding) |
| `llama.py` | 519 | LLaMA-2 / 7B inference |
| `sdxl.py` | 445 | Stable Diffusion XL |
| `hlb_cifar10.py` | 430 | 94%-acc CIFAR-10 in ~90s trainer |
| `yolov3.py` / `yolov8.py` / `yolov8-onnx.py` | 406/397/— | YOLO detection |
| `stable_diffusion.py` | 350 | SD 1.4/2.x |
| `whisper.py` | 332 | OpenAI Whisper |
| `mamba.py` / `gpt2.py` / `mixtral.py` / `olmoe.py` / `qwq.py` | 323/246/62/93/115 | LLM family |
| `vgg7.py` | 260 | CIFAR-10 VGG7 (93% in 90s) |
| `beautiful_cifar.py`/`beautiful_cartpole.py`/`beautiful_mnist.py`/`beautiful_mnist_multigpu.py`/`gradaccum_mnist.py`/`stunning_mnist.py`/`other_mnist/` | — | tutorial-grade training examples |
| `minrf.py`, `mnist_gan.py`, `train_resnet.py`, `transformer.py` | — | training demos |
| `compile_efficientnet.py`/`compile_tensorflow.py` | 74/100 | AOT compile models to C (CI docs job) |
| `sdv2.py` | 153 | SD v2 |
| `torch_cuda_kernel.py`, `test_onnx_imagenet.py`, `test_pkl_imagenet.py`, `benchmark_onnx.py` | — | interop/perf |
| `mlperf/` | — | MLPerf training submissions v4.0–v6.1 (model_train.py, losses, metrics, lr_schedulers, dataloader, optim.py) |
| `openpilot/` | — | `compile3.py` (onnx→CL/LLVM), `load_pickle.py` |
| `tinychat/`, `webgpu/`, `tools/` (gpuburn, bandwidth_test), `vgg7_helpers/`, `llm.c/`, `conversation_data/`, `audio_helpers.py` | — | apps/misc |

## docs & spec

- `docs/*.md`: `index.md` (53), `quickstart.md` (306), `mnist.md` (184), `runtime.md` (87), `env_vars.md` (73 — DEV syntax table + DEBUG breakdown), `nn.md`, `dtypes.md`, `tinybox.md`, `tinygpu.md`, `showcase.md`. Subdirs: `developer/` (am, developer, hcq, layout, runtime, speed, uop — dev-docs), `tensor/` (creation, elementwise, index, movement, ops, properties), `showcase/` (images). Docs built with **mkdocs + mkdocs-material + mkdocstrings + markdown-exec** (deps group `docs`, pyproject.toml:104-112); CI `docs` job also executes python fences in README/quickstart and runs `docs/abstractions3.py`. `mkdocs.yml` + `serve_docs.sh` at root.
- `spec/`: `tinyspec.tex` (the "tinyspec" — formal spec of the UOp/scheduling system), `tinyspec.pdf`, `render.sh` (regenerate pdf), `README.md`.

## Quality gates (lint/mypy/pre-commit)

- **ruff** (pyproject.toml:182-259): target py311, line-length 150, indent-width 2, preview. Lint select: F (pyflakes), W6, E71/E72/E112/E113/E203/E272/E275/E303/E304/E501/E702/E703/E731, W191/W291/W293, UP039, C416, RET506/507, A, FURB110, RUF018. Per-file ignores for `examples/**`, `tinygrad/runtime/autogen/**`, `test/amd/**`. `ruff format` globally excluded.
- **mypy** (pyproject.toml:138-152): `warn_unused_configs`, `check_untyped_defs`, `explicit_package_bases`, `warn_unreachable`, `warn_redundant_casts`, `strict_equality`; files = `tinygrad` + `test/mockgpu`; `extra.*` follow-imports skip. CI runs `mypy --lineprecision-report .` and computes %precise/%imprecise/%any (test.yml:151-154). Ship a `py.typed`.
- **pylint** (.pylintrc): mostly disabled; CI enables only `W0311` (bad indentation, `--indent-string='  '`) and `C0303` (trailing whitespace) (test.yml:141-142).
- **pre-commit** (.pre-commit-config.yaml, all local/system hooks, always_run): `ruff check .`; `tiny` = `pytest test/test_tiny.py`; `mypy`; `example` = `test/external/external_test_example.py`; `tests` = curated subset (test_ops, test_schedule, test_assign, test_tensor, test_jit, test_schedule_cache, test_pattern_matcher, test_uop_symbolic, test_helpers) with `OMP_NUM_THREADS=1 SKIP_SLOW_TEST=1 pytest -n=6`. CI splits: linter job SKIPs tiny/tests/example/mypy; unittest job SKIPs ruff/mypy/tests.
- **mutmut** (pyproject.toml:116-135): mutation testing configured on `tinygrad/` core (tensor/dtype/helpers/gradient only) with `test/test_tiny.py` + `test/backend/test_ops.py` as test dirs.
- AGENTS.md contract: `python -m pytest test/null/test_dtype.py -x -q -n12` style (`-n12` speed), `python -m mypy tinygrad/`, `python -m ruff check .`. CI adds `TYPED=1` runtime typeguard pass (test.yml:155-156) and `SPEC=2` UOp spec verification.

## Gotchas

- `GRAPH=`, `PRUNE=`, `KOPT=`, `EMULATE_METAL=`, `DISABLE_CONST_COLLAPSE=`, `PRINT_PROGRAM=`, `EARLY_STOPPING=` **do not exist** in this tree — docs/posts referencing them are stale; kernel counting moved to test/helpers.py:43-96, rewrite tracing to `TRACK_MATCH_STATS`/VIZ.
- Env vars are read once at import (`ContextVar.__init__`, helpers.py:181) — change them before importing tinygrad or via `Context(...)`; note `VIZ`/`PROFILE`/`SQTT`/`PMA`/`TRACK_MATCH_STATS` interdependencies (VIZ→PROFILE→SQTT/PMA at level 2).
- `DISABLE_FAST_IDIV` **defaults to 1 (on)** — the comment says fast idiv is broken for some indexing (helpers.py:243-244).
- Tests are `unittest`, not pytest-style: no `pytest.mark` markers, no `importorskip`; skipping is `unittest.skipIf(Device.DEFAULT == ...)` / `skipUnless(getenv("RUN_SLOW"))`; a whole test *file* must be invoked directly to run (many CI steps call `python test/x.py Class.test`).
- MOCK devices (MOCKPCI/MOCKKFD/MOCKUSB/MOCK+NV) are first-class CI citizens — most "GPU" jobs never touch hardware (test.yml testamd/testnvidia/testmockam); real-hardware jobs are on self-hosted tinybox runners (benchmark/mlperf workflows).
- `test/external/external_*` files are explicitly NOT run by pytest CI (except specific ones) — they're manual repro scripts; the generic CI set is test/{backend,null,unit,opt,models,device,amd} subsets.
- Process-replay is enabled on every PR titled `[pr]` and asserted in most jobs via the shared action — captured programs are re-run to catch device-code regressions deterministically.
- `sz.py` counts **tokens, not lines** — its "26000 lines" CI budget (test.yml:223) is unique-source-lines with OP/NAME/NUMBER/STRING tokens only, excluding autogen/viz-assets/runtime/nn/llm/renderer/viz dirs from the "core" tally.
