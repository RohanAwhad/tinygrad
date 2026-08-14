# 01 — Repo Structure

## Overview

tinygrad at commit `95ca5081f` (master, 2026-08-13) is an end-to-end deep learning stack: an eager `Tensor` library with autograd, a graph IR + compiler (UOp → Schedule → Renderer), JIT/graph execution, and an `nn`/optim/datasets stack — "something between PyTorch and micrograd", maintained by tiny corp (README.md:16-26). Version **0.13.0** (pyproject.toml:3), MIT-licensed (LICENSE:1, pyproject.toml:9), Python >=3.11 (pyproject.toml:11). The repo enforces a **hard 26,000 core-line budget** via `sz.py` in CI (test.yml:222-223) — `tinygrad/runtime/autogen/**` (generated C headers, ~203k lines) is excluded from the count (sz.py:29, sz.py:36).

## Directory map

| path | purpose | key files |
|---|---|---|
| `tinygrad/` | core library (pip package root) | `tensor.py` (774 LOC), `device.py`, `dtype.py`, `helpers.py`, `__init__.py`, `py.typed` |
| `tinygrad/codegen/` | graph-level IR lowering/optimization | `__init__.py` (488), `decomp/`, `opt/`, `late/`, `simplify.py`, `gpudims.py` |
| `tinygrad/engine/` | execution: JIT + graph realize | `jit.py` (294), `realize.py` (290) |
| `tinygrad/llm/` | LLM inference CLI/server (`python -m tinygrad.llm`) | `cli.py`, `model.py` (452), `gguf.py`, `serve.py`, `__main__.py`, `chat.html` |
| `tinygrad/mixin/` | Tensor op categories (functional-ish mixins) | `op.py` (1977), `elementwise.py` (1087), `movement.py`, `gradient.py` |
| `tinygrad/nn/` | neural-net, optim, datasets, onnx/torch interop | `onnx.py` (1311), `state.py`, `optim.py`, `torch.py`, `datasets.py` |
| `tinygrad/renderer/` | device codegen backends | `cstyle.py` (604), `ptx.py`, `wgsl.py`, `llvmir.py`, `nir.py`, `amd/` (dsl, sqtt, generate), `isa/x86.py` |
| `tinygrad/runtime/` | device drivers + ops implementations | `ops_*.py` (one per backend), `graph/` (hcq.py), `support/` (hcq, hcq2, am/mlx/nv), `autogen/` (generated, 203k LOC) |
| `tinygrad/schedule/` | kernel scheduling (fusion/multi-GPU) | `rangeify.py` (604), `multi.py`, `memory.py`, `indexing.py`, `allreduce.py` |
| `tinygrad/uop/` | micro-op (UOp) IR + symbolic arith | `ops.py` (1776), `symbolic.py` (464), `spec.py`, `movement.py`, `validate.py`, `weak.py` |
| `tinygrad/viz/` | VIZ profiler/rewrite inspector (web + CLI) | `serve.py` (739), `cli.py` (235), `README.md`, `index.html`, `js/` |
| `test/` | pytest suite (333 py files) | `test_tiny.py`, `backend/`, `null/`, `unit/`, `opt/`, `device/`, `models/`, `amd/`, `external/`, `mockgpu/`, `web/` |
| `examples/` | standalone demos/models (59 py files) | `beautiful_mnist.py`, `sdxl.py`, `llama3.py`, `hlb_cifar10.py`, `openpilot/`, `mlperf/`, `webgpu/` |
| `extra/` | drivers, tools, experiments (excluded from pytest via pyproject.toml:157-161) | `gemm/`, `torch_backend/`, `sqtt/`, `nv_pma/`, `hip_gpu_driver/`, `qcom_gpu_driver/`, `thneed.py`, `benchmark_llm.py` |
| `docs/` | mkdocs site source (docs.tinygrad.org) | `developer/` (uop, runtime, hcq, am, layout, speed), `tensor/` API ref, `quickstart.md`, `mnist.md` |
| `spec/` | formal spec of tinygrad semantics (LaTeX) | `tinyspec.tex`, `tinyspec.pdf`, `render.sh` (tectonic), `README.md` |
| `.github/` | CI workflows + custom actions | `workflows/test.yml` (main), `platform.yml`, `benchmark.yml`, `autogen.yml`, `actions/setup-tinygrad` |
| root files | config/docs | `pyproject.toml`, `sz.py` (line budget), `mkdocs.yml`, `conftest.py`, `AGENTS.md`, `.pre-commit-config.yaml`, `.pylintrc`, `.coveragerc`, `serve_docs.sh`, `opencode.json`, `LICENSE`, `README.md` |

## Packaging & entry points

**pyproject.toml:**
- name `tinygrad`, version `0.13.0` (pyproject.toml:2-3); MIT (pyproject.toml:9); requires-python `>=3.11` (pyproject.toml:11); **zero runtime dependencies** (pyproject.toml:12)
- build system: `setuptools>=77` + `setuptools.build_meta` (pyproject.toml:14-16); packages listed explicitly incl. `tinygrad.renderer.amd/isa` and `tinygrad.runtime.autogen.*` (pyproject.toml:20-49); package-data: `py.typed`, `llm/chat.html`, `viz/index.html` + assets + js (pyproject.toml:51-54)
- **no console scripts** — nothing installs a CLI; LLM is invoked as `python -m tinygrad.llm`
- extras: `linting`, `testing_minimal`, `testing_unit`, `testing`, `docs`, `mesa` (pyproject.toml:57-113)
- tool configs inline: mutmut, mypy, pytest (testpaths=test, norecursedirs=extra), ruff (pyproject.toml:116-259)

**Public API** (`tinygrad/__init__.py`): `Tensor` (:5), `TinyJit` (:6), `function` (:7), `UOp` (:8), `Variable` (:9), `dtypes` (:10), `GlobalCounters/fetch/Context/getenv` (:11), `Device` (:12). Optional `TYPED=1` typeguard hook (:2-4). `py.typed` marker present (tinygrad/py.typed).

**`__main__.py`:** only one — `tinygrad/llm/__main__.py:1-2`, delegates to `tinygrad.llm.cli.main`. Also `tinygrad.viz.cli` runs as `python -m tinygrad.viz.cli` (has argparse; test.yml:180 uses `python -m tinygrad.viz.cli --json`).

**extra/ CLIs** (all script-style, `if __name__ == "__main__"`): `extra/benchmark_llm.py`, `extra/multitensor.py`, `extra/gemm_fragment.py`, `extra/sqtt/rgptool.py`, `extra/perfetto/to_perfetto.py`, `extra/nv_pma/{collect,decode}.py`, `extra/tinyfs/{fetch_file,fetch_raid,upload_raid}.py`, `extra/hevc/decode.py`, `extra/torch_backend/*.py`, `extra/remote/serve.py` (test.yml:555), `extra/optimization/*` — none are installed as console scripts.

**Docs site** (mkdocs.yml): site `docs.tinygrad.org` (:3), repo github.com/tinygrad/tinygrad (:4); nav = Home (index/quickstart/showcase/mnist), API reference (Tensor properties/creation/movement/elementwise/ops, dtypes, nn, env_vars, runtime, tinygpu), Developer (intro/layout/speed/uop/runtime/hcq/am), tinybox (mkdocs.yml:5-34). Plugins: search, mkdocstrings (paths=[tinygrad]), markdown-exec (mkdocs.yml:119-144). `serve_docs.sh` = `mkdocs serve -w tinygrad/`.

## CI & dev workflow

**AGENTS.md (repo-level)** prescribes: tests with `-n12` xdist (AGENTS.md:3), `python -m mypy tinygrad/` typecheck (:4), `python -m ruff check .` lint (:5), read `tinygrad/viz/README.md` for rewrite/profiling debugging (:6).

**conftest.py**: wraps every test in a 300s `TEST_TIMEOUT` SIGABRT watchdog timer (conftest.py:3-10).

**pre-commit** (.pre-commit-config.yaml:4-34): local hooks ruff → `test/test_tiny.py` → mypy → `external_test_example.py` → comprehensive pytest subset (backend ops/schedule/tensor/jit + unit/assign + schedule_cache + null/pattern_matcher + null/uop_symbolic + unit/helpers, `-n=6`).

**GitHub workflows** (.github/workflows/):
- `test.yml` (669 lines; on push master + PR + dispatch, concurrency cancel-in-progress test.yml:17-19): jobs = docs (wheel build, external-package use, mkdocs strict, DEBUG=100 test) (:22-60); torchbackend (TINY_BACKEND=1 torch backend, DEV=CPU:LLVM) (:62-87); bepython (DEV=PYTHON emulated CPU tests + emulated tensor cores METAL/gfx950/gfx1100/gfx1201/sm_*) (:89-125); linter (pylint W0311/C0303, pre-commit, mypy lineprecision, TYPED=1) (:127-156); nulltest (DEV=NULL) (:158-190); unittest (pre-commit test hooks, test/unit, GC, process replay, `MAX_LINE_COUNT=26000 python sz.py`) (:192-223); spec (SPEC=2, split 2 groups) (:225-243); fuzzing (symbolic/symbolic_div/fast_idiv/shape_ops) (:245-259); testopenclimage (DEV=CL IMAGE=1) (:261-279); testopenpilot (commaai model compile, CL+LLVM) (:281-306); testonnxcpu (:310-327); testoptim (beam search, mlperf training NULL backend) (:329-359); testllm (llama3.2 1b/q4, qwen3.5 0.8b, qwen3 0.6b) (:361-384); testmodels (:388-404); testdsp (MOCKDSP=1 DEV=DSP) (:408-423); testlinux (matrix CPU:CLANG/LLVM/LVP/X86, CL, WEBGPU) (:425-460); testamdasm (AMD ASM IDE, autogen diff check, test/amd, SQTT) (:462-506); hcq2 (MOCKKFD+AMD) (:508-528); testmockam (MOCKPCI/MOCKUSB+AMD, remote) (:530-558); testamd (matrix amd/amdllvm × gfx1100/gfx1201/gfx950) (:560-597); testnvidia (ptx + nv on MOCK+CUDA/PTX, MOCK+NV) (:599-632); compiletests (NULL:IR3:a630, NULL:QCOMCL:a630, NULL:NAK:sm_120) (:636-669)
- `platform.yml`: unittestmacos (macos-26), unittestmacosmock, testmetal (METAL, 2 groups), testmacos (matrix CPU:CLANG/LLVM + WEBGPU), testwindows (windows-2025, CPU:CLANG/LLVM/X86 + WEBGPU)
- `benchmark.yml` (self-hosted runners, push master only): testmacpytest, llmbenchmark/cifarbenchmark/sdbenchmark/mlperfbenchmark (METAL/AMD/NV), tests, testusbgpu, testcomma{latest,old}, testqualcommdsp, driverbenchmarks, llvmspeed
- `autogen.yml`: regenerates `tinygrad/runtime/autogen` (linux + macos + comgr2) and diffs
- `mlperf.yml` (resnet training run), `docs.yml` (deploy docs on push), `python-publish.yml` (PyPI publish), `szdiff.yml` (sz.py diff commenter), `benchmark_search.yml` (SDXL/cifar with kernel search)

## Size stats

Total python LOC in repo: **~371k**; core tinygrad (excl. autogen) ~34.1k. All counts = `wc -l`.

| module | LOC | files | notes |
|---|---|---|---|
| tinygrad (top-level files) | ~2,284 | 7 | tensor.py 774, helpers.py 622, device.py 430, dtype.py 324, function.py 99, `__init__.py` 12 |
| tinygrad/codegen | 2,738 | 17 | incl. decomp/opt/late/simplify |
| tinygrad/engine | 584 | 3 | jit 294, realize 290 |
| tinygrad/llm | 999 | 6 | model.py 452, cli.py 203, serve.py 167 |
| tinygrad/mixin | 4,593 | 9 | op.py 1977, elementwise.py 1087, movement.py 629 |
| tinygrad/nn | 2,280 | 6 | onnx.py 1311 |
| tinygrad/renderer | 4,498 | 13 | cstyle.py 604, amd/ (dsl 456, sqtt 745, generate 531), isa/x86.py 881 |
| tinygrad/schedule | 1,584 | 6 | rangeify.py 604, indexing.py 331, multi.py 319 |
| tinygrad/uop | 3,312 | 10 | ops.py 1776, symbolic.py 464, spec.py 300 |
| tinygrad/viz | 974 | 3 | serve.py 739, cli.py 235 |
| **tinygrad core (no autogen)** | **~34,131** | **~75** | includes runtime non-autogen below |
| tinygrad/runtime (non-autogen) | 10,308 | ~69 | ops_amd.py 1107, ops_nv.py 848, support/hcq.py 645, support/hcq2.py 639 |
| tinygrad/runtime/autogen | 203,014 | ~65 | generated; largest: nv_610.py 26,568 / nv_580.py 26,001 / nv_570.py 24,866 / amd_gpu.py 12,923 |
| test/ | 74,459 | 333 | |
| examples/ | 12,611 | 59 | |
| extra/ | 43,593 | 167 | |
| docs/ | 305 | 2 | abstractions3.py 54, abstractions4.py 251 |

## Git history snapshot

- branch: `master`; 14,303 total commits; HEAD `95ca5081f` "hotfix: update extra/runbook_digitalocean_mi350x" (2026-08-13)
- recent log: `303d1677b` qcomcl: use qemu for compilation; `673c6463f` disable HCQ2 for AMD CI; `849074f0d` gptoss: use fa swa; `cc6d33bde` amd: fix ALL2ALL speed on amdgpu; `16c5ff249` add external_benchmark_all2all.py; `1b7f04098` fa: pass through window; `39d144546` fix mxfp4 mem estimate; `e103fb2a1`/`229711854` lil llm improvements; `cd6d0d6ee` QCOMCL in docker; `de04781b3` simplify equivalent const max
- no git tags at HEAD (`git describe --tags` empty)

## Architectural layer map

- **Frontend (Tensor + autograd)** → mixin/ + tensor.py + engine/jit.py → chapter 02
- **IR: UOp + symbolic arith** → uop/ → chapter 03
- **Graph optimization / decomposition** → codegen/ (decomp, opt, late, simplify) → chapter 04
- **Scheduling & memory** → schedule/ (rangeify, multi, indexing, memory) → chapter 05
- **Codegen renderers** → renderer/ (cstyle/ptx/wgsl/llvmir/nir/amd/isa) → chapter 06
- **Runtime drivers** → runtime/ (ops_*, support/hcq, graph, autogen) + device.py + dtype.py → chapter 07

## Surprises

- **Zero pip dependencies** and no console-scripts entry points at all; even the LLM CLI is `python -m tinygrad.llm` (pyproject.toml:12, tinygrad/llm/__main__.py:1)
- CI **enforces a line-count budget** (`sz.py`, MAX_LINE_COUNT=26000, test.yml:223) — autogen dir (~203k LOC of generated ctypes headers) is deliberately uncounted; sz.py counts *tokens*, not lines
- The core is genuinely small: ~34k LOC vs ~74k in test/ — tests outweigh core code >2:1
- `tinygrad/runtime/autogen/nv_610.py` (26.5k lines) is the single largest file in the repo
- spec/ contains a LaTeX formal spec (`tinyspec.tex`) rendered via tectonic, not included in mkdocs nav
- Repo has `opencode.json` (formatter/lsp disabled) — AI tooling config committed
- pytest explicitly **excludes `extra/`** from testpaths (pyproject.toml:157-161); mutmut also excludes everything except core op paths (pyproject.toml:116-134)

## Gaps

- Did not read all 9 workflow files end-to-end (test.yml fully; others skimmed via job/step grep — exact per-step commands for benchmark/platform jobs not fully enumerated)
- Did not analyze `extra/` contents in depth (only located CLI entry points) — that's chapter material for drivers
- `docs/tensor/*.md` API reference contents not reviewed; mkdocstrings generates API docs from docstrings
- Line counts are `wc -l` (raw), not sz.py token counts; sz.py's actual core-line number differs by methodology
