# 04 — Codegen & Renderer

Research of tinygrad codegen pipeline at `/Users/rawhad/3_Resources/external_libs/tinygrad` (Aug 2026 tree, post-Linearizer refactor: old `Linearizer` is split into `tinygrad/codegen/{opt,late,decomp,simplify}.py` + `uop/render.py` + `renderer/`).

## Pipeline overview

There is **no `ScheduleItem` class anymore** in this tree (grep for `ScheduleItem` returns zero hits). Everything is a `UOp` graph: the scheduler emits `Ops.SINK` kernels (arg = `KernelInfo`), and lowering to source is one giant `graph_rewrite` chain.

```
schedule()                         tinygrad/schedule/__init__.py:29 create_schedule -> UOp(Ops.LINEAR, ...) :75-80
   │  (each kernel = Ops.SINK with KernelInfo arg; CALL(ast, bufs...))
   ▼
realize.py pm_compile               tinygrad/engine/realize.py:247-250  CALL(SINK)-> to_program(ast, Device[...].renderer)
   ▼
to_program()                        tinygrad/codegen/__init__.py:484 (cached) -> do_to_program :456
   ├─ full_rewrite_to_sink()        __init__.py:284-390   ← THE OPTIMIZER PIPELINE (below)
   ├─ ProgramInfo.from_sink()       uop/ops.py:1229        ← grid dims, vars, in/out slots
   ├─ ISARenderer: pre_isel + isel  __init__.py:473-475    ← only for isa/ backends (x86)
   └─ pm_to_program                 __init__.py:446-452
        do_linearize  :412  linearize() late/linearizer.py:8 → regalloc (ISA only) → LINEAR
        do_estimates  :426  Estimates.from_uops renderer/__init__.py:21
        do_assemble   :430  (ISA) → ctx.asm
        do_render     :436  ctx.render(list(lin.src)) → SOURCE string
        do_compile    :440  ctx.compiler.compile_cached(source) → BINARY
```

### `full_rewrite_to_sink` stage diagram (codegen/__init__.py:284-390)

| # | stage | file:line | what |
|---|-------|-----------|------|
| 1 | multi_pm | :290 | resolve in-kernel shards |
| 2 | pm_mops (early movement) | :293 | flatten movement ops |
| 3 | pm_load_collapse | :298 | collapse tensor-indexing reduces (simplify.py:155) |
| 4 | pm_split_ranges + pm_flatten_range | :301 | split `r%c` ranges (simplify.py:72) |
| 5 | initial symbolic | :304 | `sym` + fold cast consts — prerequisite for range simps |
| 6 | pm_simplify_ranges | :307 | merge adjacent ranges, shrink gated ranges (simplify.py:54) |
| 7 | **apply_opts** | :310 | opt/postrange.py:339 — BEAM search or hand-coded opts |
| 8 | postopt symbolic | :314 | sym + move WHERE on loads + reduce_unparented |
| 9 | **expander2** | :317 | expand REDUCE/RANGE/WMMA into per-element ops (upcast/loop expansion) |
| 10 | remove reduces (pm_reduce_local) | :320 | REDUCE→acc BUFFER/REG + merge ends |
| 11 | pm_add_local_buffers | :323 | STAGE→local buffer (GROUP_REDUCE) |
| 12 | **pm_add_gpudims** | :326 | gpudims.py:98 — inject gidx/lidx SPECIALs |
| 13 | expand broadcast / add loads | :330 | |
| 14 | **devectorize2** | :333 | unpack vector ops to scalar INDEX/LOAD/STORE |
| 15 | **memory_coalescing** | :339 | late/coalesce.py:103 — fold adjacent scalar loads into vector (SHRINK) |
| 16 | add images | :340 | late/coalesce.py:95 — IMAGE SHRINK→2D image index |
| 17 | lower index dtypes | :349 | pm_lower_index_dtype (uop/weak.py) |
| 18 | final symbolic | :352 | |
| 19 | early decompositions | :361 | decomp/op.py:76 — floordiv→idiv etc. |
| 20 | decomp dtypes | :364 | decomp/dtype.py:207 — long-as-2×int, fp8/half emulation |
| 21 | late decompositions | :368 | op.py:89 + transcendental.py:268 (EXP2/LOG2/SIN/SQRT) |
| 22 | pm_move_gates_from_index | :369 | late/gater.py:9 — gates off INDEX onto LOAD/STORE |
| 23 | final rewrite | :374 | commit weak + cast weak + renderer extra_matcher + split ends |
| 24 | implicit barriers | :377 | __init__.py:279 — auto `barrier()` for LOCAL RAW/WAR |
| 25 | pm_add_control_flow | :380 | late/linearizer.py:83 — RANGE gets backedge src (CFG) |
| 26 | number params | :384 | unnumbered PARAMs get slots |

Then `do_to_program` → `pm_to_program` (linearize → estimates → render → compile), each triggered by pattern-matching on the PROGRAM's growing src tuple (SINK → +LINEAR → +SOURCE → +BINARY), codegen/__init__.py:446-452.

## Kernel class

There is **no `Kernel` class** in this version. Its data role is played by two frozen dataclasses on the SINK/PROGRAM UOp args:

- `KernelInfo` — tinygrad/uop/ops.py:1191-1200: `name`, `axis_types`, `dont_use_locals`, `applied_opts`, `opts_to_apply` (overrides optimizer!), `estimates`, `beam` (BEAM depth), `function_name` property.
- `ProgramInfo` — tinygrad/uop/ops.py:1203-1249: `name`, `global_size`, `local_size`, `vars` (runtime ints), `globals/outs/ins` (buffer slots), `target`, `runtimevars`, `launch_dims()`; built by `from_sink()` which scans the sink for SPECIAL (`l`→local_size, `g`/`i`→global_size) and STORE/LOAD PARAM slots.

The old "shape string" lives on the `Scheduler` (codegen/opt/postrange.py:15): `rngs`, `full_shape`, `axis_types`, `shape_str()` (`['g0','g1','l0',...]` :34-41), `upcastable_dims`/`unrollable_dims` :111-115, `bufs` :326, `reduceop(s)` :320-324, `output_shape` :328. Kernel naming comes from `get_optimized_ast` postrange.py:52-63 (e.g. `E_123...` / `r_...` + opt colors).

## Optimizer (opt.py → opt/ package)

`tinygrad/codegen/opt/__init__.py` (20 LOC) defines the opt vocabulary:

- `OptOps` enum, opt/__init__.py:6-9: `TC, UPCAST, UNROLL, LOCAL, THREAD, GROUP, GROUPTOP, NOLOCALS, PADTO, SWAP`.
- `Opt` frozen dataclass `(op, axis, arg)`, opt/__init__.py:11-16.
- `KernelOptError` + `check()` :18-20 — every illegal opt raises this (beam search catches it as "candidate failed").

### Opt selection — apply_opts (opt/postrange.py:339-356)

1. `convert_loop_to_global()` :75-82 (WEAK output ranges → GLOBAL when renderer has locals)
2. If `KernelInfo.opts_to_apply` is set → apply exactly those opts (:343-344). This is how scheduled/CI-annotated kernels bypass search.
3. elif `beam >= 1` → `beam_search` (opt/search.py:115).
4. elif not `NOOPT` and no `applied_opts` → `hand_coded_optimizations` (opt/heuristic.py:8), skipped if kernel contains `Ops.STAGE` (multiblock) :354.

### Opt catalog (opt/postrange.py:126-217 `apply_opt`, `shift_to` :95-102)

| Opt | target axis | mechanism | guard (file:line) |
|-----|-------------|-----------|-------------------|
| UPCAST | GLOBAL/LOCAL/WEAK | `shift_to(rng, amt, UPCAST)` → `replaced_rng*amt + new_rng` (inner fast axis) | ≤16 (DSP exempt) :163 |
| UNROLL | GROUP_REDUCE/REDUCE | same split, unroll factor | ≤32 :160 |
| LOCAL | GLOBAL/WEAK | split, new rng becomes LOCAL (shared-mem axis) | has_local, !dont_use_locals :166-167; smem size check :150-152 |
| GROUP / GROUPTOP | REDUCE | split reduce; GROUPTOP puts new axis *outside* (`top=True`) | has_local, no nested reduces :173-176 |
| THREAD | WEAK | split to THREAD axis (top=True) | has_threads, ≤ global_max[0] :168-172 |
| NOLOCALS | — | sets dont_use_locals | no existing local axes :127-131 |
| PADTO | any const axis | grow range to multiple, add valid mask; loads get `Invalid` alt :188-202 | not upcast/thread, ≤4× work :190-193 |
| SWAP | GLOBAL↔GLOBAL | swap axis order of two GLOBAL ranges :203-212 | both GLOBAL :208 |
| TC | REDUCE | full tensor-core transform (`_apply_tc_opt` :219-316) | must be first opt :179 |

Axis-type → opt mapping table at :138-141. AxisTypes: `DEVICE GLOBAL WARP LOCAL WEAK GROUP_REDUCE REDUCE UPCAST UNROLL THREAD PLACEHOLDER LOOP` (uop/ops.py:17-19).

### Load/store optimization (upcast + coalescing algorithm)

Two-phase, split across files:

1. **Apply UPCAST** (postrange.py:162-164 → `shift_to` :95-102): replaces a range `r` by `(r//amt)*amt + r%amt` where the inner range is `AxisType.UPCAST`. All downstream INDEXes are re-simplified by `symbolic` so consecutive `r%amt` addresses appear as arithmetic.
2. **Expander** (`expander2`, codegen/__init__.py:84-90): `UPat(Ops.RANGE)` with arg in the range-map ctx becomes `UOp.const(tuple(range(vmax+1)))` reshaped to that axis — the upcast axis becomes a constant *vector* folded into every op (devectorized world still keeps vectors here).
3. **memory_coalescing** (late/coalesce.py:103-168): buckets all LOAD/STORE on (op, buffer, `root_src`, valid) and groups `idx = base + const` offsets; groups with consecutive offsets of length ≤ max vector (4, or 8/2 for half, 4 for images, [128..4] for DSP) become one `SHRINK(buf, offset, len)` with `stack`ed data for stores — this is what turns 4 upcasted scalar loads into `float4`.
4. Devectorize (codegen/__init__.py:333) then unpacks remaining vectors to scalars, and `do_devectorize` (:123-130) unpacks broadcasting.
5. Vector types only survive into cstyle render via `render_access` casting pointer to `float4*` (cstyle.py:189-192).

The multi-upcast heuristic (heuristic.py:114-137) scores candidate axes by `(num_strides, sum_strides)` — prefers axes appearing as `rng` (stride 1) terms in INDEX ADD splits, i.e. unit-stride contiguous.

### hand_coded_optimizations order (opt/heuristic.py:8-194)

1. Tensor cores if `USE_TC` and single reduce axis (or `TC_OPT≥1`) :28-41
2. IMAGE float4 upcast/UNROLL :47-58
3. Matvec (MV) special case :62-78 (`MV_BLOCKSIZE/THREADS_PER_ROW/ROWS_PER_THREAD` env)
4. GROUPTOP 16 if output upcastable prod ≤ 240 (2048 without NOLOCALS) :81-86
5. upcast small masked axes (stack/Winograd) :94-109
6. heuristic extra upcasts (×3/×4, ×128 DSP) :111-137
7. UNROLL last reduce ≤32, else UNROLL split 4 :139-153
8. fallback UPCAST 4 :156-158
9. LOCALS: expand axes first, sizes 32/16/8/4/3/2 ≤128 threads :162-179
10. THREAD (CPU threads) 32..2, ~128K ops/thread :183-192

BEAM actions catalog (opt/search.py:13-25): UPCAST {0,2,3,4,5,7}×8 axes, UNROLL {0,4,7}×5, LOCAL {2..29}×6, GROUPTOP {13..256}×3, GROUP {0,4,8,16}×3, TC×9, SWAP pairs, THREAD ×3, optional PADTO. Beam compiles+t**imes** each candidate on-device with `_try_compile`/`_time_program` (search.py:57,37), early-stops, dedups by compiled lib, filters 1000× compute, caches in diskcache (search.py:185).

## Late passes & decompositions

Late-stage passes in `tinygrad/codegen/late/`:

- **coalesce.py** — `indexing_simplify` (valid-index math, :57-62), image→(h,w) transform `pm_simplify_add_image` :95-101, `memory_coalescing` :103-168 (vectorization, see above).
- **gater.py** — `pm_move_gates_from_index` :9-29: `idx.where(gate, Invalid)` on INDEX/SHRINK → plain idx + gated LOAD with alt=0 / gated STORE. Temporary shim "while we remove this index style" (:1).
- **linearizer.py** — `linearize()` :8-51: priority topo-sort (PARAM -20, BUFFER -17/-18, LOAD -1, END -5, RANGE +5, STORE +1, weighted by run_count). `CFGContext` :53-81 computes END-nesting; `pm_add_control_flow` :83-85 gives RANGE a backedge src (loops become `for`). `pm_split_ends` :92-95.
- **regalloc.py** — ISA-only: linear-scan register allocator :9-108 (live ranges, two-address coalescing :78-80, spills to stack :50-59, loop prologue/epilogue handling :91-108), rewrite :110-132.

Decompositions in `tinygrad/codegen/decomp/`:

- **op.py** — `get_simplifying_rewrite_patterns(ops)` :76-86: `FLOORDIV→CDIV+sign-fix` :64-66, `FLOORMOD→CMOD+where` :68-72, pow2 `%`→`&`, THREEFRY→`threefry2x32` :48-60, MAX→CMPLT+WHERE if backend lacks MAX. `get_late_rewrite_patterns(ops, disable_fast_idiv)` :89-133: DeMorgan `~(a&b)→(a|b)` inverse, `MUL by 2^k→SHL`, `CDIV by 2^k→SHR` (signed via bias), **fast_idiv magic-number division** :20-44 (Hacker's Delight ch.10, magicgu :10-18; disabled on Metal :23), CMOD→`x - d*(x//d)`, `x*-1→NEG`, `NEG+ADD→SUB`, CMPLT canonical forms, `x!=y → !(x==y)` if CMPEQ, `a*b+c→MULACC` fusions :126-128, RECIP→FDIV for backends with FDIV.
- **transcendental.py** — 1.0-ULP software float lib built from UOps: `xexp2` :193-217 (rint + polyN 13-term + `ldexp2k`), `xlog2` :219-255 (ilogb2k + rational poly), `xsin` :170-191 (Payne-Hanek reduction :66-113 for |x|>30, Cody-Waite :115-147 below; sleef coefficients), `xpow` :257-265 (`b**e = exp2(e*log2(b))`, sign/odd handling), SQRT→xpow(0.5) :276. Only fired when backend `code_for_op` lacks EXP2/LOG2/SIN or `TRANSCENDENTAL≥2` (`get_transcendental_patterns` :268-277).
- **dtype.py** — `pm_long_decomp` :137-165: int64 as two int32 words, `l2i` :20-79 implements NEG/CAST/BITCAST/SHL/SHR/ADD/SUB/MUL/CDIV/CMOD/CMPLT/CMPEQ/CMPNE/XOR/OR/AND/WHERE/MAX on (lo,hi) pairs (TAOCP 4.3.1). `pm_float_decomp` :168-193: fp8/bf16/half emulated as float/uint32 with `f2f` bit-math conversion :92-117 (rne rounding, fnuz/NaN handling). `do_dtype_decomps` :195-205 picks emulation target per dtype in `EMULATED_DTYPES`/unsupported.

Order in pipeline: early decomp (:361) → dtype decomp (:364) → late decomp + transcendental (:368).

## Simplification strategies

`tinygrad/codegen/simplify.py` (159 LOC), all `PatternMatcher` rules over the UOp graph:

- **pm_flatten_range** :16-19 — REDUCE/END sources become the single `UOp.sink(...).ranges` list (dedup/order).
- **pm_split_ranges** :72-76 — if a range appears as `r % c` (mark_range_mod), substitute `r → (r//c)*c + (r%c)` two-ranges.
- **pm_simplify_ranges** :54-60 — `simplify_merge_adjacent` :23-41 merges adjacent same-type ranges `r0,r1 → r0*r1` only if the divmod count doesn't increase; `mark_gated` :43-52 tracks `r < c` guards to shrink range bounds.
- **reduce simplification** :80-130 — `reduce_unparented` (ranges not in src → `*size` / `**size`), lift `x+y < c` → `x < c-y`, lift `x*y < c` (x>0) → `x < (c+y-1)//y`, gated-sum→clamp formula `min(upper,N)-max(lower,0)`, distributivity `Σ(x)+Σ(y)`, `(PARAM & y).where(c,0).reduce→y.where(c,0).reduce*PARAM`, bool-cast MUL→WHERE.
- **pm_load_collapse** :155-158 — `reduce_load_collapse` :147/132-145: REDUCE(ADD) over an index expression turns tensor-indexing into variable-substituted closed form (generic gather→arange style).

Plus the big symbolic engine in `tinygrad/uop/symbolic.py` (464 LOC, `sym`, `symbolic`, `symbolic_simple`, pm_* rules) which runs 6+ times in the pipeline (see stages 5/8/14/17/18) — that's where the old `simplify()` heavy lifting now lives.

## gpudims (codegen/gpudims.py)

- `add_gpudims` :41-88: collect RANGEs by AxisType → global_dims (GLOBAL/THREAD), local_dims (WARP/LOCAL/GROUP_REDUCE). Index construction:
  - `has_threads` (CPU) → `core_id` variable :60
  - `dont_use_locals` → `gidx` only :61-63
  - else `gidx` + `lidx` SPECIALs via `get_grouped_dims` :66-70
- `get_grouped_dims` :27-39: pack into ≤3 dims (each ≤ renderer `global_max`/`local_max`) via `_group_dims` (multiply adjacent) :8-15 and `_split_dims` (factor into next dim) :17-25; then `ssimplify(flat // prod(...))` and `% dims[i]` recover per-dim indexes :38-39.
- Stores missing local dims in their index get an `eq(0)` validity mask :76-81.
- `pm_device_to_var` :90-96: DEVICE axis → `_device_num` variable bound per device at launch.

## Renderer inventory

`Renderer` base — tinygrad/renderer/__init__.py:59-84: attributes `supports_float4, has_local, has_threads, has_shared, global_max (3×0x8FFFFFFF), local_max, global_prod_max, shared_max (32768), tensor_cores, extra_matcher, code_for_op`, methods `render(uops)->str`, `asm(prg,lin)->bytes`, `supported_dtypes()`, `compiler` (device.py `Compiler`). `Estimates` :10-57 (flops/lds/mem computed over LINEAR uops with loop multipliers).

| renderer | class (file:line) | language | target | LOC (file) |
|---|---|---|---|---|
| cstyle base | `CStyleLanguage` cstyle.py:118 | C-family | abstract base (render_kernel, loops, types) | 604 |
| clang | `ClangRenderer` cstyle.py:256 | C (clang, ext_vector_type) | CPU | — |
| opencl | `OpenCLRenderer` cstyle.py:306 | OpenCL C | GPU (IMG etc.) | — |
| metal | `MetalRenderer` cstyle.py:342 | Metal Shading | Apple GPU (tensor cores Apple≥7) | — |
| cuda | `CUDARenderer` cstyle.py:394 | CUDA C (NVRTC) | NVIDIA GPU | — |
| nvcc | `NVCCRenderer` cstyle.py:471 | CUDA C (nvcc) | NVIDIA | — |
| hip | `HIPRenderer` cstyle.py:477 | HIP C | AMD GPU | — |
| hipcc | `HIPCCRenderer` cstyle.py:587 | HIP (hipcc) | AMD | — |
| qcom | `QCOMCLRenderer` cstyle.py:590 | OpenCL | Qualcomm | — |
| ptx | `PTXRenderer` ptx.py:137 | PTX asm (SSA regs) | NVIDIA (sm75/80/89 TC) | 233 |
| wgsl | `WGSLRenderer` wgsl.py:57 | WGSL | WebGPU/AGX/VULKAN | 117 |
| llvmir | `LLVMRenderer` llvmir.py:148 | LLVM IR | generic | 287 |
| cpu llvm | `CPULLVMRenderer` llvmir.py:204 | LLVM IR | CPU | — |
| amd llvm | `AMDLLVMRenderer` llvmir.py:227 | LLVM IR + amdgcn intrinsics | AMD GPU | — |
| nir | `NIRRenderer` nir.py:117 | Mesa NIR (via nir_instr DSL) | MESA-family | 324 |
| nak | `NAKRenderer` nir.py:251 | NIR (NV intrinsics) | NVIDIA via mesa/nak | — |
| lvp | `LVPRenderer` nir.py:258 | NIR (lavapipe options) | Vulkan software | — |
| ir3 | `IR3Renderer` nir.py:288 | NIR (freedreno options) | Qualcomm Adreno | — |
| isa base | `ISARenderer` isa/__init__.py:39 | instruction-selection base (pre_isel/isel/pre_regalloc/post_regalloc matchers, two-address, spill/fill) | custom ISA | 50 |
| x86 | `X86Renderer` isa/x86.py:803 | x86-64 asm (assembled at runtime) | CPU | 881 |
| amd/ helpers | dsl.py (`Inst`, `FixedBitField`, `EnumBitField`), generate.py (instruction encoder), elf.py, sqtt.py | AMD GCN instruction *decoding/encoding* for runtime disasm | AMD | 456+531+111+745 |

amd/ has **no Renderer subclass** — it's used by the HIP runtime for instruction format detection/SQTT.

Renderers are selected per-device via `Device._select_renderer` (tinygrad/device.py:360, env-var overridable list `Device[dev].renderers`).

## Example: `C = A * 2.0 + B` elementwise over 4096 floats (GPU)

1. **Schedule** → `Ops.SINK` with `KernelInfo(name=...)`, RANGE g0(4096, GLOBAL), STORE into C, LOADs from A/B.
2. **apply_opts** (postrange.py:339): no reduce → skip TC; GROUPTOP needs reduce (fails); upcastable g0 mod 4 == 0 and stride-1 in all buffers → `UPCAST(axis=g0, amt=4)` (heuristic.py:157). SINK now tagged, `applied_opts=(Opt(UPCAST,0,4))`.
3. **expander2** (codegen/__init__.py:317): UPCAST range → CONST vector `(0,1,2,3)`; all ALU ops become 4-wide vector math.
4. **remove reduces**: no REDUCE, no-op. **add gpudims** (gpudims.py:41): global shape 1024 → `gidx0`.
5. **devectorize2** (codegen/__init__.py:333): elementwise ops unpacked to 4 scalar ALUs each (`val_0..val_3`); loads `A[gidx*4+0..3]`.
6. **memory_coalescing** (late/coalesce.py:103): 4 loads with consecutive offsets on same `root_src` → 1 `SHRINK(A, gidx*4, 4)` LOAD; store → SHRINK STORE with STACK.
7. **decomps**: none (ADD/MUL native everywhere).
8. **pm_to_program**: linearize (late/linearizer.py:8) → `do_estimates` → `do_render` (cstyle `_render` :200 walks LINEAR, emits SSA `const/alu/val/bidx` lines, `render_kernel` :149 wraps `__kernel void` with buffer params) → source string → `do_compile` via NVRTC/Metal/clang → `Ops.BINARY`.

## Surprises

- **No ScheduleItem / no Kernel class** — this tree is fully post-refactor: everything from scheduling to binary is UOp graph rewriting with `KernelInfo`/`ProgramInfo` dataclass args.
- **Optimization IS graph rewriting** — all 26 stages are `PatternMatcher`/`graph_rewrite` calls; `apply_opts` is the only place with imperative kernel-state mutation (`Scheduler`).
- **`pm_to_program` is state-machine by pattern**: the PROGRAM src tuple grows SINK→LINEAR→SOURCE→BINARY and four separate rules fire in order (codegen/__init__.py:446-452).
- **Opt legality via exceptions**: `check()` raises `KernelOptError`, which beam search swallows per-candidate (search.py:111). There is no opt-validity model.
- **expander runs *before* gpudims** (codegen/__init__.py:317 vs :326) — opt axes become constant vectors, GPU grid indices come later.
- **fast_idiv (magic multiply)** is still here, but disabled on Metal (op.py:23) due to compiler bug.
- **Software transcendentals are real**: Payne-Hanek/Cody-Waite sin, 13-term exp2, all as UOp graphs — used whenever a backend lacks hardware SIN/EXP2/LOG2 or `TRANSCENDENTAL≥2`.
- **int64 → 2×int32 emulation** (TAOCP 4.3.1) and fp8/half emulation are in codegen (decomp/dtype.py), not in the renderers.
- **PTX renderer does its own SSA naming** (ptx.py:180-227) instead of cstyle; NIR renderer generates Mesa NIR *structs* via a DSL (nir.py), and the x86 renderer assembles at runtime via isa/x86.py.

## Gaps

- Did not trace `tinygrad/uop/symbolic.py` internals (464 LOC — the actual expression simplifier); only noted where it runs in the pipeline.
- Did not inventory `tinygrad/schedule/rangeify.py` (`pm_mops`, `get_kernel_graph`, `BufferizeOpts`) — produces the pre-opt AST.
- Did not detail `uop/weak.py` (`pm_lower_index_dtype`, `pm_commit_weak`) or `uop/spec.py` (type checking) beyond noting their call sites.
- Beam-search runtime behavior (pool, diskcache keys, BEAM_* envs) summarized, not exhaustively enumerated.
- Renderer `extra_matcher`/`code_for_op` coverage per backend only spot-checked (base cstyle + PTX + partial NIR/LLVM).
- Runtime compiler classes (NVRTC/MetalCompiler/ClangCompiler in `tinygrad/runtime/support/`) out of scope.
