# 09 — Optimizer Pipeline Deep Dive

> tinygrad master @ commit 95ca5081f (2026-08-13). All citations are `file:line`, verified by reading.
> NOTE: the old `codegen/linearizer.py` + `codegen/kernel.py` + `schedule.py` architecture is GONE. The pipeline is now: `schedule/` (graph-level) → `codegen/opt/` (kernel opts on UOp) → `codegen/__init__.py` full_rewrite_to_sink (expander, coalescer, decomps) → `late/linearizer.py` (linearize) → renderer.

## Pipeline map (where things live now)

- `tinygrad/codegen/__init__.py` — `full_rewrite_to_sink()` (line 284) is the master pass list; `to_program()` (line 484) drives it.
- `tinygrad/codegen/opt/` — kernel-optimization stage: `__init__.py` (OptOps enum), `postrange.py` (Scheduler + apply_opts), `heuristic.py` (hand_coded_optimizations), `search.py` (beam_search), `tc.py` (TensorCore catalog).
- `tinygrad/codegen/late/` — post-opt passes: `coalesce.py` (memory coalescing + image transform), `gater.py` (gate movement), `linearizer.py` (linearize), `regalloc.py` (linear-scan regalloc for ISA renderers).
- `tinygrad/codegen/decomp/` — `transcendental.py`, `op.py`, `dtype.py`.
- `tinygrad/codegen/simplify.py` — range/reduce simplifications (NOT the algebraic simplifier; that is `tinygrad/uop/symbolic.py`).
- `tinygrad/schedule/` — `__init__.py` (create_schedule Kahn ordering), `memory.py` (memory planner), `rangeify.py` (kernel splitting), `indexing.py`, `multi.py`, `allreduce.py`.

## OptOps catalog

Defined in `tinygrad/codegen/opt/__init__.py:6-9`. `Opt` dataclass at `:11-16` (`op`, `axis`, `arg`). Ordering: enum `__lt__` compares `.value` (`:9`) so `OptOps.TC < OptOps.UPCAST < ...` — the enum order IS the canonical application order.

| Opt | One-line description | Key constraints (postrange.py `apply_opt`) |
|---|---|---|
| `TC` | Insert WMMA tensor-core op for matmul reduce (MUL+ADD) | must be **first** opt (postrange.py:179); arg=(tc_select, tc_opt, use_tc) (postrange.py:181-184) |
| `UPCAST` | Split a GLOBAL/LOCAL/WEAK axis by `amt`, inner part becomes AxisType.UPCAST (vectorized) | `amt<=16` unless DSP (postrange.py:162-163); axis must be GLOBAL/LOCAL/WEAK (postrange.py:164) |
| `UNROLL` | Split a REDUCE/GROUP_REDUCE axis by `amt` → AxisType.UNROLL | `amt<=32` (postrange.py:160); axis must be GROUP_REDUCE/REDUCE (postrange.py:161) |
| `LOCAL` | Split GLOBAL/WEAK axis by `amt` → AxisType.LOCAL (workgroup dim) | needs `ren.has_local` (postrange.py:133-134); axis must be GLOBAL/WEAK (postrange.py:167); forbidden with `dont_use_locals` (postrange.py:166) |
| `THREAD` | Convert a WEAK range into a hardware thread range (`top=True` split) | needs `ren.has_threads` (postrange.py:168-169); ≤ global_max[0] (postrange.py:170); only one THREAD (postrange.py:171); axis must be globalizable WEAK (postrange.py:172) |
| `GROUP` | Split REDUCE axis by `amt` → GROUP_REDUCE (shared-mem reduce) | axis must be REDUCE (postrange.py:176); shared-mem size checked vs `ren.shared_max` (postrange.py:148-152); cannot nest a GROUP_REDUCE inside another reduce (postrange.py:153-157); forbidden after TC (postrange.py:174) |
| `GROUPTOP` | Like GROUP but inner/outer order flipped (`top=True` in `shift_to`, postrange.py:177) | same as GROUP |
| `NOLOCALS` | Set `dont_use_locals`, preventing any LOCAL/THREAD-style opts | only valid if no WARP/LOCAL/GROUP_REDUCE axes yet (postrange.py:127-131) |
| `PADTO` | Round an axis size up to multiple of `arg`, masking with valid/Invalid | axis must be CONST-sized (postrange.py:189); not UPCAST/UNROLL/THREAD (postrange.py:190-191); pad ≤ 4× work (postrange.py:193) |
| `SWAP` | Swap arg numbers of two GLOBAL axes (launch-order change) | both must be GLOBAL (postrange.py:208) |

## Opt selection algorithm — and the beam-search claim

**VERDICT on the BREADTH-AGENT claim ("beam search still exists in apply_opts"): TRUE, but it is a real time-based beam search, not exhaustive enumeration — and it is OFF by default (BEAM=0).**

The entry point is `apply_opts(ast, ren, beam:int=0)` in `tinygrad/codegen/opt/postrange.py:339-356`. Selection order:

1. If `ast.tag is not None` → skip optimization entirely (`:340`). This is the re-run/dedup path.
2. `Scheduler(ast, ren)` created; `convert_loop_to_global()` (postrange.py:342, impl `:75-81`) rewrites output WEAK ranges to GLOBAL when the renderer has no locals.
3. If `KernelInfo.opts_to_apply is not None` → apply those exact opts, **no search** (postrange.py:343-344). This is how the scheduler forces opts (rangeify.py:550 sets `KernelInfo(opts_to_apply=lctx.opts)` from a CONTIGUOUS node carrying a tuple of `Opt` as its arg, extracted at rangeify.py:526).
4. `elif beam >= 1:` → **beam_search** (postrange.py:345-350). `beam` comes from `KernelInfo.beam` (uop/ops.py:1198), which is injected by `pm_beam` in `tinygrad/engine/realize.py:242-244` when the `BEAM` contextvar ≥ 1 (realize.py:269).
5. `elif not NOOPT and (ast.arg is None or ast.arg.applied_opts == ()):` → `hand_coded_optimizations(k)` (postrange.py:351-355). Skips if any `Ops.STAGE` in the ast ("hand_coded_optimizations doesn't support multiblock opts yet", postrange.py:353-354).
6. Otherwise → nothing applied.

**Is beam a real beam?** Yes — `beam_search` in `tinygrad/codegen/opt/search.py:115-187`:
- Action catalog: `actions` list at search.py:13-25 (UPCAST×{0,2,3,4,5,7}×8 axes, UNROLL×{0,4,7}×5, LOCAL×{2,3,4,8,13,16,29}×6, GROUPTOP×{13,16,28,29,32,49,64,256}×3, GROUP×{0,4,8,16}×3, optional PADTO, TC, SWAP pairs, THREAD, NOLOCALS).
- Each iteration: `candidates = flatten(get_kernel_actions(si, include_0=False).values() for si,_ in beam)` — **one action per candidate** (search.py:143), each candidate is compiled (`_try_compile`, search.py:57-79) and **timed on device** (`_time_program`, search.py:37-50), `beam = opts[:amt]` keeps top-`amt` (search.py:174-176), loop until best time < `BEAM_MIN_PROGRESS` (search.py:175).
- So: it enumerates all *single-step* opt combinations greedily across iterations (beam-width `amt`), not the full cross-product. It compiles+tunes; cache in `diskcache_put("beam_search", key, beam[0][0].applied_opts)` (search.py:185).
- Beam search has NEVER been deleted from codegen/ (`git log -S beam_search --diff-filter=D -- tinygrad/codegen/` is empty); it just moved from `linearizer.py` → `lowerer.py` → `opt/search.py`.

**NOOPT / OptFlags:** `NOOPT` is a ContextVar (helpers.py:231) checked at postrange.py:351. There is **no OptFlags concept anymore** (grep found only unrelated libclang autogen symbols); the old `OptFlags` const-tracking was removed with the linearizer. `NOLOCALS` ContextVar (helpers.py:238) forces a `NOLOCALS` opt inside `hand_coded_optimizations` (heuristic.py:163-164) and adds it to beam actions (search.py:25).

**Ordering constraints between opts** (all `check()` calls raising `KernelOptError`):
- TC must be first: postrange.py:179. GROUP/GROUPTOP forbidden after TC: postrange.py:174.
- LOCAL/THREAD forbidden after NOLOCALS: postrange.py:166, 171 (dont_use_locals).
- GROUPTOP/GROUP pick REDUCE axes via `real_axis` (postrange.py:117-124); UNROLL indexes `unrollable_dims` (GROUP_REDUCE/REDUCE, postrange.py:114-115); UPCAST indexes `upcastable_dims` (GLOBAL/LOCAL/WEAK, postrange.py:111-112).
- Note: the old linearizer rule "UNROLL requires UPCAST" is **gone**; there is no cross-opt prerequisite other than the axis-type checks above. In `hand_coded_optimizations` the heuristic applies GROUPTOP → (early-return) → masked upcasts → more upcasts → UNROLL → locals → threads, so upcast-before-unroll ordering is emergent, not enforced.

## Load/store optimization algorithm (step-by-step)

Where: `tinygrad/codegen/late/coalesce.py` `memory_coalescing()` (:103-168) — the late pass added 2026-06-23 (#16716, "switch to the new memory coalescer"). `float4_axis` **no longer exists** (grep: 0 hits); the expander/coalescer replaced it.

Chain (from `full_rewrite_to_sink`, codegen/__init__.py):
1. **Opt stage**: UPCAST/UNROLL opts split ranges so inner ranges carry `AxisType.UPCAST`/`AxisType.UNROLL` (postrange.py:138-141 `opt_to_at`, via `shift_to` :95-102).
2. **Expander** (`expander2`, codegen/__init__.py:84-90): `build_range_map` (codegen/__init__.py:42-47) maps every UPCAST/UNROLL range's `arg[0]` (its global axis id) → a contiguous vector dimension index. `expander2` rewrites each such `Ops.RANGE` into `UOp.const(tuple(range(vmax+1)))` reshaped so that axis is the active dim (codegen/__init__.py:86-88); `expand_reduce` (:49-63) and `expand_wmma` (:77-82) do the analogous job for reduces/WMMA. Result: every uop under an upcasted axis becomes a vector (STACK) of width = upcast size. **This is how the expander "finds vectorizable inner dims": it doesn't search — upcast axes ARE the vector dims by construction**, one per upcasted/unrolled range.
3. **Devectorize** (`devectorizer2`, codegen/__init__.py:148-168 + `indexing_simplify` from coalesce.py:57-62): unpacks elementwise ops into scalar uops (do_devectorize :123-130), so the program is a sea of scalar LOAD/STORE at consecutive offsets. `indexing_simplify` (:59-62) hoists valid-mask conditions out of indices (`simplify_valid_load` :40-42, `simplify_valid_image_load` :44-55 with `_drop_valid_stmts` :11-38 dropping provably-false bound clauses).
4. **Coalescing** (`memory_coalescing`, codegen/__init__.py:339): buckets all LOAD/STORE by `(op, buf, root_src_of_idx, valid)` with the constant offset as the bucket key (coalesce.py:107-122). `root_src` extraction: `idx = root + const` → group by `root` (coalesce.py:117-120); all-CONST or Invalid idxs get special keys (:119-120). Then, per bucket, offsets are sorted and grouped into **consecutive runs** via `itertools.groupby(enumerate(sorted(offsets)), lambda x: x[1]-x[0])` (coalesce.py:144). Allowed vector lengths: `[8,4,2]` for half w/ ALLOW_HALF8, `[4,2]` otherwise (float4 family), images `[4]` (coalesce.py:137-141), DSP `[128,64,32,16,8,4]` without divisibility requirement (coalesce.py:130-132); `offset.divides(l)` required unless DSP (`:148`). Stores: one `SHRINK` store of `UOp.stack(*datas)` (coalesce.py:153-158); loads: one `SHRINK` load, consumers get `ld.index(i)` (coalesce.py:161-164). Applied via `sink.substitute(replacements, name="memory coalescing")` (:168). Bypass env `DMC` (:104).
5. **Images**: `pm_simplify_add_image` (coalesce.py:95-101) — `transform_to_image` (:73-93) rewrites a SHRINK load into a 2D image `buf.index(y, x, dtype=float)` choosing (height,width) that drops the most valid statements (tiebreak: fewest index nodes, :87). `image_valid_dims` (:65-71) computes legal (h,w) pairs from `IMAGE_PITCH_ALIGNMENT` in the arch string. Upcast-by-4 for images is forced early in the heuristic (heuristic.py:47-58) so all four unit-stride lanes share one validity (comment :51).

## Upcasting (profitability)

- **`float4_axis` is gone.** Profitability is now structural:
  1. Masked-axis upcast: axes ≤7 with WHERE gates upcast to collapse Tensor.stack-style masked dims, product ≤ 49, skipping when IMAGE occupancy would drop below `OCCUPANCY_FLOOR` (heuristic.py:93-109).
  2. Iterative "more upcasts": while `prod(output_shape[upcastable_dims]) >= 1024` and `upcast_size() < 32`, choose the axis (among {3,4} splits, or 128 first on DSP) minimizing `(num_strides, sum_strides)` — a cost model counting which buffers have the range in their index and the stride magnitude (heuristic.py:111-137; stride summation :124-131).
  3. Unroll small reduce: last unrollable dim ≤32 → UNROLL arg 0 (full unroll), else split by 4 (heuristic.py:141-153).
  4. Fallback: if nothing upcasted, upcast last upcastable dim by 4 (heuristic.py:156-158).
  5. TC path: after a TC opt, try upcasting M/N by 5/4/3/2 and localizing N by 4/2 (heuristic.py:34-40).
- Hard caps: `upcast_size < 32` loop condition (heuristic.py:114), UNROLL ≤32, UPCAST ≤16 (postrange.py:160-163). `Scheduler.upcast_size()` = product of UPCAST+UNROLL axes (postrange.py:107).

## Tensor cores & late passes

**TC opt** (postrange.py:219-316 `_apply_tc_opt`): requires reduceops (postrange.py:220), reduce op ADD over a MUL (`:222-225`), dtype/dims match a `TensorCore` from the catalog (`:230-232`), TF32 gated by ALLOW_TF32 (`:231`). Picks X/Y/reduce ranges as `itertools.product(in1_ranges, in0_ranges, red_ranges)[axis]` (:244-246, note: in0/in1 deliberately switched, comment :243). Pads non-divisible dims when `tc_opt>=2` (PADTO, :257-261), creates the warp via `tc.opts` "l"/"u" shifts (`:264-278`), then builds `UOp.wmma(srcs..., tc.dims, device, tc.threads, tc_upcast_axes=...)` with swizzle permutes from `permutes_for_shape_str` (:286-308). `use_tensor_cores==2` = shape only, no WMMA (`:280`).

**`TensorCore` dataclass** (opt/tc.py:6-16): `dims=(N,M,K)`, `threads`, `elements_per_thread`, `dtype_in/out`, `opts` (tuple of "ux"/"lx"), `swizzle` tuples; `__post_init__` validates N·M = 2^(locals+upcasts), threads = 2^locals, etc. (tc.py:41-72). Catalogs: cuda_sm75/80/89 (tc.py:94-96), amd_rdna3/4 + cdna3/4 (tc.py:103-137), metal (tc.py:177-182). RDNA/CDNA WMMA validation pattern matchers at tc.py:139-174.

**TOPZ/GEMV etc.**: `TOPAZ` doesn't exist (grep: no hits in late/ or codegen/). The GEMV-style matvec heuristic is `MV_BLOCKSIZE/MV_THREADS_PER_ROW/MV_ROWS_PER_THREAD` in heuristic.py:60-78 (`MV` env, default 1): for reduceop ADD of MUL of two INDEX loads with a REDUCE axis, applies GROUP(0, MV_THREADS_PER_ROW)+LOCAL(MV_BLOCKSIZE)+UPCAST(MV_ROWS_PER_THREAD) (:74-77).

**late/ inventory** (what runs after opt, before render — from codegen/__init__.py:330-390):
- `late/coalesce.py` — memory coalescing + image transform (see above).
- `late/gater.py` `pm_move_gates_from_index` (gater.py:9-29): moves WHERE-gated image/INDEX loads into `load(alt, gate)` form (gated load/stores with explicit gate src).
- `late/linearizer.py` — `linearize()` (:8-51): priority toposort (PARAM -20, BUFFER -17/-18, LOAD -1, STORE +1, RANGE +5, END -5, weighted by run_count product of loop sizes :20,33); `CFGContext` (:53-81) computes range nesting edges; `pm_add_control_flow` (:83-85); `pm_split_ends`/`do_split_ends` (:87-95).
- `late/regalloc.py` — linear-scan register allocation for ISARenderers (`LinearScanRegallocContext` :9-108, furthest-next-use allocation `alloc()` :41-47, spill/fill :50-59, loop prologue/epilogue remat :91-108).
- Assembled in `do_linearize` (codegen/__init__.py:412-424) → `do_estimates` (:426-428) → `do_assemble`/`do_render`/`do_compile` (:430-444) via `pm_to_program` (:446-452). Decomps run BEFORE linearize (codegen/__init__.py:356-369).

## Decompositions (representative examples)

All in `tinygrad/codegen/decomp/`, applied in two waves (codegen/__init__.py:356-369): **early decomps** = `symbolic_simple+pm_fold_cast_const+get_simplifying_rewrite_patterns(supported_ops)` (:360-361), then dtype decomp + **late decomps** = `get_late_rewrite_patterns` + `get_transcendental_patterns(supported_ops, TRANSCENDENTAL>=2)` (:364-368). "supported_ops" = `ren.code_for_op.keys()` (:359) — decomp only fires for ops the renderer can't emit natively.

- **exp2 13-term**: `xexp2` (transcendental.py:193-217): rintk rounding (:201-203), polynomial with 13 non-zero coeffs in [−log2/2, log2/2] (float32: 7 terms :209; float64: 12 terms :206-208), `ldexp2k` scale (:210), ±inf/0 clamping (:211-215), NaN (:217). Paper: arXiv 2001.09258.
- **log2**: `xlog2` (transcendental.py:219-255): denormal rescale (:228-233), `ilogb2k`/`ldexp3k` extraction (:231-232), rational poly in x=(m−1)/(m+1) (:235-244), specials (:247-255).
- **Payne-Hanek sin**: `payne_hanek_reduction` (transcendental.py:66-113): 190-bit 2/π table (:77), 96-bit extraction via `_take`/`_shl_lazy`/`_shr_lazy` (:88-101), 64×64→128 product (:105), quadrant from `p>>62` (:108), remainder scale by 3.406e-19 (:110). Used for |x|≥switch_over (default 30) in `xsin` (:170-191); small args use **Cody-Waite** `cody_waite_reduction` (:115-147) with sleef-derived split-π constants (:125, :138-141). `sin_poly`/`sin_poly_small`/`sin_poly_large` quadrant selects (:152-166).
- **fast_idiv magic numbers**: `magicgu` (op.py:9-18) — Hacker's Delight ch. 10: finds (m,s) with x//d == (x·m)>>s over [0,vmax]. `fast_idiv` (op.py:20-44): skips METAL (compiler bug, :21-23), vmin/vmax range checks (:27-28), signed fixup `+ (x<0)` (:31), powers-of-2 factor stripping (:34-36), widen-dtype fallback (:39-43). Fired from `get_late_rewrite_patterns` only for x≥0 (op.py:104-110). Disable: `DISABLE_FAST_IDIV` (codegen/__init__.py:366).
- **2×int32 long emulation**: `l2i` (dtype.py:20-79) — long/ulong as (lo, hi) pairs: ADD with carry `(low.bitcast(uint) < a0.bitcast(uint))` (:48), SUB borrow (:49), MUL via 16-bit unpack32 splits + Karatsuba-ish cross terms (:50-53), CDIV/CMOD = 64-iteration restoring division (TAOCP 4.3.1, :54-72), CMPLT/CMPEQ on word pairs (:73-74), SHL/SHR with cross-word carry (:39-47). Driven by `pm_long_decomp` (dtype.py:137-165) which `rtag`s consumers with (word, dtype) and memos splits in ctx (:81-85).
- Other decomp families: `threefry2x32` (op.py:48-60), floordiv/floormod→trunc (op.py:64-72), f2f float conversion with RNE rounding (`f2f` dtype.py:92-117, `rne` :90), xpow = exp2(e·log2(|b|)) with sign rules (transcendental.py:257-265), SQRT→xpow(0.5) (:276).

## Memory planner internals

`tinygrad/schedule/memory.py` `memory_plan_rewrite(linear, held_bufs)` (:20-62), called from schedule/__init__.py:203 after `create_linear_with_vars`. Disabled by `NO_MEMORY_PLANNER` (:21).

- **Data structures**: `first_appearance`/`last_appearance` dicts (UOp→index into `linear.src`), computed by one pass over the linearized kernel list (`:25-34`); `nbytes` dict with 256-byte block rounding (:41-42); `offsets` dict; `peaks: dict[LaneKey, tuple[int, TLSFAllocator]]` where `LaneKey=(device, lane)` (:18, :48). **Yes: TLSF per-lane arenas** — one `TLSFAllocator(total_memory, block_size=256, lv2_cnt=32)` per (device, lane) (:48), from `tinygrad/runtime/support/memory.py:14` (two-level segregated fit: lv1 = MSB bucket, lv2 sub-buckets; block list `self.blocks` with free-block merge on free, memory.py:24-31, 46-60).
- **Liveness**: buffers are "open events" at `first_appearance[b]` and "close events" at `last_appearance[b]+1` (+ extra `buf_hold` for COPY bufs to avoid copy→compute→copy races, :38-44). Sorted open/close event sweep allocates/frees into the lane's TLSF (`:49-52`). `up_last` (old planner) is gone.
- **Lanes**: copy buffers and compute buffers get separate lanes (`_key` :37) to avoid spurious dependencies.
- **Aliasing/overlap reuse**: each internal BUFFER is replaced by `arena[offset:offset+nbytes].bitcast(dtype)` (`replace_map` :57, applied with `walk=True` :62) — multiple live-disjoint buffers share the same arena (that IS the overlap reuse; offsets come from TLSF which reuses freed blocks). `_can_plan` (:12-16) excludes CL/WEBGPU/DISK/TINYFS (no views). `held_bufs` (externally pinned buffers) excluded (:12-16, :21-22).
- DEBUG≥1 prints memory savings (:59-60).

## Scheduler ordering & fusion blockers

`create_schedule(sched_sink)` in `tinygrad/schedule/__init__.py:29-80`. Kahn-style topological order:
- Iterates the AFTER graph (`_split_after` :22-27: CALL/END = kernels, AFTER = deps, STORE = outputs). Buffer states resolve to AFTER|BUFFER|PARAM via `_unwrap_src`/`_states` (:10-20).
- **RAW edges**: kernel's read states → the AFTER (and its kernels) that produced them adds child edges + in_degree (:44-53).
- **WAR edges**: a kernel reading state S gets an edge to kernels of a *newer* write `a` that supersedes S (`a is u`/`prev_state is not s` filters, :56-62) — i.e. readers must run before a subsequent writer of the same buffer.
- Ready queue drained with `deque` (:65-78); `Ops.LINEAR` nodes splice inline (:69-70); cycle check :79.
- **What forces a buffer to be realized** (in rangeify, `schedule/rangeify.py`): `split_store` (:541-554) cuts kernels at STORE/END nodes whose open ranges are only DEVICE (:542-543); any STAGE/AFTER/PARAM/MSELECT boundary realized in `debuf`/`handle_after` (:468-487). `local_bufferize` (rangeify.py:262-280) materializes LOCAL stages for GROUP_REDUCE-style reductions. So: a buffer is realized when a kernel split boundary cuts across it, when it's an input PARAM, or when a reduce needs shared memory — the fusion "blockers" are the kernel-cut points (stores with only device ranges open) plus COPY kernels (schedule/__init__.py:145-147).
- `KernelInfo(opts_to_apply=...)` from CONTIGUOUS-carried opts: rangeify.py:525-527.

## KernelInfo fields

`tinygrad/uop/ops.py:1190-1200`:

```python
@dataclass(frozen=True)
class KernelInfo:
  name: str = "test"                 # kernel name (:1192)
  axis_types: tuple[AxisType,...]    # (:1193)
  dont_use_locals: bool = False      # (:1194)
  applied_opts: tuple = tuple()      # (:1195)
  opts_to_apply: tuple|None = None   # (:1196)
  estimates: Estimates|None = None   # (:1197)
  beam: int = 0                      # (:1198)
  @property
  def function_name(self)            # (:1199-1200, to_function_name of name)
```

Rides on the SINK arg through `apply_opts` → `get_optimized_ast` (postrange.py:52-63: sets name/applied_opts/dont_use_locals/tag=1) → `to_program`. `Estimates` (renderer/__init__.py:11-31: `ops` flops, `lds` load bytes, `mem` bytes) computed in `do_estimates` (codegen/__init__.py:426-428) and used by beam search to filter 1000× compute outliers (search.py:151-153). Renderer metadata: `ProgramInfo` (uop/ops.py:1202-1217: name, global_size, local_size, vars, globals, outs, ins, target).

## Git archaeology (refactor history)

- `870dc8c35` 2024-07-12 "s/Linearizer/Lowerer" — linearizer.py renamed to lowerer.py.
- `92678e59e` 2025-06-20 "move kernel to opt (#10899)" — `codegen/kernel.py` (class Kernel) deleted from codegen/, moved to opt/.
- `82be8abfd` 2025-08-07 "move opt under codegen (#11569)" — opt/ package created.
- `cb5295168` 2025-08-27 "postrange boilerplate work (#11881)" — Scheduler/Opt/OptOps/OptOps-based pipeline established.
- `2653147cb` 2025-10-08 "delete the lowerer (#12526)" — lowerer.py deleted entirely (opt + UOp graph took over).
- `744af193f` 2025-12-19 "remove ScheduleItem and merge it with ExecItem (#13759)" — ScheduleItem removed.
- `1ae6528bb` 2026-04-15 "move schedule into schedule (#15736)" — schedule.py → schedule/ package (memory.py born here).
- `0a8e61d0c` 2026-06-23 "switch to the new memory coalescer [pr] (#16716)" — late/coalesce.py.
- `e72ecd101` 2026-06-25 "split decomp into files (#16745)" — decomp.py → decomp/{op,transcendental,dtype}.py.
- Beam search: never deleted; lives in opt/search.py since the move.

## Gotchas & debugging knobs

- `NOOPT=1` skips both beam and heuristics (postrange.py:351); `BEAM=N` (helpers.py:231, realize.py:269) enables beam with width N; `NOLOCALS=1`, `USE_TC/TC_SELECT/TC_OPT`, `TRANSCENDENTAL` (0/1: native op only / 2: force decomp), `IMAGE=1`, `DISABLE_FAST_IDIV=1`, `EMULATED_DTYPES`, `ALLOW_TF32`, `MV/MV_BLOCKSIZE/MV_THREADS_PER_ROW/MV_ROWS_PER_THREAD`, `DMC=1` (disable coalescing), `NO_MEMORY_PLANNER=1`, `BEAM_PADTO`, `BEAM_UOPS_MAX`, `BEAM_TIMEOUT_SEC`, `BEAM_ESTIMATE`, `IGNORE_BEAM_CACHE`.
- DEBUG levels: DEBUG≥2 beam progress/opts, DEBUG≥3 TC axis prints + applied_opts, DEBUG≥4 upcast choices + asm, DEBUG≥5 pre-opt pyrender; `DEBUG_LINEARIZE` dumps the linearized order; `BEAM_DEBUG`/`BEAM_DEBUG>1` beam internals.
- `to_program` cache key includes NOOPT/EMULATED_DTYPES/NOLOCALS/USE_TC/IMAGE/DISABLE_FAST_IDIV/TRANSCENDENTAL/ALLOW_TF32/DEFAULT_FLOAT/DEFAULT_INT (codegen/__init__.py:485-487) — changing envs in the same process without restart can mask stale opts; beam caches into diskcache keyed by ast/amt/device.
- PADTO keeps work amplification ≤4× (postrange.py:193); GROUP checks `ren.shared_max` (postrange.py:152); hand_coded_optimizations silently returns k unchanged if any STAGE present (postrange.py:354) — multiblock kernels get scheduler-forced opts only.
- METAL: upcast/shared-mem "compiler hang" guard postrange.py:147-152; fast_idiv disabled on Metal (op.py:21-23); UNROLL/UPCAST max guards postrange.py:160-163.
- `resolve(expr, False)` used in heuristics so symbolic shapes don't block the common path (heuristic.py:81, 106, 114, 186).
