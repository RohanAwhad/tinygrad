# 08 — End-to-End Execution Trace

Repo: tinygrad @ current working tree (`/Users/rawhad/3_Resources/external_libs/tinygrad`, Aug 2026). Every claim cites `file:line` verified by direct read. All non-source claims additionally verified by running the script on the PYTHON backend (`DEV=PYTHON CACHELEVEL=0 DEBUG=3`; 3 kernels, result `1012.2587`).

Traced program:

```python
from tinygrad import Tensor
x = Tensor.rand(16,16)
y = (x @ x).relu().sum()
print(y.numpy())
```

Observed outcome (verified run): `y.uop` is `Ops.REDUCE` with shape `()`, dtype `dtypes.float`, device `PYTHON`. Schedule = **3 kernels**: `E_2` (RNG counter update, 1 buf), `E_4_32_2` (rand kernel, 3 bufs: seed+counter+x), `r_16_16_16` (matmul+relu+sum fused, 2 bufs: x+y). Note: `x @ x` produces **no GEMM/MATMUL op** — matmul is expand+mul+REDUCE.

---

## Stage-by-stage walkthrough

### 1. Tensor.rand → UOps only, no kernels fired

- `Tensor.rand` is `RandMixin.rand` (`tinygrad/mixin/rand.py:50-68`). Validates float dtype + int shape (:62-65), canonicalizes device (:66), then calls `cls._next_counter(device, ceildiv(prod(shape)*dt.itemsize, 4))` (:67).
- `Tensor._next_counter` (`tinygrad/tensor.py:640-652`): lazily creates `Tensor._device_seeds[device]` = 2×uint32 seed buffer (:643-644) and `Tensor._device_rng_counters[device]` = 2×uint32 counter buffer (:645); computes new counter via `counter[0:1] + (num & 0xffffffff)` etc. (:647-648), calls `counter.assign(new_low.cat(new_high))` (:649) — this **assign creates STORE+AFTER state on the counter buffer**, which later schedules as its own tiny kernel (`E_2`, verified in run).
- `_rand` (`rand.py:39-43`): `random_bits(key, counter, n)` then `_bits_to_rand`.
- `random_bits` (`rand.py:17-29`): `_threefry_random_bits` twice (:25, :28) — builds `THREEFRY` uops via `threefry` (`tinygrad/mixin/elementwise.py:452-453` → `alu(Ops.THREEFRY, seed)`); counter offsets computed with `arange` (`tinygrad/mixin/op.py:165`).
- `_bits_to_rand` (`rand.py:31-37`): bitcast to uint, `rshift(dtype.bitsize-nmant) | float_one_bits`, bitcast to float, `sub(1)`, `reshape(shape)` — all pure tensor-graph uops (BITCAST, SHR, OR, SUB, RESHAPE).
- `.contiguous()` in `_rand` (:43) wraps in `Ops.CONTIGUOUS` (`tinygrad/mixin/elementwise.py:55-62`).
- **UOps produced at graph level**: `THREEFRY`, `SHL`, `OR`, `SHR`, `ADD`, `CMPLT` (from arange/counter logic), `BITCAST`, `RSUB/SUB`, `RESHAPE`, `CONTIGUOUS`, plus `STORE/AFTER` on the counter `BUFFER`. **No kernels fire** — `.numpy()` is what forces realization. The RNG counters/seed live as `Tensor` class attributes; the counter keeps mutating via ASSIGN state each `rand` call.

### 2. `x @ x` → no GEMM op; relu → CMPLT+WHERE; sum → REDUCE

- `__matmul__` (`tinygrad/mixin/op.py:403`) → `matmul` (:388-401) → `dot` (:361-386):
  - `x.reshape(*x.shape[0:-1], 1, x.shape[-1])` (:384) → `Ops.RESHAPE`
  - `w.reshape(...).transpose(-1, axis_w)` (:385) → `Ops.RESHAPE` + `Ops.PERMUTE`
  - `(x*w).sum(-1, dtype=dtype)` (:386) → `Ops.MUL` + `Ops.REDUCE(arg=(ADD, num_axes))`
  - `.cast(...)` (:386) → `Ops.CAST`
- `relu` (`tinygrad/mixin/elementwise.py:669-678`): `(self > 0).where(self, 0)` → `Ops.CMPLT` + `Ops.WHERE`.
- `sum` (`tinygrad/mixin/reduce.py:20-45`): `self.cast(sum_acc_dtype(self.dtype))._reduce(Ops.ADD, axis, keepdim)` then cast back. `_reduce` (:13-18) resolves dims and calls `Tensor._rop` (`tensor.py:681`) → `UOp._rop` (`tinygrad/uop/ops.py:633-642`): removes size-1 axes (:636-638), permutes reduced axes to front (:640), creates **`Ops.REDUCE(src=(permuted,), arg=(Ops.ADD, len(axes)))`** (:641), then reshapes the reduced axes away (:642).
- **Final tensor graph for y** (verified via `transform_to_call` pyrender): `PARAM(counter) → STORE/AFTER` (RNG state), threefry/arange subtree, `RESHAPE(PARAM(x))`, `PERMUTE/RESHAPE/MUL/REDUCE(ADD)` for matmul, `CMPLT/WHERE` for relu, `REDUCE(ADD)` for sum, `RESHAPE→()`. No kernels yet — everything is the immutable UOp DAG.
- REDUCE becomes contraction-style loop structure **later** in rangeify (stage 5), not here. WMMA/TC only appears if the codegen optimizer applies the TC opt (stage 7); on PYTHON the reduce is GROUPTOP-ed (verified: `r_16_16_16` with `Opt(OptOps.GROUPTOP, axis=1, arg=16)`).

### 3. `.numpy()` → realize → transform_to_call → create_linear_with_vars

- `Tensor.numpy` (`tinygrad/tensor.py:517-531`): asserts int shape (:527); calls `self._buffer().numpy().reshape(self.shape)` (:531).
- `_buffer` (:465-472): `self.contiguous()` (adds `Ops.CONTIGUOUS` here, `elementwise.py:62`), `x.realize().uop.buffer` — realization happens via `Tensor.realize` (`tensor.py:417-423`):
  ```python
  to_realize = [x for x in (self,)+lst if not x.uop.is_virtual and not x.uop.has_buffer_identity()]   # :420
  run_linear(*Tensor.linear_with_vars(*to_realize), update_stats=...)                                     # :422
  ```
  `is_realized`/`has_buffer_identity` (`uop/ops.py:959-970`): skips tensors whose base buffer is already allocated — this is the cheap "already computed" short-circuit for repeat `.numpy()` calls on the same Tensor.
- `linear_with_vars` (`tensor.py:402-409`): rejects weak dtypes (:405-406); `transform_to_call(UOp.sink(*tensor_uops))` (:407) → `(CALL, buffer_map)`; `_apply_map_to_tensors` (:408, def :246-260) substitutes each in-scope tensor's uop with the mapped realized buffer view; then `create_linear_with_vars(big_sink)` (:409).
- `transform_to_call` (`tensor.py:221-241`) — full read:
  - `AllocCtx` (:19-26) holds `uop_list` (tag numbering), `buffer_map`, `bases`, `assigns`, `replacements`, `views`.
  - `ctx.bases` = every uop whose `base` is non-virtual, has no buffer identity, not AFTER, non-ALU (:226-227).
  - Pass 1 `add_tags` (:45-52, bottom-up, :231): tags COPY/CONTIGUOUS/AFTER/base uops with indices.
  - Pass 2 `pm_early_transform_tensor_graph` (:145-176, :234): replaces CONTIGUOUS with `empty_like().after(store)` (`replace_contig_with_store_after` :54-62); folds contiguous movement over buffers into SHRINK views (`_make_buffer_view` :69-74); normalizes AFTER+STORE; precompiled FUNCTION→CALL (:109-142).
  - Pass 3 `pm_finalize_call` (:205-208, :237): `finalize_after` (:178-195) records untagged AFTERs into `ctx.assigns`, maps tagged originals to stripped buffers.
  - Pass 4 (:238): `UOp.sink(*ctx.assigns)` rewritten by `pm_replace_buf` (:210-219) — every BUFFER/SHRINK/BITCAST-of-BUFFER becomes **`UOp.param(slot, ...)`** (`replace_input_buffer` :197-201); result wrapped in `.call(*ctx.replacements)` → **`Ops.CALL(src=(SINK, param0..paramN), arg=CallInfo)`**. Verified output: `CALL` with 4 buffer args — counter (uint (2,)), seed (uint (2,)), x (float (256,)), y (float (1,)); body is an `Ops.SINK` of AFTER/STORE/REDUCE... uops.
- `create_linear_with_vars` (`tinygrad/schedule/__init__.py:174-203`) — full read:
  1. `graph_rewrite(big_sink, pm_schedule, enter_calls=True)` (:177): `pm_schedule` (:137-139) matches `Ops.SINK` → `lower_sink_to_linear` (:113-135): if `function.arg` is already `KernelInfo` return None (pre-scheduled); else cache check `schedule_cache[function.key]` (:116-121, in-memory dict :111; key = sha256 structural hash `UOp.key`, `ops.py:268-270`); miss → `create_schedule(get_kernel_graph(function))` (:120) — the whole fusion pipeline of stages 4-6; `SPEC` runs `type_verify(function, spec_tensor)` (:118).
  2. `pm_resolve_linear_call` (:180): `resolve_linear_call` (:101-104) rewrites the LINEAR in-place — buffer PARAMs (slot≥0) become the call's arg uops (`pm_post_sched_cache` :93-99, walk=True), fresh `BUFFER` uops created for intermediates (`create_new_buffer` :89-91), bound scalar Variables substituted (:103).
  3. `pm_copy_from_store` (:183, :158-172): cross-device copy kernels → `Ops.COPY` calls (SDMA); also `assert_all_same_devices` (:141-143).
  4. var_vals collection (:185-195): BIND uops on big_sink → `{var_name: int}` for launch dims.
  5. **JIT capture hook** (:197-200): if `capturing` non-empty, `capturing[0].add_linear(linear, var_vals)` and return empty LINEAR — see stage 11.
  6. `memory_plan_rewrite(linear, held_bufs)` (:202-203) — see stage 6.
- Output: `(UOp(Ops.LINEAR, src=(CALL, CALL, ...)), var_vals)`.

### 4. create_schedule: RAW/WAR DAG + Kahn topological order

`create_schedule` (`tinygrad/schedule/__init__.py:29-80`) — cited in full:

- Input `sched_sink` = kernel-graph output of `get_kernel_graph` (stage 6), a SINK whose srcs are AFTER chains over STORE/END/CALL kernels.
- `_unwrap_src` (:10-12) walks through movement/CAST wrappers to find the buffer state; a buffer state is `AFTER | BUFFER | PARAM` (MSELECT/MSTACK join per-device states, BIND ignored) — `_states` (:15-20).
- `_split_after` (:22-27) partitions an AFTER's `src[1:]` into `kernels` (CALL/END), `deps` (AFTER), and asserts the rest are STOREs.
- Walk `sched_sink.toposort(gate_kernel_sink)` (:36; `gate_kernel_sink` at `uop/ops.py:1748-1751` stops descent into LINEAR/SINK-with-KernelInfo):
  - `writes: dict[buf_uop, list[(AFTER, prev_state, new_kernels)]]` (:34, :41).
  - **RAW deps** (:48-53): for every read state and after-dep state that is an AFTER, the kernels that produced it (`_split_after(st)[0]`) are `children` of the reader kernel — `children.setdefault(t, []).append(k); in_degree[k] += 1`.
  - **WAR deps** (:56-62): a kernel `k` that read state `S` must precede any later write that *supersedes* `S` (an AFTER supersedes only its immediate prior state; `prev_state is not s` skip): `children[k].append(t); in_degree[t] += 1` unless `t in k.backward_slice`.
- Kahn's algorithm (:64-79): `queue = deque(k for k,v in in_degree.items() if v == 0)` (:65); pop left, `LINEAR` child splices its srcs (:69-70), `END` unwraps to its CALL (:72), buf args unwrapped to `_unwrap_src(s).buf_uop` (:74), append `k.src[0].call(*buf_uops)` (:75); decrement children in-degrees (:76-78); any nonzero remaining in-degree → `RuntimeError("cycle detected in assign graph")` (:79).
- **Ordering guarantee**: any topo order consistent with RAW (producer before consumer) and WAR (reader before superseding writer) edges; ties broken by FIFO queue order = insertion order = `toposort` dict order, which is deterministic because `toposort` is insertion-ordered DFS (`ops.py:299-311`) and Ops enum declaration order drives traversal (`tinygrad/uop/__init__.py:12`).
- Output: `UOp(Ops.LINEAR, src=tuple(linearized))` (:80). Verified: LINEAR with 3 CALLs.

### 5. rangeify: loop structure construction

`run_rangeify` (`tinygrad/schedule/indexing.py:187-323`), called from `get_kernel_graph` (`rangeify.py:584`):

- `IndexingContext` (:10-23): `realize_map` (uop → list of realized axis indices), `range_map` (uop → `(input_rngs, output_rngs)`), `buf_cache`, and `range_idx` counter; `new_range` (:20-23) makes `UOp.range(s, id, AxisType.WEAK)` (a size-1 axis becomes `CONST(0)`).
- Pass 1 — **decide what must realize** (`pm_generate_realize_map`, :47-56, run :193): `CONTIGUOUS` and `STORE` always realize (:51); MSELECT/MSTACK realize their srcs (:53); STORE with self-access (WAR hazard) realizes its src (:55).
- Pass 2 — consumer map (:196-201): for each node, which consumers use each data src (`data_srcs` :71-74).
- Pass 3 — **explicit rangeify** (:204-316), reversed toposort:
  - `ending_ranges[x]` = sum of consumers' ending ranges (:215); broadcast-consumers contribute their broadcast axes (:217-219); REDUCE absorbs broadcast-ending ranges into its own end (:221).
  - Output ranges: **new** if realized (:229-236, `realize_map[x] = list(range(len(shape)))`); **inherited** if single consumer (:240-242); **merged** if 2+ consumers (:243-267) — same idx ranges → OR of valids, else new range per axis and partial realize (`_realize_axis`, :262-267).
  - Ended-range realization for elementwise/REDUCE (:269-280) — this is the PCONTIG/reduce fusion barrier.
  - Input ranges: movement ops get swizzled indexes via `apply_movement_op` (:168-185, cached; RESHAPE does div/mod index decomposition :153-165); STACK strips leading select range (:296); **REDUCE creates fresh `AxisType.REDUCE` ranges for the reduced axes** (:303-304) — this is where the matmul's K-dim becomes a reduction loop.
  - `range_map[x] = (rngs, out_rngs)` (:316).
- Pass 4 — apply (`pm_apply_rangeify`, :134-145, run :319-320): `REDUCE(op,axis)` → ranged REDUCE (:136); `PAD` → WHERE with validity (:138); `STACK` → WHERE select on leading range (:140); everything else → `create_bufferize_and_index_based_on_ranges` (:142, :103-105) which rewrites srcs to `bufferize(...ranges...).index(...)` and inserts `Ops.STAGE` for realized srcs (:76-101: GLOBAL STAGE if fully realized, LOCAL STAGE for partial); movement ops deleted (:144).
- Net effect on our graph: the matmul+relu+sum chain becomes one kernel region iterated by `RANGE(g0=1?…)` + `RANGE(REDUCE=16)` etc.; the rand subtree becomes its own realized STAGE; the counter AFTER is realized (STORE). Verified kernel structure: `E_4_32_2` (rand: ranges `4` WEAK, `32` LOCAL, `2` upcast) and `r_16_16_16` (three 16-ranges: output axes + GROUP_REDUCE'd reduction).

### 6. Kernel split / bufferization + memory planner

`get_kernel_graph` (`tinygrad/schedule/rangeify.py:575-604`) — the pre-schedule fusion pipeline:

1. `multi_pm` (:577) — multi-device lowering.
2. `pm_mops + earliest_rewrites` (:579, bottom-up): inline FUNCTION bodies (`resolve_function` :96-113), TUPLE/GETTUPLE folding, ALLREDUCE→kernels (`create_allreduce_function`, allreduce.py), `split_reduceop` (:71-93, splits big reduces into 2 kernels when `SPLIT_REDUCEOP`), copy materialization rules (:148-156), store-hazard fix (:166), store dedup (:168-172), size-0 (:180-186).
3. `pm_copy_to_store` (:581, :556-573): COPY → store into a fresh BUFFER.
4. `run_rangeify` (:584) — stage 5.
5. `symbolic + pm_fold_cast_const + pm_reduce_simplify + pm_const_buffer_folding + pm_remove_bufferize + pm_no_indexing_calls` (:586-588): re-fuses bufferized nodes that are cheap (cost model `remove_bufferize` :221-288 — keeps the STAGE if >3 distinct buffer accesses or reduce-touching unless PCONTIG>2), removes const/dead-axis buffers.
6. `pm_limit_bufs` (:589, :351-373): caps kernel buffer count (`DEVICE_MAX_BUFS = {"METAL": 31, "WEBGPU": 8, "CPU": 31}` :350) by inserting bufferize boundaries.
7. `pm_add_buffers + pm_add_param_range_tags` (:596, :436-455): **STAGE → BUFFER + store/end/after** (`bufferize_to_store` :383-414: GLOBAL → `ParamArg(slot)` BUFFER, store through index, `.end(*rngs)`; local addrspace handled too).
8. `split_kernels` (:597, :552-554): each top-level `STORE`/`END` with no open non-DEVICE ranges becomes a kernel — `split_store` (:541-550) runs `to_define_global` (:501-523) which renames buffers to fresh PARAM slots (`debuf` :468-476), renumbers ranges (:521-522), unwraps BIND/AFTER, then wraps the body: `ret.sink(arg=KernelInfo(opts_to_apply=lctx.opts)).call(*lctx.map.values(), *lctx.vars.keys())` (:550). **This is where SINK/CALL kernel boundaries are decided**: every top-level STORE (each distinct output buffer region) = one kernel; everything reachable from that STORE that isn't itself realized is fused into it.
9. SPEC validation `spec_kernel_graph` (:600-603).

**Memory planner** `memory_plan_rewrite` (`tinygrad/schedule/memory.py:20-62`), last step of `create_linear_with_vars` (:203):

- Collect plannable internal BUFFERs (`_collect_bufs` :7-10; `_can_plan` :12-16 excludes DISK/TINYFS/CL/WEBGPU and held bufs).
- First/last appearance over the linearized kernel list (:25-33); copy buffers get a separate lane `(device, 1)` vs compute `(device, 0)` (:37) to avoid copy↔compute dep chains; copies hold an extra kernel (`buf_hold` :38).
- Suballocation: sorted open/close events; per-lane `TLSFAllocator` (`runtime/support/memory.py`, block size 256, lv2_cnt=32) assigns offsets (:41-52).
- **Result is graph substitution** (:56-57): each internal buffer becomes `arena[offset:offset+nbytes].bitcast(dtype)` — a SHRINK view into a shared per-(device,lane) `int8` arena BUFFER. Offsets/aliasing are thus expressed as SHRINK/BITCAST in the UOp graph, not as codegen metadata.

### 7. Codegen: to_program + full_rewrite_to_sink

`to_program` (`tinygrad/codegen/__init__.py:483-488`): in-memory cache keyed `(ast.key, type(renderer), renderer.target, NOOPT, EMULATED_DTYPES, NOLOCALS, USE_TC, IMAGE, DISABLE_FAST_IDIV, TRANSCENDENTAL, ALLOW_TF32, DEFAULT_FLOAT, DEFAULT_INT)`; miss → `do_to_program` (:454-481) → `full_rewrite_to_sink(ast, renderer, optimize=ast.tag is None)` (:470) → `ProgramInfo.from_sink(full_sink, target)` (:471) → ISA-only pre_isel/isel (:473-475) → `UOp(Ops.PROGRAM, src=(full_sink,), arg=prog_info)` (:476) → `graph_rewrite(prg, pm_to_program, ...)` (:479).

**`full_rewrite_to_sink`** (`codegen/__init__.py:284-390`) — exact stage list (verified in order):

| # | stage | file:line | effect on graph |
|---|-------|-----------|-----------------|
| 0 | spec_tensor check | :287 | validates input SINK is a tensor-graph |
| 1 | `multi_pm` | :290 | resolve in-kernel shards/fragments |
| 2 | `pm_mops` (early movement) | :293 | movement-op-on-INDEX flattening; movement pushed past AFTER |
| 3 | `pm_load_collapse` | :298 | closed-form collapse of tensor-indexing reduces (`codegen/simplify.py:155`) |
| 4 | `pm_split_ranges + pm_flatten_range` | :301 | split `r%c`-mod ranges; flatten REDUCE/END range srcs |
| 5 | `sym + pm_fold_cast_const + pm_flatten_range` (initial symbolic) | :304 | arithmetic simplification — prerequisite for range simps |
| 6 | `pm_flatten_range + pm_simplify_ranges` | :307 | merge adjacent same-type ranges, shrink gated ranges |
| 7 | **`apply_opts`** | :310 | `codegen/opt/postrange.py:339-356`: `convert_loop_to_global`, then `opts_to_apply` > beam_search (`opt/search.py:115`) > `hand_coded_optimizations` (`opt/heuristic.py:8`); rewrites RANGEs (UPCAST/UNROLL/LOCAL/GROUP/GROUPTOP/THREAD/TC), sets `KernelInfo(name=..., applied_opts=...)` (`get_optimized_ast` :52-63: `r_`/`E_` names from reduce-vs-elementwise + axis letters + opt colors) |
| 8 | `sym + pm_move_where_on_load + pm_flatten_range + pm_reduce_unparented` | :314 | post-opt simplification; unparented reduces collapsed |
| 9 | **`expander2`** | :317 | expand UPCAST/UNROLL RANGEs to CONST vector tuples (`__init__.py:84-90`), REDUCE → permute+reduce, WMMA expand — makes opt axes constant *vectors* in the graph |
| 10 | `mop_cleanup + pm_reduce_local` | :320 | REDUCE → accumulator REG buffer + init/store/end (`reduce_ranges_to_acc` :210-220), GROUP_REDUCE → LOCAL buffer + second reduce (`fix_group_for_reduce` :170-184), END merging (`merge_reduce_ends` :190-208) |
| 11 | `pm_add_local_buffers` | :323 | remaining STAGE → LOCAL placeholder buffer + store/end (:243-249) |
| 12 | **`pm_add_gpudims`** | :326 | `codegen/gpudims.py:41-88`: GLOBAL/THREAD → `gidx`, WARP/LOCAL/GROUP_REDUCE → `lidx` SPECIALs (packed ≤3 dims), `core_id` var on CPU |
| 13 | `symbolic_simple + pm_expand_broadcast + pm_add_loads` | :330 | broadcast shape fixes; insert LOADs where buffers feed ALU (`maybe_load` :236-241) |
| 14 | **`symbolic_simple + devectorizer2 + indexing_simplify`** | :333 | unpack vector ops to per-element scalars (`do_devectorize` :123-131, stacked INDEX → many INDEX :156-157) |
| 15 | `sym` (early symbolic) | :336 | enables coalescing to see consecutive offsets |
| 16 | **`memory_coalescing`** | :339 | `codegen/late/coalesce.py:103-168`: group LOAD/STORE by (op, buffer, root_src, valid); consecutive `base+const` offsets of length ≤ max vector → one `SHRINK(buf, off, len)` vector load/store (float4) |
| 17 | `symbolic_simple + ew_devectorizer + pm_simplify_add_image` | :340-341 | re-devectorize after coalescing; IMAGE SHRINK → 2D image index |
| 18 | `sym + indexing_simplify` (extra symbolic) | :345 | simplify while still weakint |
| 19 | `symbolic_simple + pm_fold_cast_const + pm_lower_index_dtype + indexing_simplify` | :349 | index dtype lowered to concrete int (`uop/weak.py:70-78`) — no weak dtypes reach the renderer |
| 20 | `symbolic` (final symbolic) | :352 | |
| 21 | `pm_cast_float_alu` | :354 | float operands made explicit before decomps (:253-256) |
| 22 | early decomps `pm_decomp` | :360-361 | floordiv/mod → CDIV/CMOD+fixups, pow2 %, THREEFRY→threefry2x32, MAX→CMPLT+WHERE (`codegen/decomp/op.py:76-86`) — only for ops the renderer lacks (`ren.code_for_op`) |
| 23 | `pm_dtype_decomps + pm_commit_weak` | :364 | int64→2×int32, fp8/half emulation (`codegen/decomp/dtype.py:137-205`); commit weak consts |
| 24 | late decomps | :365-368 | `get_late_rewrite_patterns` (fast_idiv magic-multiply — **disabled on Metal**, `op.py:23`; MULACC fusion) + `get_transcendental_patterns` (software exp2/log2/sin, `transcendental.py:268-277`) |
| 25 | `pm_move_gates_from_index` | :369 | gates moved off INDEX onto LOAD/STORE (`late/gater.py:9-29`) |
| 26 | `pm_commit_weak + pm_cast_weak + pm_decomp + extra_matcher + pm_split_ends` + `pm_remove_invalid` | :372-374 | final commit; renderer-specific extra matcher; ENDs split per nesting |
| 27 | `pm_implicit_barriers` | :377 | auto `barrier()` for LOCAL RAW (`add_raw_barrier` :260-266) / loop WAR (`add_war_barrier` :268-277) |
| 28 | `pm_add_control_flow` | :380 | RANGE gets backedge src (CFG for `for` loops) via `CFGContext` (`late/linearizer.py:83-85`) |
| 29 | `pm_number_params` | :383-384 | unnumbered PARAMs get slots (after existing slots) |

Then `ProgramInfo.from_sink` (`uop/ops.py:1229-1249`): scans the sink — ALU PARAMs → `vars`, buffer PARAMs → `globals` slots, STORE/LOAD over INDEX → `outs`/`ins` slots, SPECIAL `g`/`l`/`i` sizes → `global_size`/`local_size`, `core_id` → global_size[0]; `launch_dims(var_vals)` (:1219-1222) uses `sym_infer` (compiles symbolics to python, `ops.py:1100-1114`). Then `pm_to_program` state machine (`__init__.py:446-452`) — the PROGRAM's src tuple grows and each rule fires in order: `(SINK,)` → `do_linearize` (:412-424: priority toposort `linearize` (`late/linearizer.py:8`), gated-STORE→IF/ENDIF, ISA-only regalloc) appends `Ops.LINEAR`; `(SINK, LINEAR)` → `do_estimates` (:426-428, `Estimates.from_uops` `renderer/__init__.py:21-57`); `(_, LINEAR)` → `do_render` (:436-438) appends `Ops.SOURCE` (string); `(_, LINEAR, SOURCE)` → `do_compile` (:440-444) appends `Ops.BINARY` (lib bytes) via `ctx.compiler.compile_cached`.

### 8. Rendering: source string, names, dtypes

- `Renderer.render(uops) -> str`; cstyle base is `CStyleLanguage._render` (`tinygrad/renderer/cstyle.py:200-247`):
  - Buffer PARAMs named `data{slot}_{shape...}` (:221-224); SPECIAL → `gidx/lidx` (:228); RANGE → `{axis_letter}idx{r}` (:229); everything else SSA-named by op prefix (`val` for LOAD, `alu`, `const`, `bidx` for INDEX, `wmma`, `cast` — :231-233); single-use ALUs inline into their consumer, else emit `{type} {name} = {expr};` (:239-247).
  - `render_kernel` (:149-161): `void {function_name}({buftypes}...) {` with dtype via `_render_dtype` (:176-186: GLOBAL → `{buffer_prefix}{type}*`, LOCAL → `{smem_prefix}{type} {name}[{max_numel}]`, vectors `float4` when `max_numel()>1`), launch_bounds from local SPECIALs (:156-158).
  - `function_name`: `KernelInfo.function_name` / `ProgramInfo.function_name` = `to_function_name(name)` (`helpers.py:153` — ASCII alnum + `_` kept, everything else percent-encoded as 2-hex-digits, so `E_4_32_2` stays, colored names render to plain). Verified run names: `E_2`, `E_4_32_2`, `r_16_16_16` built by `Scheduler.get_optimized_ast` (`postrange.py:52-63`: `"r"` if reduceop else `"E"`, then special uop sizes (g=blue, l=cyan) + range sizes in axis colors; dedup counter `n0`).
- Dtype handling: `_render_dtype` uses `type_map[dtype.scalar()]` (:185-186); weak dtypes never reach here (stage 19 lowers them). The `string_rewrite` = `base_rewrite` (:147) with `code_for_op` lambdas (:137-145) producing C operators (`exp2`, `sqrt`, `? :`, etc.).
- **PYTHON backend**: `PythonRenderer.render` (`runtime/ops_python.py:223`) = `base64.b64encode(pickle.dumps(uops))` — the "source" is a pickled uop list; `PythonCompiler.compile` (:203) = `base64.b64decode` (no-op round trip).
- **METAL backend**: `MetalRenderer` (`renderer/cstyle.py:342`) renders real Metal Shading Language: `buffer_prefix="device "`, `kernel_typedef = "kernel void"`, `code_for_workitem` with `gid/lid`, etc.

### 9. Execution dispatch

`run_linear` (`tinygrad/engine/realize.py:276-280`): `compile_linear(linear, validate=VALIDATE_WITH_CPU, input_uops)` (:278 → :267-272: optional pm_validate, optional BEAM `pm_beam` :242-245, `pm_compile` :247-250 — CALL(SINK)→CALL(PROGRAM) via `to_program(ast, Device[call.device].renderer)`, HCQ2 hook, `pm_optimize_local_size` :252-254), then for each `call` in `linear.src`: `pm_exec.rewrite(call, ctx)` (:280).

`pm_exec` (:256-263) dispatches by body op:
- `CALL(COPY)` → `exec_copy` (:154-165): `dest/src.ensure_allocated()`, then transfer paths: same-device transfer, copy_from_disk, `_as_buffer` + `_copyout`, or `_copyin` (:158-164).
- `CALL(PROGRAM)` → `exec_kernel` (:167-177): `prg_bufs = [bufs[i].ensure_allocated() for i in ast.arg.globals]` (:171), `rt = get_runtime(device, ast, cache=ctx.cache)` (:172), `global_size, local_size = ast.arg.launch_dims(var_vals)` (:173), `rt(*[b.get_buf(device) for b in prg_bufs], global_size=..., local_size=..., vals=ast.arg.vals(var_vals), wait=ctx.wait)` (:175-176).
- `CALL(CUSTOM_FUNCTION …)` → exec_encdec/exec_graph/exec_hcq/exec_validate (:258-262).

`get_runtime` (:111-116): `runtime_cache[(ast.key, device)]` → miss: `Device[device].runtime(ast.to_elf())`; `to_elf` (`ops.py:1184-1188`) builds `TinyELF(src[3].arg /* BINARY bytes */, function_name, target, signature)` where signature = `(name, slot, dtype, shape)` per non-ALU PARAM (the buffer args) + vars (:1186-1187).

**PYTHON path**: `Device["PYTHON"].runtime` → `PythonDevice.runtime` → `PythonProgram(dev, obj)` (`ops_python.py:42-46`): `self.uops = pickle.loads(obj.lib)` — the compiled "binary" *is* the uop list. `__call__` (:47-200): pure-python interpreter over the uop list per global grid cell: `values: dict[UOp, Any]` env, END → jump to loop head (:62-68), IF/ENDIF → exec-mask stack (:69-76), STORE/LOAD on `memoryview`s (:82-89, :130-136), PARAM/BUFFER → `pbufs.pop(0)` cast to `storage_fmt` memoryviews (:92-101), SPECIAL g/l from grid idxs (:102-104), ALU via `exec_alu`/`python_alu` (:194-197, `ops.py:1275-1292`), WMMA via `generic_wmma_helper` with per-device lane layouts (:29-40, :137-193). Returns elapsed time.

**METAL path** (read-only, code-level):
- `MetalProgram.__init__` (`runtime/ops_metal.py:114-128`): `objc.dispatch_data_create(obj.lib)` → `newLibraryWithData_error` → `newFunctionWithName(obj.name)` → `newComputePipelineStateWithDescriptor_options_reflection_error` — the MTLB binary is compiled **once per TinyELF** and the pipeline state cached on the Program object.
- `__call__` (:130-150): local-size assert vs `maxTotalThreadsPerThreadgroup` (:131-134); `commandBuffer` from `mtl_queue` (:137); `computeCommandEncoder` (:138); `setComputePipelineState` (:139); per-buf `setBuffer_offset_atIndex(a.buf, a.offset, i)` (:140); scalar vals via `setBytes_length_atIndex` (:141-142); `dispatchThreadgroups_threadsPerThreadgroup(MTLSize(global), MTLSize(local))` (:143); commit (:146); push onto `mtl_buffers_in_flight` (:147); optional wait → `GPUStartTime/GPUEndTime` timing (:148-150).
- **Compiler**: `MetalCompiler.compile` (:74-103) — calls `MTLCodeGenServiceBuildRequest` (requestType 13, :100) with `-fno-fast-math -std=metalX.X --driver-mode=metal -x metal` (:88-92), MTLB+ENDT blob returned (:102). `CompileError` on failure.
- **Disk binary cache**: `Compiler.compile_cached` (`tinygrad/device.py:306-311`): `cachekey` = `"compile_metal_direct"` (set in `MetalCompiler.__init__` :72); `diskcache_get(cachekey, src)` → table `compile_metal_direct_{VERSION}` (`helpers.py:419`) in sqlite `cache.db` (`helpers.py:393`; `cache_dir` = `~/.cache/tinygrad`; `VERSION = 22`, `helpers.py:395`); **key = the exact source string**; miss → compile → `diskcache_put` (:310). So identical source hits the disk cache without invoking the Metal compiler. (PythonCompiler has no cachekey — `compile` is a base64 decode, nothing to cache.)
- **Allocator**: `MetalAllocator(LRUAllocator)` (:155): `_alloc` → `newBufferWithLength_options(size, MTLResourceStorageModeShared)` (:160); LRU recycle in `LRUAllocator.alloc/free` (`device.py:257-269`, key `(size, BufferSpec)`, `free_cache` on OOM :260-262). copyin/copyout (`ops_metal.py:186-191`): `dev.synchronize()` then memoryview slice copy into/out of the shared MTLBuffer (`_as_buffer` :189 = `to_mv(contents)`, works because StorageModeShared).
- `.numpy()` on METAL: `Buffer.numpy` (`device.py:202-205`) → `as_memoryview()` (no `_as_buffer`... actually MetalAllocator *has* `_as_buffer`, but default `allow_zero_copy=False`) → allocates a `PYTHON` Buffer and `copy_from(self)` (:200-201, :206-213) → `run_linear(LINEAR(copy_to_device("PYTHON").call(...)))` → `exec_copy` → `src.allocator._copyout(dest_mv, src._buf)` (`realize.py:163`) → `MetalAllocator._copyout` (`ops_metal.py:191`).

### 10. Caching layers on this path (see table below)

All in-memory until process exit; disk only for binaries (and beam results).

### 11. Second-identical-call short-circuit (TinyJit interplay)

- **No TinyJit**: nothing persists beyond the process, but within one process every layer hits: `schedule_cache[function.key]` (stage 3), `to_program_cache` (stage 7), `runtime_cache[(ast.key, device)]` (stage 9), disk binary cache (Metal). Kernels still re-execute (correct, data may have changed). Also if you call `.numpy()` twice on the *same* Tensor, `Tensor.realize` skips it entirely (`tensor.py:420`: `has_buffer_identity()` → already realized) — just `as_memoryview` again.
- **TinyJit** (`tinygrad/engine/jit.py`): first call runs eagerly (cnt==0, :244-249); second call (cnt==1) **captures**: pushes `_TinyJit` onto `capturing` (:255) → inside `create_linear_with_vars`, the `capturing` branch (`schedule/__init__.py:197-200`) intercepts *every* LINEAR and stores it via `add_linear` (:228) instead of executing — return empty LINEAR; then `jit_lower` (:65-75, called :275): input buffers → PARAMs (`UOp.param(i, ...)` :70), `memory_plan_rewrite` (:71), `compile_linear` (:72), optional graph batching (`graph_split_rewrite` :32-59 — on Metal, consecutive PROGRAM calls become `CUSTOM_FUNCTION("graph")` → `MetalGraph`); result stored as `CapturedJit` (:276). Third+ calls (cnt≥2): `CapturedJit.__call__` (:184-188) — input-shape/dtype/name checks (:281-283), optional copy-out of written inputs (:185), then `run_linear(self.linear, var_vals, input_uops=concrete, jit=True)` (:187) — **no re-scheduling, no re-codegen, no re-compile; just runtime dispatch with new buffers** (GraphRunner pre-baked runtimes :99). `free_intermediates` (:190-198) deallocates between runs.

---

## Visual pipeline diagram

```
Tensor.rand(16,16)  x @ x  relu  sum                 (mixin/rand.py:50, mixin/op.py:361, elementwise.py:678, mixin/reduce.py:20)
        │   builds immutable UOp DAG (THREEFRY, RESHAPE/PERMUTE/MUL, REDUCE(ADD), CMPLT/WHERE, CAST, CONTIGUOUS, STORE/AFTER)
        ▼
y.numpy() ──► Tensor.realize (tensor.py:417)
        ▼
linear_with_vars (tensor.py:402) ──► transform_to_call (tensor.py:221)
        │        UOp.sink(*tensors) → CALL(SINK(body), PARAM×4) + buffer_map
        ▼
create_linear_with_vars (schedule/__init__.py:174)
        ├─ pm_schedule → lower_sink_to_linear (:113) ── schedule_cache[function.key]
        │        └─► create_schedule (get_kernel_graph(function))          (:29, :120)
        │                 │
        │                 ▼
        │         get_kernel_graph (schedule/rangeify.py:575)
        │            multi_pm → earliest_rewrites → pm_copy_to_store
        │            → run_rangeify (indexing.py:187)     [loops: RANGE/REDUCE/STAGE/INDEX]
        │            → symbolic+remove_bufferize+limit_bufs
        │            → pm_add_buffers (STAGE→BUFFER+STORE/END)  (:596)
        │            → split_kernels (STORE → SINK(KernelInfo).call(*bufs))  (:597, :541)
        │                 │
        │                 ▼
        │         create_schedule (schedule/__init__.py:29)  [RAW/WAR edges + Kahn] → Ops.LINEAR(CALL×3)
        ▼
        ├─ pm_resolve_linear_call (:180)  [PARAM slots ↔ call args; fresh BUFFERs for intermediates]
        ├─ pm_copy_from_store (:183)      [cross-device → Ops.COPY]
        ├─ var_vals (:185)
        ├─ JIT capture hook (:197) → TinyJit.add_linear (or)
        └─ memory_plan_rewrite (schedule/memory.py:20)  [TLSF suballoc → SHRINK views into arenas]
        ▼
run_linear (engine/realize.py:276)
        ▼
compile_linear (:267) → pm_compile (:247) per CALL:
        to_program (codegen/__init__.py:483) ── to_program_cache[(ast.key, renderer, target, cfg...)]
          └─ full_rewrite_to_sink (:284)  [29 stages: opts, expander, devectorize, coalesce, decomps, CFG]
          └─ ProgramInfo.from_sink (ops.py:1229) [grid, vars, in/out slots]
          └─ pm_to_program (:446): linearize → estimates → render (SOURCE str) → compile (BINARY bytes)
        ▼
pm_exec (realize.py:256)
   ├─ CALL(COPY)    → exec_copy      (:154)  [copyin/copyout/_transfer]
   └─ CALL(PROGRAM) → exec_kernel    (:167)
          get_runtime (:111) ── runtime_cache[(ast.key, device)]
             └─ Device[dev].runtime(ast.to_elf())  (ops.py:1184 → TinyELF)
                  PYTHON: PythonProgram = pickle.loads(b64(lib)) → __call__ = python uop interpreter (ops_python.py:47)
                  METAL : MetalProgram  = newLibraryWithData → pipeline state → dispatchThreadgroups (ops_metal.py:114)
                            compile via MTLCodeGenServiceBuildRequest, disk-cached in cache.db table compile_metal_direct_22
```

---

## Data structures at boundaries

| boundary | produced by | data structure |
|---|---|---|
| tensor graph | mixin ops | `UOp` DAG (op, dtype, src, arg, tag) — RESHAPE/PERMUTE/MUL/REDUCE(ADD,axis)/CMPLT/WHERE/THREEFRY/CONTIGUOUS/AFTER/STORE/BUFFER. Interning/hash-consing by `(op,dtype,src,arg,tag)` (`ops.py:189-217`) |
| callified graph | `transform_to_call` (`tensor.py:238`) | `Ops.CALL(src=(SINK(body), PARAM×4), arg=CallInfo)` + `buffer_map: dict[UOp, UOp]` (verified: counter, seed, x, y) |
| kernel graph | `get_kernel_graph` | SINK containing AFTER/END chains of `Ops.CALL(SINK(arg=KernelInfo(name, axis_types, opts_to_apply)), *buffer_uops)` — RANGE/SPECIAL/STAGE/INDEX/LOAD/STORE/BARRIER inside |
| schedule | `create_schedule` (`__init__.py:80`) | `Ops.LINEAR(src=(CALL, CALL, ...))` — topo-ordered by RAW/WAR Kahn |
| planned schedule | `memory_plan_rewrite` (`memory.py:62`) | same LINEAR but internal BUFFERs substituted by `SHRINK(arena).bitcast(dtype)` views |
| program | `to_program` | `Ops.PROGRAM(src=(SINK, LINEAR, SOURCE, BINARY), arg=ProgramInfo(name, global_size, local_size, vars, globals, outs, ins, target))` — src tuple grows by pattern-matching (`pm_to_program` state machine) |
| binary object | `to_elf` (`ops.py:1184`) | `TinyELF(lib=bytes, name=str, target, signature=((name, slot, dtype, shape), ...))` |
| runtime | `Device[dev].runtime` | PYTHON: `PythonProgram(uops=unpickled list, uop_to_index, loop_ends)`; METAL: `MetalProgram(library, fxn, pipeline_state)` |
| buffers | `UOp.buffer` (`ops.py:927-957`) / `resolve_params` | device `Buffer` objects (or `MultiBuffer`), wrapped `MetalBuffer(MTLBuffer,size,offset)` on Metal; views are `Buffer(base=..., offset=...)` |

---

## Caching summary table

| cache | location | key | hit condition |
|---|---|---|---|
| `schedule_cache` (in-mem) | `schedule/__init__.py:111-135` | `function.key` = sha256 of uop graph (`ops.py:268-270`) | identical SINK graph + `SCACHE` |
| `to_program_cache` (in-mem) | `codegen/__init__.py:483-488` | `(ast.key, type(renderer), renderer.target, NOOPT, EMULATED_DTYPES, NOLOCALS, USE_TC, IMAGE, DISABLE_FAST_IDIV, TRANSCENDENTAL, ALLOW_TF32, DEFAULT_FLOAT, DEFAULT_INT)` | same kernel + same renderer + same env config |
| `runtime_cache` (in-mem) | `engine/realize.py:111-116` | `(ast.key /* PROGRAM uop */, device)` | same compiled program, same device |
| disk binary cache | `device.py:306-311` → `helpers.py:414-440` | sqlite `cache.db` (`~/.cache/tinygrad/cache.db`, `VERSION=22`), table `{cachekey}_22` (Metal: `compile_metal_direct_22`), key = **source string** | same source string + compiler has cachekey (Metal/clang; PythonCompiler has none) + `CACHELEVEL≥1` |
| BEAM disk cache | `codegen/opt/search.py:118,185` | table `beam_search_22`, key dict incl. kernel key | BEAM≥1 reruns |
| `local_size_cache` (in-mem) | `realize.py:83-107` | `prg.key` | AUTO local-size tuning rerun |
| `graph_cache` (weakref) | `realize.py:118-123` | `ast` (CUSTOM_FUNCTION "graph") object identity | JIT Metal graph reruns |
| LRU allocator | `device.py:249-269` | `(size, BufferSpec)` | freed buffer re-requested at same size+options |
| `CapturedJit.linear` | `jit.py:170` | — | TinyJit 3rd+ call: whole compile path skipped, only runtimes dispatched |

---

## Gotchas

- **There is no GEMM/MATMUL op** — `x @ x` is `RESHAPE/PERMUTE + MUL + REDUCE(ADD)` (`mixin/op.py:384-386`). WMMA/tensor cores only appear if codegen opts apply TC (e.g. Metal tensor_cores).
- **`Tensor.rand` mutates global state**: `_next_counter` does a real `assign` (`tensor.py:649`) → the counter update is *its own kernel* (`E_2` in the run) and it prevents schedule-cache hits across different random draws; seeds/counters are tensors on the device, so rand itself is fully lazy (no numpy RNG).
- **No kernel fires until `.numpy()`/`.realize()`/`.tolist()`/`.item()`** — everything before is UOp graph construction; `Tensor._apply_uop` (`tensor.py:332-341`) is allocation-free (interned uops).
- **What forces realize (kernel boundaries)**: CONTIGUOUS and STORE (`indexing.py:51`), MSELECT/MSTACK srcs (:53), WAR self-access stores (:55), multi-consumer incompatible ranges (:243-267), ended-range elementwise/REDUCE (:269-280), `pm_limit_bufs` METAL=31 bufs (`rangeify.py:350-354`), custom kernel CALL inputs (`indexing.py:40-45`), copies (`pm_copy_to_store`).
- **relu fuses for free** — `(x>0).where(x,0)` is CMPLT+WHERE elementwise, fused into the matmul+sum kernel (verified: one `r_16_16_16` kernel does matmul+relu+sum).
- **Memory planning is graph substitution** (SHRINK into int8 arenas), so buffer offsets/aliasing are visible in the UOp graph — `Buffer.offset`/`view` follows from SHRINK args, not from an allocator plan at exec time.
- **The PROGRAM src-tuple is a state machine** — `pm_to_program` (:446-452) fires on (SINK) → (SINK,LINEAR) → (_,LINEAR) → (_,LINEAR,SOURCE); the BINARY arg is `src[3]`, which `to_elf` hardcodes (`ops.py:1188`).
- **PYTHON backend "source" is base64 pickle of the uop list** (`ops_python.py:223`); the "compiler" is a decode; the runtime is a uop interpreter with per-warp exec-mask stacks.
- **Metal fast_idiv is disabled** (`codegen/decomp/op.py:23`) — magic-number division causes a Metal compiler bug.
- **JIT capture intercepts in the middle of `create_linear_with_vars`** (`schedule/__init__.py:197-200`), so a JIT'd function never runs `run_linear` on the capture pass; `_TinyJit.add_linear` collects linears via the `capturing` global (`realize.py:127`).
- **`__del__` deallocates buffers** (`device.py:190`); LRUAllocator holds freed MTLBuffers for reuse, so "allocated" memory lags actual use.
- Second `.numpy()` on the same tensor short-circuits in `Tensor.realize` via `has_buffer_identity` (`tensor.py:420`) — but on a *recomputed* graph, only scheduling/codegen/compile are cached; kernels still execute.

## Open questions

- `pm_contiguous_view_offset` (`ops.py:1760-1769`) + `_make_buffer_view` interplay: when does a user view become a real offset SHRINK vs a memory-plan offset — only partially traced.
- Exact cost threshold behavior of `remove_bufferize`/PCONTIG under `PCONTIG>2` (partial-contiguous path with LOCAL bufferize) — read but not empirically exercised here (env default PCONTIG).
- Whether `schedule_cache` could be keyed by something cheaper than sha256 of the whole callified SINK (key covers body+params, so a different seed tensor value busts it — noted in `pm_replace_buf` comment `tensor.py:217`).
- Metal `MetalGraph` capture path (graph_split_rewrite → CUSTOM_FUNCTION "graph") was identified but not deeply traced (HCQ/graph runtime out of scope).
- Why `expand_bitcast` (shape-changing bitcast → elementwise ops, `rangeify.py:116-125`) runs in earliest_rewrites — interplay with storage format conversions unverified in this path.
