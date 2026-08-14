# 03 — UOps IR & Scheduler

Repo: tinygrad @ `95ca5081f`. All citations are `file:line`, verified by direct reads.
Big picture: tinygrad no longer has a separate "ScheduleItem" object — the whole scheduling layer is expressed in the same `UOp` graph IR. The output of scheduling is an `Ops.LINEAR` uop containing a topologically ordered list of `Ops.CALL` uops, each wrapping a kernel body (`Ops.SINK`) plus its buffer arguments.

## UOp model (fields, semantics, immutability/hashing)

`UOp` is a slotted dataclass with **5 fields** (`tinygrad/uop/ops.py:240-246`):

```python
@dataclass(eq=False, slots=True)
class UOp(RandMixin, metaclass=UOpMetaClass):
  op: Ops
  dtype: DType = dtypes.void
  src: tuple[UOp, ...] = tuple()
  arg: Any = None
  tag: Any = None
```

- **`op`** — the node type, an `Ops` IntEnum (see table below).
- **`dtype`** — explicit type annotation carried on every node. When the constructor omits it, it is *derived* from `(op, src, arg)` by `dtype_from_uop` (`ops.py:115-187`), a giant match statement encoding dtype production rules (e.g. `WHERE` promotes its branches, `CAST` returns its arg, `CONST` derives weakint/weakfloat from the value type). `SPEC==2` verifies the explicit dtype matches the derived one (`ops.py:197-200`).
- **`src`** — ordered tuple of source uops; DAG edges.
- **`arg`** — op-specific payload: `ParamArg` for BUFFER/PARAM (`ops.py:22-37`), `DType` for CAST/BITCAST, `KernelInfo`/`ProgramInfo`/`CallInfo` dataclasses (`ops.py:1190-1262`), `(op, num_axes)` for REDUCE, etc.
- **`tag`** — free-form annotation used by codegen/optimizer passes (e.g. `rtag()` at `ops.py:261`).

**Interning / hashing / identity:**
- `UOpMetaClass.__call__` interns: a module-level `ucache: dict[tuple, weakref]` keyed by `(op, dtype, src, arg, tag)` — identical constructions return the *same object* (`ops.py:189-217`). `__del__` evicts from the cache (`ops.py:247-250`).
- `eq=False` → Python identity semantics; canonical equality comes free from interning. A structural hash is available as `key`, a sha256 over `(op, dtype, arg)` + child keys (`ops.py:268-270`); used for schedule caching (`schedule/__init__.py:116`).
- Immutability is by convention: `replace()` builds a new uop through the constructor (hitting the cache) and returns `self` if nothing changed (`ops.py:255-260`).
- `metadata` (tuple of `Metadata`) lives in a side `WeakKeyDictionary`, not a field (`ops.py:220-221`); `buffers` is another WeakKeyDictionary mapping BUFFER/view uops to device `Buffer`/`MultiBuffer` objects (`ops.py:220`).

**Shape system:** `_shape` is a `recursive_property` (loop-safe cached property, `ops.py:223-233`) computing `tuple[sint,...]|None` per op (`ops.py:331-469`). Rules: movement ops transform the src shape (RESHAPE checks prod equality, `ops.py:426-429`), broadcastable ops call `_broadcast_shape` (`ops.py:70-78`), many ops are shape-passthrough, and "late" ops (SINK, LINEAR, ...) return None. The public `.shape` raises on shapeless ops (`ops.py:471-474`). Shapes are **symbolic**: `sint = int|UOp` (`ops.py:1773`).

**Key properties:**
- `device` (recursive, `ops.py:852-866`): str, tuple-of-str (multi-device), or None (virtual). `is_virtual = device is None or weak dtype` (`ops.py:867-871`).
- `addrspace` (recursive, `ops.py:872-885`): ALU / GLOBAL / LOCAL / REG.
- `buffer` / `realized` (`ops.py:927-970`): lazily creates a device `Buffer`; contiguous subviews get `buffer.view(...)`.
- `ranges` (recursive, `ops.py:497-515`): the set of loop ranges surrounding a node — the kernel's iteration structure.
- `_min_max` / `vmin` / `vmax` (`ops.py:1039-1098`): interval arithmetic over int ops (used everywhere for symbolic bounds).
- `backward_slice` / `toposort()` (dict-ordered DFS, `ops.py:299-311`): the standard traversal. Note `toposort` returns a dict (insertion-ordered), giving deterministic schedules.

**Method surface** (constructor sugar in `ops.py:555-1188`): `sink`, `maketuple/gettuple`, `group`, `index`/`__getitem__` (slice→SHRINK), `const_like`, `broadcast` (→STACK), `load`/`store`/`end`/`after`/`barrier`, `contract`, `alu`, `const` (static), `range`/`loop`/`special`, `wmma`, `_rop`/`reduce`, `bufferize` (→STAGE), `allreduce`, `shard`/`unshard`/`copy_to_device`/`mselect`/`mstack`, `new_buffer`/`from_buffer`, `placeholder`/`param`/`param_like`, `variable`/`bind`/`unbind`/`variables`, `call`/`custom_kernel`, `cast`/`reshape`/`permute`/`expand`/`pad`/`shrink`/`flip` come from `OpMixin` (`tinygrad/mixin/op.py`, imported `ops.py:236`). `_mop` (`ops.py:791-810`) builds movement ops with their shape args held as STACK uops in `src[1:]` (`marg` at `ops.py:783-789`).

## UOps enum categorized table

81 entries in `Ops` (`tinygrad/uop/__init__.py:13-107`). The file comments say "the order of these Ops controls the order of the toposort" (`__init__.py:12`). `GroupOp` sets (`__init__.py:109-140`) provide the real categorization.

| Category | Ops | Lines |
|---|---|---|
| **Defines/special** | BIND, SPECIAL, BUFFER | `__init__.py:17-23` |
| **Non-op/structural** | NOOP, REWRITE_ERROR, PARAM, FUNCTION, CALL | `__init__.py:28-30` |
| **Renderer boundary** | PROGRAM, LINEAR, SOURCE, BINARY | `__init__.py:33-34` |
| **Ordering/merging** | SINK, AFTER, GROUP | `__init__.py:37-38` |
| **Vector/create** | STACK, TUPLE, GETTUPLE, GETADDR | `__init__.py:41-47` |
| **Memory access** | INDEX, SHRINK, LOAD, STORE | `__init__.py:51-55` |
| **Tensor-core math** | WMMA | `__init__.py:59-60` |
| **Unary math** (GroupOp.Unary) | CAST, BITCAST, EXP2, LOG2, SIN, SQRT, RECIPROCAL, NEG, TRUNC | `__init__.py:62-64`, set `110` |
| **Binary math** (GroupOp.Binary) | ADD, MUL, SHL, SHR, CDIV, MAX, CMOD, CMPLT, CMPNE, CMPEQ, XOR, OR, AND, THREEFRY, SUB, FDIV, POW, FLOORDIV, FLOORMOD | `__init__.py:66-71`, set `111-112` |
| **Ternary** (GroupOp.Ternary) | WHERE, MULACC | `__init__.py:73-74`, set `113` |
| **Control flow** | BARRIER, RANGE, IF, END, ENDIF, WAIT | `__init__.py:78-79` |
| **Const/custom/insn** | CONST, CUSTOM, CUSTOMI, INS | `__init__.py:82,85,88` |
| **Scheduler behavior** | CONTIGUOUS, CONTIGUOUS_BACKWARD, DETACH | `__init__.py:92-93` |
| **Buffer/multi ops** | STAGE, COPY, MSELECT, MSTACK, CUSTOM_FUNCTION | `__init__.py:95-96` |
| **Movement (tensor-graph only)** (GroupOp.Movement) | RESHAPE, PERMUTE, EXPAND, PAD, FLIP, (+SHRINK), UNSHARD | `__init__.py:98-100`, set `123` |
| **Reduce** | REDUCE, ALLREDUCE | `__init__.py:102-103` |
| **Pattern-compiler IR** | PYLITERAL | `__init__.py:106-107` |

Notable `GroupOp` sets: `ALU = Unary|Binary|Ternary` (114), `Broadcastable = Binary|Ternary` (115), `Elementwise = ALU|{CAST,BITCAST}` (118), `Defines={PARAM,BUFFER}` (120), `Irreducible={CONST,SPECIAL,RANGE,PARAM,GETADDR}` (122), `Reduce={ADD,MUL,MAX}` (135), `Comparison` (138). Loop axis kinds are a separate `AxisType` enum (`ops.py:17-20`) with an ordering `axis_to_pos` (`ops.py:44-46`) and render letters/colors (`ops.py:38-42`); `range_start` maps which ops have trailing ranges in `src` (`ops.py:48`).

## Symbolic system

`tinygrad/uop/symbolic.py` — `sint = int|UOp`, `Variable = UOp` (`ops.py:1773-1774`). There is no separate Symbolic class; symbolic ints **are** UOps.

- **Variables**: `UOp.variable(name, vmin, vmax, ...)` creates `Ops.PARAM` with a `ParamArg` carrying `vmin_vmax` and `multiple_of` (`ops.py:975-977`). `UOp.bind(val)` produces `Ops.BIND(PARAM, CONST)` checking the value is in range and divisible by `multiple_of` (`ops.py:982-987`). `unbind`/`unbind_all` recover bindings (`ops.py:988-993`).
- **Bounds**: `_min_max` is a cached interval evaluator for binary ops, WHERE, PARAM, RANGE, CONST, CAST (`ops.py:1043-1098`). `overflows()` uses it (`ops.py:662`).
- **Exact factors**: `const_factor()` (largest known divisor), `divides(v)`, `divide_exact(v)`, `gcd(*uops)`, `pop_const` (`ops.py:1001-1038`) — these power the symbolic div/mod rules.
- **How symbolic flows through the graph**: shape args are packed into STACK uops via `shape_to_shape_arg` (`ops.py:96-101`); `RANGE` takes a symbolic end (`ops.py:623-624`); comparisons/arith on shape ints produce weakint uops. `resolve(x)` forces a bool uop to a python bool when bounds collapse (`ops.py:54-58`); `ssimplify` returns the const value when simplification lands on CONST (`ops.py:526`).
- **The rewrite engine** (this is where "symbolic" actually lives): `symbolic` PatternMatcher (`symbolic.py:219-300`) is the big rule set, built as `symbolic_simple` (self-folding, zero folding, const folding, bool-as-AND/OR, div rules — `symbolic.py:103-182`) `+ commutative` (tuplize-ordering of commutative ops for canonicalization, `symbolic.py:205-210`) `+` phase-2 rules (term combining, where folding, lt folding, cast folding) `+ div_and_mod_symbolic` (`divandmod.py:98-109`). `sym` (`symbolic.py:431-464`) adds ALU/VECTORIZE reordering, where/cast pushes, load/store folding (store-then-load → NOOP at `symbolic.py:441`). Validity logic: `simplify_valid`/`uop_given_valid` simplify index expressions under given bounds by substituting fake variables (`symbolic.py:304-368`).
- **Evaluation**: `sym_infer` **compiles** the uop into a Python function via rendered source + `exec` (`ops.py:1100-1114`), used at launch time to compute grid dims (`ProgramInfo.launch_dims`, `ops.py:1219-1222`).
- **Weak dtypes**: CONSTs are typed `dtypes.weakint`/`weakfloat` by value (`ops.py:176-182`); `tinygrad/uop/weak.py` commits them: `pm_lower_weak` chooses int32 vs long from bounds (`weak.py:6-28`), `pm_commit_weak` commits weak consts when a concrete consumer demands a width (`weak.py:42-58`), `pm_lower_index_dtype` runs in index lowering (`weak.py:70-78`).
- **Invalid sentinel**: `Invalid` is a python sentinel that acts as the *bool lattice bottom* CONST (`ops.py:177-179`, `267`). Gated expressions are `WHERE(cond, val, Invalid)`; `pm_data_invalid` (symbolic.py:69-91) pushes Invalid through ALUs into gates so gated LOAD/STORE fold.

## UPat rewrite system (with real example)

Two layers:

1. **`UPat`** (`ops.py:1305-1410`): a pattern object with `op` (Ops/tuple/set), `match_dtype`, `match_tag`, `arg`, `name` (binding), and `src` patterns. `src` semantics (`ops.py:1321-1335`): a **list** tries all permutations, a **tuple** is one exact sequence, a single `UPat` becomes `itertools.repeat` (any length), and a list-of-tuples is a fork of alternatives. `match(uop, store)` does recursive backtracking binding names→uops (`ops.py:1393-1410`). `early_reject` pre-computes the src ops needed so mismatches skip cheaply. Syntactic sugar overloads `+`, `*`, `//`, `%`, `<<` via `OpMixin`, and `UPat.var/cvar/const/any` factories exist.
2. **`PatternMatcher`** (`ops.py:1443-1467`): holds `(UPat, fxn)` pairs bucketed by root op in `pdict`; `rewrite(uop, ctx)` tries each compiled matcher until one returns non-None. `+` concatenation is cached. The **rewrite driver** is `graph_rewrite` (`ops.py:1731-1734`) with `RewriteContext.unified_rewrite` (`ops.py:1663-1729`): worklist-based, bottom-up applies a pattern matcher to a fixed point (`bpm`), top-down applies once after rebuilding (`pm`); `walk=True` selects the MLIR-style single-pass walk (`ops.py:1637-1661`). `enter_calls` controls descending into CALL/FUNCTION bodies (`ops.py:1692-1693`).

**Compiled matching**: `tinygrad/uop/upat.py` compiles a `UPat` into **Python source code**. `_get_clause` translates the pattern into a mini-IR of `CUSTOM` (format-string predicates), `CUSTOMI` (inline fragments), `STORE` (bind name), `PYLITERAL`, `AND/OR` uops (`upat.py:14-54`); `pm_proc` normalizes AND/OR/store duplication (`upat.py:58-106`); `pm_renderer` + `_final_render` emit e.g. `if uop.op == 8 and len(uop.src) == 2: x=uop.src[0] ... if (_ret:=_fxn(x)) is not None: return _ret` (`upat.py:108-145`); `upat_compile` execs it (`upat.py:161-171`). Fallback: `upat_interpret` (interpreted matching, `ops.py:1421-1434`).

**Real example 1** (`symbolic.py:105-106`):
```python
(UPat.var("x") + 0, lambda x: x),    # x+0 -> x
(UPat.var("x") * 1, lambda x: x),    # x*1 -> x
```
`UPat.var("x") + 0` builds `UPat(ADD, src=(var, cvar(0)))` via operator overloads; on match, `x` is bound to the matched left operand and the lambda returns it (a rewrite that returns a different uop replaces the node).

**Real example 2** (`symbolic.py:441-444`) — store-then-load elimination:
```python
(UPat.store(UPat(Ops.INDEX, name="index"), UPat.load(UPat(Ops.INDEX, name="index"))),
 lambda index: UOp(Ops.NOOP)),
(UPat.store(UPat(Ops.INDEX, name="index"), UPat.var("gate").where(UPat.var("alt"),
                                                                  UPat.load(UPat(Ops.INDEX, name="index")))),
 lambda index, gate, alt: UOp.store(index.src[0].index(index.src[1].valid(gate)), alt)),
```
The second rule shows the classic gated-store pattern: `buf[i] = g ? alt : buf[i]` becomes a gated store `buf[i].valid(g) = alt`.

## create_schedule pipeline (steps, file:line)

Entry points: `Tensor.linear_with_vars` (`tensor.py:402-409`) builds `big_sink = UOp.sink(*tensor_uops)` (after `transform_to_call`), then calls `create_linear_with_vars(big_sink)` (`schedule/__init__.py:174-203`). `Tensor.realize` wraps this with `run_linear` (`tensor.py:417-423`).

`create_linear_with_vars` stages (all `schedule/__init__.py`):

1. **`pm_schedule` / `lower_sink_to_linear`** (`113-139`): matches `Ops.SINK` → calls `create_schedule(get_kernel_graph(function))`. `get_kernel_graph` (`schedule/rangeify.py:575-604`) is the whole *fusion + kernel split* pipeline (below). Result is cached by `function.key` (`115-117`).
2. **`pm_resolve_linear_call`** (`101-109`): matches `CALL(LINEAR)`; `pm_post_sched_cache` (`93-99`) rewrites slot-`PARAM`s to the call's buffer args and creates fresh `BUFFER`s for intermediates; `resolve_linear_call` (`101-104`) substitutes bound Variables.
3. **`pm_copy_from_store`** (`158-172`): cross-device copies become `Ops.COPY` calls (SDMA), copy kernels get range-simplified (`145-156`).
4. **var_vals collection** (`186-195`): BIND uops on the big_sink → `{var_name: int}` for launch.
5. **`memory_plan_rewrite`** (`203`, `memory.py:20-62`).

`create_schedule` (`schedule/__init__.py:29-80`) — builds the kernel dependency DAG from `AFTER` uops:
- Walks `sched_sink.toposort(gate_kernel_sink)` (`36`). Every `AFTER` is split via `_split_after` (`22-27`) into kernels (`CALL`/`END`) and dependencies. Buffer "states" are `AFTER | BUFFER | PARAM`, with MSELECT/MSTACK joining per-device states (`_states`, `15-20`).
- **RAW deps**: a kernel depends on the kernels that produced the states it reads (`48-53`).
- **WAR deps**: a kernel reading state S must run before a later write that supersedes S (`56-62`).
- Kahn's algorithm produces the linearization (`64-79`); a `LINEAR` child splices in its srcs; a cycle raises `RuntimeError` (`79`). Output: `UOp(Ops.LINEAR, src=(CALL, CALL, ...))` (`80`).

`get_kernel_graph` fusion pipeline (`schedule/rangeify.py:575-604`):
1. `multi_pm` — lower multi-device UNSHARD (`577`).
2. `earliest_rewrites` (`579`, `rangeify.py:127-187`): inline FUNCTION bodies, resolve ALLREDUCE into kernels, split big reduces, COPY materialization rules, store dedup/hazard fixes, size-0 handling.
3. `pm_copy_to_store` (`581`).
4. `run_rangeify` (`584`, `schedule/indexing.py:187-323`): the fusion algorithm — decides which uops realize (get their own loop ranges) via consumer/range propagation; movement ops become index arithmetic (`apply_movement_op`, `indexing.py:168-185`); REDUCE gets an AxisType.REDUCE range (`indexing.py:303-304`); `pm_apply_rangeify` (`indexing.py:134-145`) rewrites REDUCE→ranged REDUCE, PAD→WHERE, STACK→WHERE, and introduces `STAGE` (bufferize) + `INDEX` per realized node.
5. Symbolic cleanup + `pm_const_buffer_folding` + `pm_remove_bufferize` (cost-model re-fusion of bufferized nodes, `rangeify.py:221-288`) + `pm_limit_bufs` (`586-589`).
6. `pm_add_buffers` (`596`, `rangeify.py:436-455`): STAGE→`BUFFER` + store/end/after (`bufferize_to_store`, `rangeify.py:383-414`).
7. `split_kernels` (`597`, `rangeify.py:541-554`): each top-level STORE becomes a kernel: `to_define_global` renames buffers to fresh PARAM slots (`debuf`, `rangeify.py:468-476`), renumbers ranges, and wraps the body in `SINK(arg=KernelInfo(...)).call(*bufs)` (`split_store`, `rangeify.py:541-550`).
8. SPEC validation against `spec_kernel_graph` (`600-603`).

## ScheduleItem & memory planning

**ScheduleItem is gone.** `rg ScheduleItem tinygrad/` → 0 hits. Historically (`tinygrad/schedule.py`) it was a dataclass `(ast, bufs, metadata)`; today its role is split: the **kernel body** is the `SINK` uop inside each `CALL` (metadata ≈ `KernelInfo` arg, `ops.py:1190-1200`), the **buffers** are the `CALL`'s `src[1:]` (renamed PARAMs), and the **schedule** is `Ops.LINEAR` of CALLs (which themselves can hold `COPY`, `CUSTOM_FUNCTION`, `PROGRAM` bodies after execution lowering, `realize.py:256-263`).

**Memory planning** (`tinygrad/schedule/memory.py:20-62`), applied at the end of `create_linear_with_vars`:
- Lifetime scan: first/last appearance of each plannable internal buffer across the linearized kernel list (`28-34`). Buffers on DISK/TINYFS/CL/WEBGPU and JIT-held buffers are excluded (`_can_plan`, `12-16`).
- **Lanes**: copy buffers and compute buffers get separate `(device, lane)` lanes to avoid copy↔compute dependency chains (`37-38`).
- **Suballocation**: a `TLSFAllocator` per lane allocates offsets from open/close events sorted by kernel index (`48-52`); block size 256 bytes (`41`).
- Result: each internal BUFFER is *substituted* with a `SHRINK/BITCAST` view into a shared per-lane `int8` arena buffer (`56-57`), i.e. in-place buffer reuse expressed as graph rewriting.

## Multi-tensor & allreduce

**Multi-tensor IR**: a value replicated/sharded over devices is `Ops.UNSHARD(value, *device_ranges)` with `arg=tuple(sharded_axes)`; `UOp.unshard` (`ops.py:671-683`), `sharding` property `(axis, RANGE)` pairs (`ops.py:685-688`). `MSELECT` picks one device's buffer, `MSTACK` concatenates per-device buffers (`ops.py:754-755`). `copy_to_device` inserts `Ops.COPY` (`ops.py:749-753`).

**Lowering**: `multi_pm` (`tinygrad/schedule/multi.py:285-319`) is a PatternMatcher that pushes UNSHARD down through every op type: ALU runs per-shard (`alu_multi`, `83-101`), REDUCE either becomes a full ALLREDUCE (all sharded axes reduced) or stays piecewise (`reduce_multi`, `103-119`), RESHAPE/EXPAND/PAD/PERMUTE/SHRINK/FLIP/STACK/INDEX have per-op sharding rules (`121-218`), STOREs store per-shard sub-views (`250-262`), FUNCTION bodies get rewritten per-shard (`rewrite_into_function`, `268-278`). `replace_allreduce` (`28-41`) handles COPY broadcast (MSTACK of copies) and MSELECT/MSSTACK simplifications. The first run of `multi_pm` happens inside `get_kernel_graph` (`rangeify.py:577`).

**Allreduce** (`tinygrad/schedule/allreduce.py`): `handle_allreduce` (`6-58`) lowers `ALLREDUCE` to device-level ops: naive copy+alu for ≤2 devices or small tensors, **ring** reduce-scatter/allgather or **all2all** above `RING_ALLREDUCE_THRESHOLD=256_000` elements with >2 devices (`14-15`). `create_allreduce_function` (`60-65`) turns the lowered graph into a precompiled callable kernel (FUNCTION with precompile=True) — invoked from `earliest_rewrites` (`rangeify.py:135`).

## Other uop module purposes (one paragraph each)

- **`movement.py`** (`tinygrad/uop/movement.py:5-26`): `mop_cleanup` — canonicalization of movement ops only: merges adjacent/no-op RESHAPEs and PERMUTEs, folds const-INDEX-into-STACK and INDEX-of-INDEX. Appended to `symbolic_simple` (`symbolic.py:182`) and run early in `get_kernel_graph` (`rangeify.py:127`).
- **`divandmod.py`** (`tinygrad/uop/divandmod.py:98-109` + `fold_divmod_general` `8-96`): the modern replacement for the old `sympy`-based symbolic; cached `@functools.cache` rules that rewrite `//`/`%` index arithmetic (nested divs, remove_nested_mod, congruence folding, gcd factoring, factor-remainder) to keep loop arithmetic cheap. Note: div/mod canonicalization was moved from UOp methods to this PatternMatcher.
- **`weak.py`**: lowering of `dtypes.weakint`/`weakfloat` to concrete widths: `pm_lower_weak` selects int32-vs-long by bounds / default_float (`weak.py:6-28`), `pm_commit_weak` commits weak consts at consumer demand (`42-58`), `pm_lower_index_dtype` runs in index lowering so no weak dtype reaches the renderer (`70-78`).
- **`validate.py`**: Z3-based out-of-bounds index validation. `z3_renderer` translates int/bool UOp subgraphs into z3 expressions (`validate.py:35-59`), `uops_to_z3` (`61-75`) builds bounded variables from PARAM/RANGE/LOAD, `validate_index_with_z3` (`77-88`) checks `0 <= idx < size` is unsat-valid under the gate; wired from `spec.py:validate_index` (`spec.py:10-33`).
- **`spec.py`**: structural type-checking of the IR as PatternMatchers that must return `True`: `spec_tensor` (tensor-graph ops, incl. movement/COPY/UNSHARD/BIND — `spec.py:136-200`), `spec_program` (post-lowering kernels: no movement, no weak dtypes, IF/ENDIF — `203-225`), `spec_hcq` (`227-230`), `spec_full` (`233-247`), `spec_kernel_graph` (the intermediate pre-schedule form — `251-275`). Run via `type_verify` (`35-44`); also houses `test_pyrender` — round-trips a uop through `pyrender` (code string) + exec to check constructibility (`292-300`).

## The boundary: what codegen receives

The schedule handed to execution is `Ops.LINEAR(src=(CALL, CALL, ...))`. Each `CALL` is `SINK(arg=KernelInfo(...)).call(*buf_uops)` where buf args are `AFTER(PARAM/BUFFER ...)` states (renamed slots 0..n by `debuf`, `rangeify.py:468-476`) — i.e. **kernel AST = the SINK body in already-indexed program form**: `RANGE` loops, `SPECIAL` (gpu ids), `LOAD/STORE(INDEX(...))`, ALU, REDUCE with attached ranges, BARRIER, `IF/ENDIF`, `WMMA`, LOCAL/REG `BUFFER`s. `run_linear` (`engine/realize.py:276-280`) lowers each CALL: `pm_compile` (`247-250`) replaces SINK with `to_program(ast, renderer)` (`codegen/__init__.py:484-488`) → renderer's full rewrite (`full_rewrite_to_sink`, incl. `linearize`, `codegen/late/linearizer.py:8`) → `Ops.PROGRAM` whose `arg` is `ProgramInfo` (grid sizes, var slots, in/out slots — `ops.py:1202-1249`); `pm_exec` (`realize.py:256-263`) dispatches COPY/PROGRAM/CUSTOM_FUNCTION calls to device execution. So the old `ScheduleItem(ast, bufs, metadata)` boundary is now: `SINK` kernel body (`ast`), CALL args (`bufs`), `KernelInfo`+`ProgramInfo` (`metadata`), all inside one unified UOp graph.

## Surprises

- **One IR everywhere**: the "tensor graph", "kernel graph", "schedule", and "program" are all the same UOp DAG; the only boundaries are spec PatternMatchers (`spec_tensor` vs `spec_program` vs `spec_kernel_graph`, `spec.py:136-275`) and the `SINK→LINEAR→PROGRAM` body types.
- **ScheduleItem is dead**: `rg ScheduleItem` → 0 hits. A schedule is an `Ops.LINEAR` uop (`schedule/__init__.py:80`).
- **Hash-consing via weakrefs** (`ops.py:189-217`): construction order defines global interning; `eq=False` makes equality identity-based; `key` (sha256) exists only for caching.
- **UPat compiles to Python source at runtime** (`upat.py:161-171`, `exec`); interpreted matching is the fallback. Also: pattern rewrite IR itself is expressed in UOps (CUSTOM/CUSTOMI/STORE/PYLITERAL/AND/OR, `__init__.py:106-107`).
- **`toposort` order is the Ops enum order** (`__init__.py:12`): enum *declaration order* affects traversal/schedule determinism.
- **Shapes are symbolic UOps stored as STACK uops in `src[1:]` of movement ops** (`shape_to_shape_arg`, `ops.py:96-101`; `marg`, `ops.py:783-789`).
- **Weak dtypes as the const lattice**: CONST derives weakint/weakfloat from the python value type (`ops.py:176-182`); `Invalid` is a bool bottom sentinel used as the gated-write marker (`ops.py:267`), and `resolve()` collapses bool uops only when bounds prove them (`ops.py:54-58`).
- **Memory planner**: a TLSF allocator per (device, copy/compute lane), expressed as graph substitution into shared arena buffers (`memory.py:36-57`) — not a codegen feature.
- **`pm_limit_bufs`** caps kernel buffer count per device (e.g. METAL 31, WEBGPU 8, `rangeify.py:350-373`) by inserting bufferize boundaries — a scheduling-time device constraint.
- **sym_infer execs generated python** for launch-time grid computation (`ops.py:1100-1114`).
- **SPEC=2 is enforced at UOp construction** (`ops.py:197-200`): every op's explicit dtype is checked against `dtype_from_uop` — the dtype production rules are effectively part of the constructor.

## Gaps

- `transform_to_call` / `transform_to_buffer` in `engine/` (Tensor-graph→kernel-graph boundary before `create_linear_with_vars`) only glimpsed via `tensor.py:402-409`; not read.
- The codegen side (`full_rewrite_to_sink`, `linearizer.py:8`, optimizer `Opt` machinery) is out of scope here — only the `to_program` seam was checked (`codegen/__init__.py:470-488`).
- HCQ2 execution path (`runtime/support/hcq2*`) not examined.
- `pm_contiguous_view_offset` (`ops.py:1760-1769`) interaction with `Buffer.view` offsets was not fully traced (uses `tinygrad/schedule/rangeify.pm_mops`).
- The dual meaning of `SHRINK` (tensor-graph movement vs buffer subview after memory planning, `memory.py:57`) deserves a dedicated writeup.
- `rangeify.py:127-187` `earliest_rewrites` contains several behavioral hacks (FLOAT16, OPENPILOT_HACKS, size-0 handling) whose interplay with the rest was not exhaustively validated.
