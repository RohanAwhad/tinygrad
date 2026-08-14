# 02 — Tensor & Autograd

Tinygrad version explored: current working tree (refactored: ops split across `tinygrad/mixin/*.py`, `function.py` holds `Function`/`MetaOps` machinery). Note: this tree has NO `MetaOps` enum — that older concept is replaced by `Ops` + `CallInfo`/`grad_fxn` on UOps (see Surprises).

## Tensor class structure

`class Tensor(RandMixin)` at `tinygrad/tensor.py:272`. All behavior comes from the mixin chain (see below); tensor.py itself holds only core state/mechanics.

Fields:
- `__slots__ = "uop", "is_param", "grad"` — `tinygrad/tensor.py:283`. No `requires_grad`, no lazy-data, no device/dtype/shape fields — those are properties delegated to the wrapped UOp.
- `self.uop: UOp` — the entire tensor value (single immutable UOp node); set at `tensor.py:322`.
- `self.grad: Tensor|None` — filled by `.backward()`, init `tensor.py:295`.
- `self.is_param: bool` — always `True` unless `.is_param_(False)`; used by nn/state.py `get_state_dict` to pick tensors to save (`tensor.py:297`).

Key methods (all file:line verified):
- `__init__` `tensor.py:285` — accepts `ConstType|bytes|list|tuple|UOp|np.ndarray|pathlib.Path|None`; dispatch: None→`UOp.const(0.0)` (301), scalar→`UOp.const` (303), ndarray scalar→const (304), bytes→`UOp._frompy` uint8 (309), list/tuple→`UOp._frompy` (311), ndarray→`_fromnp` (313, fn at 266 creates `new_buffer("NPY",...)` + fake-allocate), Path→DISK buffer (314-316); then `copy_to_device` if device differs (322) and `cast` if dtype given (324); registers weakref in `all_tensors` (327).
- `_apply_uop(fxn,*x,**kwargs)` `tensor.py:332` — builds new UOp via `fxn(*[t.uop...])`, attaches TRACEMETA metadata (335), constructs Tensor via `Tensor.__new__` (337) bypassing `__init__`, registers in `all_tensors` (340). **This is the single hot path through which every op creates a Tensor.**
- `alu(op,*src)` `tensor.py:344`, `_uop` property (346), `_wrap_uop` (348), `const` static (350) — the 4 primitives required by mixins.
- `realize(*lst)` `tensor.py:417` — the lazy→realized boundary; only realizes tensors where `not uop.is_virtual and not uop.has_buffer_identity()` (420), then `run_linear(*Tensor.linear_with_vars(*to_realize))` (422).
- `linear_with_vars` `tensor.py:402` — `transform_to_call(UOp.sink(*uops))` then `create_linear_with_vars` (schedule).
- `numpy()` `tensor.py:517` — weak-dtype cast (526), bfloat16/fp8 → `.float().numpy()` (529), empty shape short-circuit (530), else `self._buffer().numpy().reshape(self.shape)` (531).
- `item()` — actually lives in `OpMixin` `tinygrad/mixin/op.py:22-32` (asserts numel==1, reads `data()`).
- `tolist()` `tensor.py:495`; `data()` memoryview `tensor.py:476`; `_buffer()` `tensor.py:465` (contiguous + clone-to-CPU if deviceless/multi + realize + `ensure_allocated`).
- `contiguous()` — in `ElementwiseMixin` `tinygrad/mixin/elementwise.py:55-62`: no-op if already CONTIGUOUS, deviceless, or buffer-identity; else `alu(Ops.CONTIGUOUS)`. `contiguous_backward()` at 64.
- `backward(gradient=None)` `tensor.py:656` — toposorts `self.uop` (666), finds all in-scope float non-CONST tensors from the `all_tensors` weakref registry (668-669), calls `self.gradient(*tensors_need_grad, gradient=gradient)` (671), then assigns/accumulates into each `t.grad` (671-675). Returns self.
- `detach()` — `elementwise.py:39-43`: `self.alu(Ops.DETACH)`. `pm_early_transform_tensor_graph` removes DETACH/CONTIGUOUS_BACKWARD at `tensor.py:175`, and gradient `_deepwalk` stops at DETACH (`mixin/gradient.py:92`).
- assignment ops: `__iadd__` etc. `tensor.py:719-730` → `self.assign(self.add(x))`; `assign()` `tensor.py:434` does `self.uop = self.uop.after(self.uop.store(x.uop))` (453) — STORE is the write effect, AFTER wraps the view for correct shape (452).
- `__getitem__` — `mixin/op.py:34` → `_getitem` `op.py:74` (view-op parsing + advanced-index masks); `__setitem__` — `tensor.py:683` (mutation guards, advanced vs basic paths).
- `clone` `tensor.py:533`, `to` 542, `to_` 552, `shard` 560.
- `assign`, `replace` `tensor.py:425-463`.
- `call` `tensor.py:384` (FUNCTION with grad_fxn), `custom_kernel` 388, `callify` 396.
- `manual_seed`/`_next_counter` `tensor.py:619-652` — per-device threefry seeds/counters stored as tiny uint32 Tensors.
- RNG plumbing: `Tensor._seed`, `_device_seeds`, `_device_rng_counters` at `tensor.py:619-621`.

Registry: `all_tensors: dict[weakref.ref[Tensor], None]` at `tensor.py:245`; `__del__` removes itself (330). This weakref set IS the autograd tape source — nothing else is recorded eagerly.

## Mixin architecture

Inheritance chain (verified via class headers):

```
Tensor(RandMixin)                       tensor.py:272
 └ RandMixin(OpMixin)                   mixin/rand.py:10
    └ OpMixin(ElementwiseMixin, ReduceMixin)   mixin/op.py:19
       ├ ElementwiseMixin(CreationMixin)       mixin/elementwise.py:12
       │  └ CreationMixin(DTypeMixin, MovementMixin)  mixin/creation.py:10
       └ ReduceMixin(DTypeMixin, MovementMixin)       mixin/reduce.py:9
           ├ DTypeMixin  (base, no parents)           mixin/dtype.py:8
           └ MovementMixin (base, no parents)         mixin/movement.py:12
```

Mixins are plain Python classes providing methods that call abstract hooks (`alu`, `_uop`, `_wrap_uop`, `_mop`, `_rop`, `shape`, `device`, `const`) which `Tensor` (and `UOp` itself) implement. `tinygrad/mixin/__init__.py` is EMPTY (0 lines) — mixins are imported directly by tensor.py (`from tinygrad.mixin.rand import RandMixin` at `tensor.py:12`).

| Mixin file | Op families | Example signatures (file:line) |
|---|---|---|
| `mixin/__init__.py` | (empty) | — |
| `mixin/dtype.py` | casts | `cast(dtype)` 16, `bitcast(dtype)` 35, `float()` 76, `half()` 91, `int()` 106, `bool()` 121, `is_floating_point()` 64, `element_size()` 52 |
| `mixin/movement.py` | view/movement | `reshape(shape)` 155, `expand(shape)` 140, `pad(arg)` 177, `shrink(arg)` 183, `permute(order)` 205, `flip(axis)` 224, `stack(*args, dim=0)` 247, `shrink_to` 267, `pad_to` 270, `unflatten(dim, sizes)` 352, `diagonal(offset, dim1, dim2)` 503; also index parsing `_normalize_indices` 63, `_parse_view_index` 77, `_apply_view_ops` 106 |
| `mixin/creation.py` | creation | `empty(*shape)` 23, `empty_like` 42, `full(shape, fill_value, buffer=True)` 61, `full_like` 87, `zeros` 106, `ones` 136, `invalids` 50 |
| `mixin/elementwise.py` | elementwise + misc | `add` 80, `sub` 99, `mul` 120, `where` 420, `maximum` 372, `minimum` 387, `ne` 327, `eq` 330, `sqrt` 475, `log2` 519, `exp2` 531, `pow` 543, `relu` 669, `relu6` 692, `sigmoid` 680, `tanh` 752; dunders `__add__` 261, `__sub__` 264, `__mul__` 267, `__truediv__` 270, `__radd__` 288...; `detach` 39, `contiguous` 55, `ufix` 18, `_binop` 32, `_broadcasted` 21, `usum`/`uprod` 36-37 |
| `mixin/reduce.py` | reductions | `sum(axis, keepdim, dtype)` 20, `prod` 47, `max` 73, `any` 96, `all` 118; core `_reduce(op, axis, keepdim)` 13 |
| `mixin/rand.py` | random | `rand(*shape, device, dtype, contiguous)` 50, `rand_like` 70, `randn` 106, `randn_like` 88, `randint` 122, `normal` 141, `uniform` ~150s, `random_bits(key, counter, num)` 18, `_threefry_random_bits` 12, `_rand` 40, `_bits_to_rand` 32, `dropout` 289 (gated by TRAINING) |
| `mixin/op.py` | misc/composite | `item` 22, `__getitem__` 34 / `_getitem` 74, `arange` 165, `linspace` 198, `dot` 361, `matmul` 388, `einsum` 407, `gradient` 447, `min` 469, `mean` 492, `var` 519 |
| `mixin/gradient.py` | NOT a mixin — free functions | `compute_gradient(root, root_grad, targets)` 94, `_deepwalk` 87, `call_gradient` 22, `reduce_gradient` 7, `pm_gradient` PatternMatcher 49 |

How ops attach: because `Tensor` inherits the chain, every method is a normal class attribute on `Tensor`. Mixins are also reused: `UOp` implements the same 4 hooks (`_wrap_uop` returns self at `uop/ops.py:587`, `alu` 614, `ufix` 594, `const` 616), so mixin methods double as UOp methods. `Tensor._mop`/`_rop` (`tensor.py:680-681`) are thin `_apply_uop(UOp._mop/_rop)` wrappers satisfying `MovementMixin`/`ReduceMixin` abstract hooks; `Tensor.alu` (344) satisfies `ElementwiseMixin`.

## Op dispatch flow (Tensor.__add__ → uop)

```
x + y
  Tensor.__add__                tinygrad/mixin/elementwise.py:261
  → Tensor.add(x)               elementwise.py:80
    → _binop(Ops.ADD, x, False) elementwise.py:32
      → _broadcasted(x)         elementwise.py:21   (ufix wraps pyconsts; least_upper_dtype promotion)
      → lhs.alu(Ops.ADD, rhs)   elementwise.py:34
        → Tensor.alu            tinygrad/tensor.py:344
          → _apply_uop          tensor.py:332   (Tensor.__new__ + all_tensors register)
            → UOp.alu            tinygrad/uop/ops.py:614  → UOp(Ops.ADD, src=(lhs,rhs))
```

The graph is built IMMEDIATELY (no tape class, no eager realize). Realization is triggered separately only by data access (`numpy/item/data/tolist` → `_buffer()` → `contiguous().realize()`), or explicitly via `.realize()` / `.schedule()`. JIT wraps realize via `Context(JIT=0/1)` semantics (schedule module).

Movement ops: e.g. `x.reshape((a,b))` → `MovementMixin.reshape` (`movement.py:155`) → `_mop(Ops.RESHAPE, arg)` → `Tensor._mop` (`tensor.py:680`) → `_apply_uop(UOp._mop)` → `UOp._mop` (`uop/ops.py:791`) which converts shape args into shape UOps (797-810) → `UOp(Ops.RESHAPE, src=(self,)+shape_srcs, arg=arg)`.
Reduce ops: `x.sum(axis=1)` → `ReduceMixin.sum` (`reduce.py:20`) → cast to `sum_acc_dtype` (44) → `_reduce(Ops.ADD,...)` (`reduce.py:13`) → `_rop(op, axis)` → `Tensor._rop` (`tensor.py:681`) → `UOp._rop` (`uop/ops.py:633`): filters 1-sized axes, permutes reduced axes to front, `UOp(Ops.REDUCE, src=(permuted,), arg=(op, n))`, reshapes back.

Elementwise const handling: `Tensor.ufix` (`elementwise.py:18`) wraps python numbers via `UOp.ufix` → `UOp.const(x)` (`ops.py:594-596`), so `x + 1` becomes `ADD(x, CONST(1))` with weak dtype, promoted in `_broadcasted` (26-30).

## Autograd mechanics

There is **no explicit tape**. The UOp graph itself is the tape; gradients are computed by a symbolic reverse-mode PatternMatcher.

- Entry: `Tensor.gradient(*targets, gradient=None)` `mixin/op.py:447` → imports `compute_gradient` (`mixin/gradient.py:94`) and returns `[self._wrap_uop(grads[x] or zeros)]`.
- `compute_gradient(root, root_grad, targets)` (`gradient.py:94`):
  1. `_deepwalk(root, targets)` (87) topo-walks root → targets, cutting at `Ops.DETACH` (92).
  2. Iterates nodes in REVERSED topological order (97): for each node with an accumulated grad:
     - `GETTUPLE` → accumulates grad into its parent FUNCTION's TUPLE slot (100-107).
     - `FUNCTION`/`CALL` → `call_gradient(grads[t0], t0, needed)` (110-112).
     - otherwise → `pm_gradient.rewrite(t0, ctx=grads[t0])` (114) — the per-op gradient rules table.
  3. Gradient rules (`pm_gradient`, `gradient.py:49-85`): `ADD→(ctx,ctx)` 58, `MUL→(rhs*ctx, lhs*ctx)` 63, `MAX` 61, `WHERE` 64, `CAST` 50, `REDUCE` → `reduce_gradient` (7-14: ADD = broadcast ctx back to src shape; MAX = eq-mask normalize; MUL = ret/x with zero handling), `RESHAPE` 68, `EXPAND` 69, `PAD/SHRINK` 70-71, `PERMUTE` 72, `FLIP` 73, `STACK` 74, `COPY` 75, `UNSHARD` 76, `TUPLE` 77, `AFTER` 78-82, `BITCAST→(None,)` 84.
  4. Shape-mismatched edges are auto-summed: `broadcast_axes` reduce at `gradient.py:120-121`.
- `FUNCTION`/`CALL` backward: `call_gradient` (`gradient.py:22-46`):
  - if `k.arg.grad_fxn` given → call it (24-30).
  - else: re-derive by `compute_gradient` on the FUNCTION's TUPLE body (36), compact unused params (`_compact_params` 16), build a single `_backward` CALL (44). So multi-op `Function`s get auto-diffed through their internal UOp body.
- `Function` recording: `@function` decorator (`tinygrad/function.py:93-99`) → `_function.__call__` (`function.py:38-84`): collects Tensor/UOp params via `get_state_dict` (41), dedups call_uops (44), runs `self.fxn` with `ALLOW_DEVICE_USAGE=getenv("DEVICE_IN_FUNCTION_BUG",0)` (48), substitutes params (62-63), detects implicit BUFFER inputs via `pm_ctx` graph_rewrite (67, matcher at 14-18), rejects them unless `allow_implicit` (69-73), wraps in `uret.call(*call_uops, grad_fxn=self.grad_fxn, ...)` (75) which creates `Ops.FUNCTION` (or `Ops.CALL` for precompile) — see `UOp.call` `uop/ops.py:1168-1178`; the `CallInfo(grad_fxn, name, precompile, precompile_backward, aux)` arg is defined at `uop/ops.py:1253-1261`. DEBUG>=2 prints `function <hash> in X ms: name` (78-79). Tuple returns re-wrapped per element (81-84).
- Backward fill: `Tensor.backward` (`tensor.py:656-676`) — targets = every in-scope float non-CONST tensor in `all_tensors` (668-669); grads accumulate with `t.grad.assign(t.grad + g)` (675). Gradient seeding: `gradient=None` → `const_like(1.0)` inside `gradient()` (`op.py:464`).

## Tensor creation flows

All creation goes through `UOp.new_buffer(device, size, dtype)` (`uop/ops.py:820-823`) → `UOp(Ops.BUFFER, src=(shape_to_shape_arg((size,)),), arg=ParamArg(slot, dtype, device))`. No compute fires at creation.

- `Tensor.empty(2,3)` → `CreationMixin.empty` (`creation.py:23`) → `UOp.new_buffer(...).reshape(max_shape).shrink_to(new_shape)` (39) → `cls._wrap_uop`. Fires UOps: BUFFER → RESHAPE → SHRINK. No kernel.
- `Tensor.zeros/ones` → `full` (`creation.py:61`): `const(val)` (CONST) → reshape→EXPAND (82) → `empty_like` (BUFFER) → `after(store(val))` (85) → STORE+AFTER. Kernel only at realize.
- `Tensor.rand(2,3)` → `RandMixin.rand` (`rand.py:50`) → `_next_counter(device, num)` (`tensor.py:641`, advances per-device threefry counter via tiny uint32 Tensor assign) → `_rand` (`rand.py:40`) → `random_bits` (18: `threefry` ALU on key/counters) → `_bits_to_rand` (32: bitcast/rshift/or/bitcast/sub → float in [0,1)) → `.contiguous()` (43) → CONTIGUOUS uop. Fires: ALU(threefry-ish), CAST, rshift/or, BITCAST, SUB, CONTIGUOUS.
- `Tensor.arange(5)` → `OpMixin.arange` (`op.py:165`): `full((len,), step, buffer=False)` then `_cumalu(0, Ops.ADD)` (cumulative add) `+ (start-step)`, cast (195). Fires: CONST/EXPAND → REDUCE(ADD, prefix-sum form) → ADD → CAST.
- `Tensor([1,2,3])` → `__init__` (`tensor.py:310-311`) → `UOp._frompy` (`ops.py:835-846`): `UOp.empty(..., device="PYTHON")`, struct.pack to bytes, `ret.buffer.allocate(memoryview(...))` — **fake realized** (844), `cast` if needed, `copy_to_device` if device differs (846).

## Worked example traces

### Trace A: autograd `x = Tensor.rand(2,3); y = (x*x).sum(); y.backward()` (file:line chain)

Forward (graph build only, no kernels):
1. `Tensor.rand(2,3)` → `mixin/rand.py:50` → `tensor.py:641` `_next_counter` → `rand.py:40` `_rand` → `rand.py:18` `random_bits` (threefry via `x.threefry(...)` elementwise ALU) → `rand.py:32` `_bits_to_rand` → `rand.py:43` `.contiguous()` → `elementwise.py:55-62` (`alu(Ops.CONTIGUOUS)`). Result: `x.uop` = CONTIGUOUS(bits-ops...).
2. `x * x` → `elementwise.py:267` `__mul__` → `:120` `mul` → `:32` `_binop(Ops.MUL,...)` → `:21` `_broadcasted` (promote) → `:34` `lhs.alu` → `tensor.py:344` → `:332` `_apply_uop` → `uop/ops.py:614` `alu` → `UOp(Ops.MUL, src=(x,x))`.
3. `.sum()` → `mixin/reduce.py:20` `sum` → cast to float32 accumulator (`reduce.py:44`) → `:13` `_reduce(Ops.ADD, axis=(), ...)` → `:17` `_rop` → `tensor.py:681` → `_apply_uop` → `uop/ops.py:633` `_rop`: no reduce axes → plain RESHAPE to `()`. Result: `y.uop` = RESHAPE(CAST(MUL(x,x))) — note: sum over ALL dims of a full-rank tensor is just a reshape here because REDUCE axes get dropped when all are size-1; for `x.sum(1)` you'd get REDUCE(ADD, permute).
4. `y.backward()` → `tensor.py:656`: `self.uop.toposort()` (`:666`, impl `uop/ops.py:299`) → collect `tensors_need_grad` from `all_tensors` weakrefs (`:668-669`) → `self.gradient(*tensors_need_grad, gradient=None)` → `mixin/op.py:447`: `gradient = self.const_like(1.0)` (`:464`) → `compute_gradient(self._uop, gradient._uop, {x.uop})` (`:466`) → `mixin/gradient.py:94`:
   - `_deepwalk` (`gradient.py:87-92`) finds path y→x.
   - reversed walk (`:97`): `pm_gradient.rewrite` on RESHAPE → `(ctx.reshape(src.shape), None)` (`:68`); CAST → `(ctx.cast(src.dtype),)` (`:50`); MUL → `(ret.src[1]*ctx, ret.src[0]*ctx)` (`:63`); CONTIGUOUS → `(ctx,)` (`:66`). d(x²)/dx = 2x built as UOps, no kernels.
   - no FUNCTION/CALL nodes in this example (no `@function` involved), so no `call_gradient`.
5. back in `tensor.py:671-675`: `x.grad` created; shape assert; device-clone; assign `t.grad + g` if repeated.

There is no `requires_grad` flag anywhere in this tree (grep-verified) — every in-scope float Tensor gets a grad.

### Trace B: forward + realize `x = Tensor.rand(2,3); y = x.sum(1).relu(); y.numpy()`

1. `x = Tensor.rand(2,3)` — same as Trace A step 1. `x.uop` = CONTIGUOUS(...) with shape (2,3), device from `canonicalize_device(None)`.
2. `x.sum(1)` → `reduce.py:20` `sum(axis=1)` → cast (`:44`) → `_reduce(Ops.ADD, (1,))` (`:13`) → `_rop` → `uop/ops.py:633`: axis=(1,) kept (size 3 ≠ 1) → PERMUTE(1,0) + `UOp(Ops.REDUCE, src=(perm,), arg=(Ops.ADD, 1))` → RESHAPE back to (2,).
3. `.relu()` → `elementwise.py:669`: `(self > 0).where(self, 0)` → `__gt__` → `_binop(Ops.CMPLT, reverse)` → `where` (`elementwise.py:420-432`) → `alu(Ops.WHERE, x, y)`. `y.uop` = WHERE(CMPLT(s, CONST 0), s, CONST 0).
4. `y.numpy()` → `tensor.py:517` → `_buffer()` (`:465`): `self.contiguous()` (no-op chained onto existing CONTIGUOUS? — actually `y.uop` is not CONTIGUOUS; `elementwise.py:61` appends `Ops.CONTIGUOUS`) → `realize()` (`:472`) → `tensor.py:417`: `to_realize` = tensors where `not is_virtual and not has_buffer_identity` (420) → `Tensor.linear_with_vars` (`:402`) → `transform_to_call(UOp.sink(x.uop, y.uop))` (`tensor.py:222-241`): tags UOps (`add_tags` 45-52), `pm_early_transform_tensor_graph` (145-176) converts CONTIGUOUS→STORE+AFTER, MOPS+bitcast→SHRINK views, allocates BUFFERs, strips DETACH; builds `buffer_map` and one `CALL` (238). Then `create_linear_with_vars` (`tinygrad/schedule/__init__.py:175`): `pm_schedule` rewrite to LINEAR (176), `pm_resolve_linear_call` (179), COPY kernels for cross-device (182), memory plan (199). Then `run_linear` (`tinygrad/engine/realize.py:276`) — this is where kernel codegen/compile/launch happens (renderer); buffers get allocated (`ensure_allocated`). `.numpy()` then reads the buffer (`:531`).

Lazy vs realized boundary: everything before `realize()` is pure UOp graph construction (lazy). `realize()` is the only conversion point to scheduled kernels (`tensor.py:417-423`); `_buffer()` (`:465`) is the only path to touching device memory (used by `numpy/item/tolist/data`), with a JIT-capture guard (`:466-469`).

## env vars & debugging knobs

Defined in `tinygrad/helpers.py` as `ContextVar`s (override via env, mutable via `Context(...)`):
- `DEBUG` `helpers.py:231` (env `DEBUG`, default 0) — used e.g. `function.py:78` (DEBUG≥2 prints per-Function timing), `helpers.py:406` (DEBUG≥8 sqlite trace), fetch progress etc.
- `PROFILE` `helpers.py:266` — `PROFILE = ContextVar("PROFILE", abs(VIZ.value))`; VIZ implies PROFILE (comment 264-265). Drives `cpu_profile` event capture (`helpers.py:371-376`) and `TracingKey` stacktraces (358).
- `VIZ` `helpers.py:265` — emits `graph_rewrite(..., name="View Tensor Graph")` at each callify stage (`tensor.py:223,240`); see `tinygrad/viz/README.md` for the profiler.
- `TRACEMETA` `helpers.py:235` — wraps every Tensor method with `_metadata_wrapper` (`tensor.py:761-773`) to name UOps (Metadata dataclass `helpers.py:285-290`).
- `NO_COLOR` `helpers.py:235` — gates `colored` (`helpers.py:38-44`).
- `TRAINING` `helpers.py:236` — gates dropout (`rand.py:294`).
- `JIT`, `JIT_BATCH_SIZE` `helpers.py:233`; `CAPTURING` `:235`; `CACHELEVEL`/`IGNORE_BEAM_CACHE` `:241`; `SCACHE` `:279`; `CCACHE` `:275`; `NOOPT`/`BEAM` `:231`; `DEV` `:231` (Target parsing `helpers.py:200-210`); `NUM_CPU_THREADS` `:262`; `DEFAULT_FLOAT`/`DEFAULT_INT` `:249`; `VALIDATE_WITH_CPU` `:242`; `LRU`/`NO_MEMORY_PLANNER` `:239`; `SPLIT_REDUCEOP` `:239`; `USE_ATOMICS` `:281`; `CHECK_OOB` `:269`; `DISABLE_FAST_IDIV` `:244`; `ALLOW_DEVICE_USAGE` `:246`.
- `DEVICE_IN_FUNCTION_BUG` — read via plain `getenv` inside `function.py:48`.
- Plain-env knobs (not ContextVars): `DISABLE_HTTP_CACHE` (fetch caching, `helpers.py:462`), `DEBUG_GC` (`:381`), `CACHEDB`/`XDG_CACHE_HOME` (`:392-393`), `UNSAFE_ALLOW_JIT_BUFFER` (`tensor.py:467`).
- `getenv(key, default)` `helpers.py:155-159` — typed env read, cached with `functools.cache` (note: caching means runtime env mutation isn't seen).
- `Context`/`ContextVar` (`helpers.py:166-189`): thread-UNSAFE but cheap stackless ContextVar (class-level `_cache` dict), enter/exit swaps `value`. `_DEV` subclass (216-229) parses `DEV=GPU:PTX:NVIDIA+...` target strings.
- `fetch(url, name, subdir, gunzip, allow_caching, headers, sha256)` `helpers.py:462` — downloads to `~/.cache/tinygrad/downloads` (or `~/Library/Caches/tinygrad` on macOS, `:392`), md5-keyed, tqdm progress, sha256 verify; `from_url` wraps it (`tensor.py:607-617`) and returns a DISK Tensor (via `Tensor(fetch(...))` → Path → DISK buffer).
- `colored(st, color, background=False)` `helpers.py:38-44` — ANSI escape codes (replaces termcolor); `ansistrip` `:45`, `colorize_float` `:40`.
- `debug_print` does NOT exist in this tree (older tinygrad had `helpers.debug_print`; grep finds nothing). `Timing`/`Profiling` context managers `helpers.py:306-332`; `cpu_profile` `:371`; `GlobalCounters` `:294-302` (kernel_count, global_ops, mem_used).

## Surprises

1. **No `requires_grad`, no `no_grad`, no `Tensor.train()/eval()`** in this tree (grep across tinygrad/ confirms; only torch references in tests). Grad flow is implicit: any in-scope floating-point Tensor found via the `all_tensors` weakref registry gets a `.grad` on backward (`tensor.py:668-669`). The task prompt's `Tensor.rand(2,3, requires_grad=True)` would raise TypeError (rand signature `rand.py:50` has no such kwarg).
2. **No `MetaOps` enum** — `tinygrad/function.py` contains no MetaOps; the modern equivalent is `Ops` in `tinygrad/uop/ops.py` with `Function` = a FUNCTION/CALL UOp node whose `CallInfo` arg carries `grad_fxn`/`precompile` (`uop/ops.py:1168-1178`, `1253-1261`).
3. The autograd tape is just the UOp graph; "backward" is a PatternMatcher rewrite (`pm_gradient`, `mixin/gradient.py:49`) — no per-op backward methods on Tensors. `Function.apply` mechanism of classic tinygrad is now `_function.__call__` doing param substitution + `uret.call(...)` (`function.py:38-84`).
4. Tensors are one-UOp wrappers: `__slots__ = "uop", "is_param", "grad"` (`tensor.py:283`); `shape`/`dtype`/`device` are UOp properties (`tensor.py:370-377`). Movement/reduce ops reshape-shape-args into UOps so shapes can be symbolic (`uop/ops.py:791-810`).
5. `Tensor.empty` is BUFFER→RESHAPE→SHRINK, not a bare BUFFER (`creation.py:39`), and `sum()` over all axes of a full-rank tensor may collapse to a plain RESHAPE (reduce axes of size 1 are dropped, `uop/ops.py:633-642`).
6. RNG: `rand` is fully deterministic threefry with per-device seeds/counters stored as tiny uint32 Tensors mutated via `assign` (`tensor.py:619-652`, `rand.py:12-29`). `randn` = Box-Muller on stacked rand (`rand.py:101-103`).
7. Thread-safety hack: `Tensor` metadata uses a custom non-contextvar `_ContextVar` (`tensor.py:753-759`), while global flags use `helpers.ContextVar` which is explicitly thread-unsafe (`helpers.py:166-189`).
8. `item()` is in `OpMixin`, not tensor.py (`op.py:22`); python-const promotion for `x+1` goes through weak-dtype CONST (`elementwise.py:26-30`).
9. `_frompy` fakes realization — python lists are packed into a "PYTHON" buffer with `buffer.allocate` immediately (`ops.py:835-846`); DISK tensors similarly keep data on disk (`tensor.py:314-316`).
10. `DEVICE_IN_FUNCTION_BUG=1` env can re-enable device usage inside `@function` bodies (`function.py:48`) — a bug-compat escape hatch.
11. Realize guards: weak dtypes (e.g. `weakint`) can't be realized — `linear_with_vars` raises (`tensor.py:405-406`); `.realize()` skips virtual/buffer-identity tensors (`tensor.py:420`).

## Gaps

1. Did not trace the full schedule pipeline (Linearizer/renderer/codegen) — out of scope; only cited entry points `create_linear_with_vars` (`schedule/__init__.py:175`) and `run_linear` (`engine/realize.py:276`).
2. `UOp` internals (Ops enum values, `sint` symbolic ints, `ParamArg`/`shape_to_shape_arg`) not deeply explored — only what the Tensor layer touches.
3. Multi-device (`UNSHARD`/sharding) paths mentioned but not traced end-to-end.
4. `nn/state.py` `get_state_dict` usage inside `function.py:41` not explored (how params are discovered for functions).
5. JIT (`Context(JIT=...)`, `CAPTURING`) semantics only skimmed via `tensor.py:466-469` and `schedule/__init__.py:193-196`.
6. The exact gradient for CALLs with `precompile=True` (forward-output substitution, `gradient.py:38-44`) verified by reading but not by running.
