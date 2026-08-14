# 06 — NN, Optimizers, State & JIT

Repo: tinygrad @ /Users/rawhad/3_Resources/external_libs/tinygrad
Key files: `tinygrad/nn/__init__.py` (420 lines), `tinygrad/nn/optim.py` (179), `tinygrad/nn/state.py` (352), `tinygrad/nn/datasets.py` (14), `tinygrad/nn/onnx.py` (1311), `tinygrad/nn/torch.py` (5), `tinygrad/engine/jit.py` (294), `tinygrad/engine/realize.py` (290), `tinygrad/engine/__init__.py` (0 — **empty**).

## Layer catalog

All in `tinygrad/nn/__init__.py` unless noted. There is **no** `MultiheadAttention`, `Transformer`, `TransformerBlock`, `GRU`, or multi-layer `LSTM` in `nn/` in this version — only `LSTMCell` (`nn/__init__.py:398`). Transformers live in example/model files: `examples/gpt2.py:16,51,62`, `extra/models/llama.py:36,132,195`, `extra/models/transformer.py:3,41`, `tinygrad/llm/model.py:141,308`.

| Layer | Signature | Composed from |
|---|---|---|
| `BatchNorm` (= `BatchNorm2d` = `BatchNorm3d`) | `__init__(sz, eps=1e-5, affine=True, track_running_stats=True, momentum=0.1)` at :32 | `Tensor.ones/zeros` params; fwd = `x.batchnorm(weight, bias, batch_mean, invstd)` at :59; stats via `x.mean`/`(x-mu).square().mean` in `calc_stats` :41-50; running stats updated with `.assign()` + `.detach()` :56-57 |
| `Conv1d` | `(in_channels, out_channels, kernel_size, stride=1, padding=0, dilation=1, groups=1, bias=True)` at :62 | just returns `Conv2d(...)` with `(kernel_size,)` :78 |
| `Conv2d` | `(in_channels, out_channels, kernel_size:int\|tuple, stride=1, padding=0\|'same', dilation=1, groups=1, bias=True)` at :96 | `Tensor.uniform` weights (kaiming-ish: `scale = 1/sqrt(in*prod(k))` :105); fwd = `x.conv2d(weight, bias, groups, stride, dilation, padding)` :109 |
| `ConvTranspose1d` | at :111 | returns `ConvTranspose2d` :128 |
| `ConvTranspose2d(Conv2d)` | adds `output_padding` :146-151 | `x.conv_transpose2d(...)` :154; note weight shape `(in_channels, out_channels//groups, *k)` :150 |
| `Linear` | `(in_features, out_features, bias=True)` :172 | `Tensor.uniform` :174-175; fwd = `x.linear(weight.transpose(), bias)` :177 |
| `GroupNorm` | `(num_groups, num_channels, eps=1e-5, affine=True)` :195 | reshape → `x.layernorm(eps)` → reshape :203; affine as broadcast mul/add :207 |
| `InstanceNorm` | `(num_features, eps=1e-5, affine=True)` :225 | same trick with `num_groups = num_channels` :231 |
| `LayerNorm` | `(normalized_shape:int\|tuple, eps=1e-5, elementwise_affine=True)` :251 | axis = last N dims :253; `x.layernorm(eps, axis)` :259 |
| `LayerNorm2d(LayerNorm)` | :263 | permute to NHWC, apply, permute back :279 |
| `RMSNorm` | `(dim, eps=1e-6, elementwise_affine=True)` :296 | `x * (x.square().mean(-1,keepdim)+eps).rsqrt()`, casts to float32 internally :300-303 |
| `Embedding` | `(vocab_size, embed_size)` :388 | `Tensor.glorot_uniform` :389. Two paths: default = one-hot `where` + `sum` (`_embedding_fwd` :369-371); if `USE_ATOMICS` env: custom UOp kernel with atomic scatter-add gradient (`_embedding_bwd` :307-367, hand-written atomic kernel :332-363, CPU/AMD only) |
| `LSTMCell` | `(input_size, hidden_size, bias=True)` :407 | `weight_ih/weight_hh` (4x hidden) :409-410; gates = `linear` + chunk(4) + sigmoid/tanh :416-420 |

Optimizer-visible convention: params are `Tensor`s with `is_param=True` (set by `Tensor.__init__`, `tinygrad/tensor.py:297`); buffers (`running_mean`, etc.) are marked `.is_param_(False)` (`nn/__init__.py:38-39`).

## Optimizers

All in `tinygrad/nn/optim.py`.

- **Base `Optimizer`** :7 — `__init__(params, lr, device=None, fused=FUSE_OPTIM)` :11 keeps only `is_param` tensors (`dedup([x for x in params if x.is_param])` :13), buffers separately realized :15. `lr` stored as a device Tensor in ≥fp32 :20-21. `OPTIM_DTYPE` env (default float32) :17. `FUSE_OPTIM` env (ContextVar, default 0, `tinygrad/helpers.py:245`) concatenates all params+grads into one flat tensor for a single fused update :48-53 (`pos_params` via `itertools.accumulate` :22).
- **`step()`** = `Tensor.realize(*self.schedule_step())` :35-39 — lazy; nothing runs until realized.
- **`schedule_step()`** :41-57 raises `RuntimeError` if `not TRAINING` :45-47; computes `updates` from `_step`, then `tt.assign(self._apply_update(tt, updates[i]))` :56 where `_apply_update` = `t.detach() - up.to(t.device)` :60.
- **`zero_grad()`** just sets `param.grad = None` :29-33.
- **SGD** :74 = `LARS(..., tcoef=0.0, pre_wd=True)` :80 (trust ratio disabled). **Muon** :83 = `LARS` with newton-schulz steps + post-momentum wd, `fused` banned :91-93.
- **`LARS._step`** :109-129 — trust ratio `r` :112-116; momentum buffer `b` (`assign(momentum*b + g)` :121, nesterov variant :122); weight decay applied pre- or post-lr depending on `pre_wd` :117,125; classic vs popular momentum lr ordering :119,127.
- **`AdamW`** :132 and **`Adam`** :139 are both just `LAMB(..., adam=True)` :138,145 (wd=0 for Adam).
- **`LAMB._step`** :161-179 — bias correction via param-tensors `b1_t/b2_t *= b1/b2` :163-164; `m`/`v` assigned in-place with cast to `param_dtype` :167-168; update `m_hat/(sqrt(v_hat)+eps) + wd*t.detach()` :171; LAMB trust ratio only when `not adam` :172-175.
- **`OptimizerGroup`** :62 combines optimizers (used by ONNX training ops); `__getitem__`, combined `zero_grad`/`schedule_step` :69-71.
- No LR schedulers in this file. `CONST_LR` env can make lr a const :20.
- Interaction with autograd: optimizers read `t.grad` (lazily computed UOp, not realized) — `unwrap(t.grad)` :55; grads never realized separately; the fused update realizes params+grads together.

## State save/load

`tinygrad/nn/state.py`.

- **`get_state_dict(obj, prefix='', tensor_type=Tensor)`** :142-165 — recursive walk of `__dict__`/dict/list/tuple, keys dotted like `l1.weight`; a plain `Tensor` attr is a leaf :156. `get_parameters(obj)` = `list(get_state_dict(obj).values())` :167-179.
- **`load_state_dict(model, state_dict, strict=True, verbose=True, consume=False, realize=True)`** :181-218 — walks model's own state dict, warns on unused keys :201-202, `()`↔`(1,)` shape leniency :209, `v.replace(...)` swaps the UOp in-place (Tensor.replace, `tensor.py:425-432`), sharding-aware for MultiBuffer :211-214, optional `.realize()` per weight :215, optional `consume` to free the source dict :216.
- **safetensors** — `safe_save(tensors, fn, metadata=None)` :64-85: JSON header (dtype/str, shape, byte `data_offsets`) padded to 8 bytes :79-80, written into a single `disk:` uint8 Tensor :82-84. `safe_load(fn)` :51-62 reads header len (little-endian u64, :48) and slices+bitcasts the disk tensor — fully lazy, no real copy. `safe_dtypes` map :33-35 (incl. fp8 e4m3/e5m2, bf16; no weak dtypes — `safe_save` rejects weaks :73).
- **`TensorIO`** :8-31 — adapter making a 1-D uint8 Tensor behave as `io.RawIOBase`/`BinaryIO`; `readinto` copies via `.data()` :17-21. This is the glue for zip/tar/pickle readers to stream lazily from a DISK tensor.
- **`torch_load(t)`** :260-352 — full PyTorch `.pth` parser via custom `pickle.Unpickler` (`TorchPickle` :309-316, whitelist `torch/collections/numpy/_codecs` :306, unknown classes → `Dummy` :310-315). Handles the 3 archive layouts: plain (legacy layout :344-352), zip (`zip_extract` :221-238 + `data.pkl`), tar (`tar_extract` :241-255 + storages/tensors/pickle files :326-343). Handles non-contiguous tensors by detecting permutation and doing a real permute (slow path, BF16 unsupported) :285-296.
- **tinyfs** — `fs_store`/`fs_load` :89-138: content-addressed chunk tree (1MB `CHUNK_SIZE`), hash-merkle tree, returns 16-byte hash; experimental, "should work locally as well" TODO :93.

## Datasets & ONNX/torch compat

**Datasets** (`tinygrad/nn/datasets.py`, 14 lines total):
- `mnist(device=None, fashion=False)` :4-8 — `Tensor.from_url(base_url+file, gunzip=True)` (`tensor.py:607-617` → `fetch` in `tinygrad/helpers.py:462`), slices off magic/header bytes (`[0x10:]` images, `[8:]` labels), reshapes to `(-1,1,28,28)`.
- `cifar(device=None)` :10-14 — downloads `cifar-10-binary.tar.gz` from a mirror, `tar_extract` :2, concatenates 5 data batches, splits label column (:14).
- Only these two. Fetch = HTTP download to a lazy `disk:` Tensor, gunzip handled by fetch.

**ONNX** (`tinygrad/nn/onnx.py`, 1311 lines):
- No external deps: hand-rolled protobuf wire-format parser (`PBBufferedReader` :72-118, `OnnxPBParser` :120-351) reading through `TensorIO`. External data (`data_location=1`) supported :215-233.
- API: `OnnxRunner(model_path: Tensor|str|Path)` :368-377; `run(inputs: dict[str,Any]) -> dict[str,Tensor]` :442-471; `.to(device)` :426; `ONNXLIMIT` env stops after N nodes :367,469; `DEBUGONNX` env :366. (There is **no** `onnx_load` function in this version; the name appears only in an error string at :227.)
- Op dispatch by (domain, opset version), choosing latest impl ≤ requested :416-424; versioned dicts e.g. `Softmax={ops13, ops1}` :601-603, `Dropout` :971.
- Massive op coverage — unary/activation (via `getattr(Tensor, op.lower())` for ~40 ops :1302-1304), reduce, movement, pooling/conv/convtranspose/Gemm/Einsum, indexing/scatter/gather-ND, quantization (QLinearConv/MatMul/Add/Mul :1227-1243), attention (`Attention` onnx + com.microsoft contrib :1002-1091), rotary embedding :1098, contrib BERT ops (EmbedLayerNormalization :919, SkipLayerNormalization :913), and **training ops** (Adagrad :1258, Adam :1268 reusing `tinygrad.nn.optim.Adam` :1270-1283, Momentum :1288, `Gradient` :1297).
- Python-const-required inputs (shape tensors etc.) are extracted eagerly + cached by name for JIT stability :353-363, :433-440.
- Control flow: `If` executes **both** branches eagerly then selects with `where` (or python if shapes differ) :541-556.

**torch compat** (`tinygrad/nn/torch.py` :1-5): this is *not* a torch.nn shim. `import tinygrad.nn.torch` just loads `extra/torch_backend/backend.py` and raises "torch frontend not in release" if missing from the git checkout.
- `extra/torch_backend/backend.py` (790 lines) registers tinygrad as a **torch.compile backend**: registers a `torch` privateuse1 device named `"tiny"` (`torch.utils.rename_privateuse1_backend("tiny")` :53, `_register_device_module` :54, generates tensor methods :55), wraps tinygrad Tensors in a C++ extension (`wrapped_tensor.cpp` :20, wrap/unwrap :32-45).
- Implements ~300 aten ops as lambdas over tinygrad `Tensor` methods (`tiny_backend` dict :569+; in-place ops use `replace` for fusion :564-567; explicit autograd impls where needed, e.g. `_pad_circular` custom `torch.autograd.Function` at backend.py:767-777 region).

## engine package

- `tinygrad/engine/__init__.py` is **completely empty** (0 lines). `TinyJit` is exported via `from tinygrad.engine.jit import TinyJit` in `tinygrad/__init__.py:6`.
- There is **no** `ExecItem`/`ScheduleItem` in this version (that's the pre-UOp API). Scheduling now runs on `UOp`s: `Ops.LINEAR` / `Ops.CALL` / `Ops.PROGRAM` / `Ops.COPY` / `Ops.CUSTOM_FUNCTION` ("graph", "encdec", "hcq", "validate") — exec dispatch table `pm_exec` at `tinygrad/engine/realize.py:256-263`.
- A `Program` class still exists but as a type-only generic runtime protocol (`tinygrad/device.py:328-331`); `Compiled` device class holds `runtime_t`, `graph`, `renderers` (`device.py:341-345`).

## TinyJit internals

`tinygrad/engine/jit.py`. `JIT` env/ContextVar defaults **on** (1) — `tinygrad/helpers.py:233`. `TinyJit(fxn, prune=False)` supports both `@TinyJit` and `@TinyJit(prune=True)` via overloads :290-294; returns `_TinyJit` :220.

**Call-count state machine** (`_TinyJit.__call__` :241-287):
1. **cnt=0 (first call, "jit ignore")** — runs `fxn` eagerly :244-249, realizes model params from the return value :249.
2. **cnt=1 (capture)** — :250-277. Checks no nested JIT via global `capturing` list :253-255 (from `engine/realize.py:127`). Runs `fxn`; every `Tensor.realize`/schedule inside hits `create_linear_with_vars` in `tinygrad/schedule/__init__.py:198-200` which, when `capturing` is non-empty, diverts the LINEAR into `capturing[0].add_linear(linear, var_vals)` **instead of executing** (returns an empty LINEAR, so the eager call produces no kernels). All captured LINEARS are concatenated into one `big_linear` :265. Then `jit_lower` :66-75: substitutes each input buffer UOp with a `PARAM` slot :70, `memory_plan_rewrite` :71, `compile_linear(beam=JITBEAM or BEAM)` :72, `graph_split_rewrite` :73 (batches consecutive kernels into device-native graphs via `Ops.CUSTOM_FUNCTION "graph"`; batch size starts at `JIT_BATCH_SIZE`=32 and doubles each flush :32-59). Result wrapped in `CapturedJit` :276 and **executed once immediately** :277.
3. **cnt≥2 (replay)** — :278-284. Python `fxn` is *never called again*. Validates arg names and per-input `(view-uop, variable-set, dtype, device)` :281-283, then `self.captured(input_uops, var_vals)`.

**`CapturedJit`** :162-198 — stores `ret` (the exact python object returned at capture), the linked linear (`link_linear` cached_property :169-170), `expected_names`, `expected_input_info`. `__call__` :184-188 copies inputs that are also *written* by the graph (`_written_uops` :174-182, buffers that are call-outs but not call-ins) to fresh buffers (`_copy_input` :61-63) before `run_linear(..., jit=True)` :187 — this defeats memory-planner aliasing of inputs. Returns the **captured** `ret` object; its buffer is overwritten by the replay so callers see fresh values.

**Input handling** (`_prepare_jit_inputs` :200-218): inputs = positional/kwarg args that are `Tensor`s + tensors found in top-level list/tuple/dict containers (shallow, explicitly *not* recursive "to avoid grabbing model weights" :203-206). Requires real buffers (:208, `.clone()` if virtual), realizes unrealized :209, rejects duplicate inputs :213. Symbolic dims/`Variable`s are collected into `var_vals` and must match across calls :215-217, :282-283.

**Extras**: `prune=True` :268-271 splits kernels not transitively depending on inputs into a one-time linear (run once, e.g. buffer init). `held_bufs` :274 keeps buffers reachable from live tensors (like lazy `.grad` created during capture) so the memory planner can't suballocate them. `free_intermediates` :190-198 drops graph cache + deallocates written buffers (used for long-running inference). `reset()` :230. Pickle support via `__reduce__` :172, :235 (captured → `cnt=2` start :225). `.data()`/`.item()` during capture raises `JitError("cannot access tensor data during JIT capture")` (`tensor.py:465-469`). JIT return must contain only Tensors (`_check_no_non_tensor_return` :80-85).

## Training loop trace

Canonical example: `examples/beautiful_mnist.py`.

```python
@TinyJit
@Context(TRAINING=1)          # decorator order: TinyJit wraps Context
def train_step(self, X_train, Y_train) -> Tensor:
  opt.zero_grad()                                                        # :24, just sets param.grad=None
  samples = Tensor.randint(BS, high=X_train.shape[0])                    # :25
  loss = self(X_train[samples]).sparse_categorical_crossentropy(Y_train[samples]).backward()  # :26
  return loss.realize(*opt.schedule_step())                              # :27
```

Per step (steady state, cnt≥2):
1. **Python side (not jitted, recomputed):** `zero_grad` (O(1) None assignments), randint counter advance (`Tensor._next_counter`, `tensor.py:641-652` — the RNG counter buffer is assigned each step; the counter/seed buffers are baked into the captured graph as buffers, and the `BS` int becomes a `var_vals` entry — actually `Tensor.randint` size is python-int here so shapes are static).
2. **Jitted graph (captured once, replayed):** the forward pass (conv/relu/batchnorm/linear), `sparse_categorical_crossentropy` (log_softmax + nll loss), the backward pass (`backward()` :656-676 — `compute_gradient` from `mixin/gradient.py` produces grads as lazy UOps, assigned to `t.grad`), and **the entire optimizer step** — `schedule_step` builds `m`, `v`, bias-correction, update tensors and `param.assign(update)` (STORE into the param BUFFER, `tensor.py:434-463`). All of it is part of the single LINEAR compiled at capture.
3. **What changes between replays:** only `var_vals` (symbolic dims) and input buffer contents; weights/grads/optimizer-state buffers are internal (not PARAMs) — the replay rewrites them in place, and the *same* Tensor python objects (`loss`, model weights) keep their buffer identity, so `loss.item()` after the call reads the fresh value.
4. **What makes this work:** `TRAINING=1` Context required or `schedule_step` raises (`optim.py:45-47`); BatchNorm then computes batch stats + assigns running stats (`nn/__init__.py:43,55-58`) — those assigns are captured too, so running stats update inside the graph. `.item()`/`.data()` are outside the jitted function (they'd raise `JitError` inside capture, `tensor.py:467`).
5. **First call is eager, second captures** — so `train_step` produces kernels on call 1, captures on call 2 (and runs once), replays after. `@function` decorator on `Model.__call__` (`beautiful_mnist.py:18`, `tinygrad/function.py`) is an alternative compile/precompile path, independent of TinyJit.

## Surprises

- `nn.LayerNorm` is NOT implemented via `x.layernorm` over a manually computed mean/var; it uses the fused `Tensor.layernorm` op with `axis=(-N,...,-1)` (`nn/__init__.py:253,259`) — same prim as GroupNorm's reshape trick.
- `Embedding` gradient uses a **hand-written atomic-scatter UOp kernel** (only CPU/NULL + AMD), guarded by `USE_ATOMICS` env (`nn/__init__.py:307-367`); default is the naive one-hot-where-sum.
- Adam/AdamW/SGD/Muon are all configuration presets over exactly two engine classes, `LARS` and `LAMB` (`optim.py:80,138,145,92`) — "LAMB is just LARS trust ratio applied to Adam" (`optim.py:131`).
- Optimizer fusion (FUSE_OPTIM=1) literally concatenates every param and grad into one flat tensor, steps, then slices it back (`optim.py:48-53`).
- `safe_load` returns *lazy views* of a `disk:` tensor — loading is just header parsing + slicing; bytes are pulled per-weight by `load_state_dict`'s `.replace()`+realize.
- tinygrad ships a real torch **`.pth` deserializer** including torch's legacy/zip/tar pickle layouts (`state.py:260-352`), and a **torch.compile backend** that registers a whole privateuse1 "tiny" device.
- `TinyJit` returns the *captured* return object on every call — replay mutates its buffer rather than producing a new Tensor (`jit.py:184-188`).
- JIT is on by default (`JIT=1`), but TinyJit first call is always eager and second always captures, so `@TinyJit` functions are safe to call conditionally.
- There are no `nn.optim` LR schedulers and no `DataLoader` in `nn/`; `datasets.py` is just MNIST + CIFAR.

## Gaps

- No `Transformer`/`MultiheadAttention`/`GRU` in `tinygrad.nn` (only `LSTMCell`); attention blocks are duplicated per model file (gpt2, llama, minrf, etc.).
- No LR schedulers, no weight-norm/spectral-norm layers, no `Dropout` module in `nn/` (dropout exists only as a Tensor method gated on TRAINING, `tinygrad/mixin/rand.py:282-294`).
- ONNX: no `onnx_load` wrapper; external-data needs the original file path; `If` runs both branches; some ops NotImplemented (sparse Constant, ImageDecoder needs Pillow, antialias Resize).
- torch frontend requires a git checkout (`extra/`) and is a `torch.compile` backend, not an `import tinygrad.nn.torch as torch` drop-in.
- `engine/__init__.py` is empty — no curated engine exports; internal APIs (`CapturedJit`, `capturing` global list in `realize.py:127`) are importable implementation details.
- Optimizer `fused` mode bans `Muon` (assert :91) and changes m/v shapes (noted in ONNX Adam impl :1275); `FUSE_OPTIM` defaults to 0 so the fast path is opt-in.
