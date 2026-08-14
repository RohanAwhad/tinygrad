# 07 — DTypes, Multi-Tensor & LLM

Repo state: tinygrad master @ `95ca5081f` (Aug 2026, post-"new UOp" refactor). All paths relative to repo root.

## DType system

Core file: `tinygrad/dtype.py` (324 lines).

### DType class fields

`DType` is a frozen dataclass with metaclass `DTypeMetaClass` (dtype.py:44-49) that caches instances by constructor args (singleton guarantee). Fields (dtype.py:56-61):

| field | meaning |
|---|---|
| `priority: int` | upcast ordering (promo lattice) |
| `bitsize: int` | size in bits |
| `name: str` | the C type name (used directly in codegen) |
| `fmt: FmtStr\|None` | `struct` format char; None for bf16/fp8/void/weaks |

Derived properties/methods:
- `itemsize` = `(bitsize + 7) // 8` (dtype.py:63)
- `min` / `max` cached properties (dtype.py:70-77): ints from two's-complement range, floats ±inf, bool False/True
- `const(val)` canonicalizes Python values into cached constants; floats wrapped in `ConstFloat` to distinguish -0.0 from 0.0, NaN canonicalized to `math.nan` (dtype.py:78-83)
- `__lt__` orders by `(priority, bitsize, name, fmt)` (dtype.py:68)

**There is no `vec` field and no `PtrDType`/`ImageDType` in this version** — both were removed by the 2025/2026 DType refactor (verified by grep: zero hits for `ImageDType|PtrDType|\.vec` in `tinygrad/`). `DType` is now a flat class; the old `scalar()`, `ptr()`, image classes are gone. A vestigial `scalar()` still exists returning `self` (dtype.py:69).

### Full dtypes list

Definitions at dtype.py:113-134 (priority, bitsize, name, fmt):

| dtype | priority | itemsize | fmt | name (C type) | notes |
|---|---|---|---|---|---|
| `void` | -1 | 0 | None | "void" | no-value type, mostly for side-effect CALLs |
| `weakint` | 0 | 100 | None | "weakint" | virtual 800-bit type; position in promo lattice only, never realized |
| `bool` | 0 | 1 | `?` | "bool" | |
| `int8` | 1 | 1 | `b` | "signed char" | |
| `uint8` | 2 | 1 | `B` | "unsigned char" | |
| `int16` | 3 | 2 | `h` | "short" | |
| `uint16` | 4 | 2 | `H` | "unsigned short" | |
| `int32` | 5 | 4 | `i` | "int" | |
| `uint32` | 6 | 4 | `I` | "unsigned int" | |
| `int64` | 7 | 8 | `q` | "long" | |
| `uint64` | 8 | 8 | `Q` | "unsigned long" | |
| `_uint128` | 8 | 16 | None | "uint128" | internal only |
| `_uint256` | 8 | 32 | None | "uint256" | internal only |
| `weakfloat` | 9 | 100 | None | "weakfloat" | virtual 800-bit float |
| `fp8e4m3` | 10 | 1 | None | "float8_e4m3" | OCP |
| `fp8e5m2` | 11 | 1 | None | "float8_e5m2" | OCP |
| `fp8e4m3fnuz` | 10 | 1 | None | "float8_e4m3fnuz" | fnuz variant |
| `fp8e5m2fnuz` | 11 | 1 | None | "float8_e5m2fnuz" | fnuz variant |
| `float16` | 12 | 2 | `e` | "half" | |
| `bfloat16` | 13 | 2 | None | "__bf16" | fmt None → storage via `storage_fmt_for_dtype` |
| `float32` | 14 | 4 | `f` | "float" | |
| `float64` | 15 | 8 | `d` | "double" | |

Aliases (dtype.py:137-139): `half=float16`, `float=float32`, `double=float64`, `uchar=uint8`, `ushort=uint16`, `uint=uint32`, `ulong=uint64`, `char=int8`, `short=int16`, `int=int32`, `long=int64`.

Groupings (dtype.py:146-158): `fp8_ocp`, `fp8_fnuz`, `fp8s`, `floats`, `int8s/16s/32s/64s`, `uints`, `sints`, `ints`, `weaks`, `all`.

Classifiers (dtype.py:88-97): `is_float`, `is_int`, `is_unsigned`, `is_bool` (cached static methods). `finfo(dtype)` returns `(exponent, mantissa)` for floats (dtype.py:107-112).

### C type mapping

The `name` field **is** the C type emitted by codegen (e.g. "signed char", "__bf16", "half"). `storage_fmt_for_dtype` (dtype.py:277) picks the `struct` fmt for storage: `'H'` for bf16, `'B'` for fp8s, else `dtype.fmt`.

### truncate()

`truncate: dict[DType, Callable]` (dtype.py:290-294) maps each dtype to a Python-value truncator:
- `bool` → `bool`
- `float16` → `float_to_fp16` (struct-based round-trip, dtype.py:219-221)
- `bfloat16` → `float_to_bf16` (bit-twiddle RNE, dtype.py:223-227)
- each fp8 → `fp8_to_float(float_to_fp8(x))` (CUDA-fp8.hpp-derived conversions, dtype.py:229-275)
- int/float C types → `ctypes.c_<type>(x).value` generated via dict comprehension (dtype.py:293-294)

Used by `DType.const()` to canonicalize values, and by `Tensor._loadop`/storage conversions.

### Promotion & weak types

- `promo_lattice` (dtype.py:173-180) mirrors JAX's type promotion (JEP 9407), no complex support.
- `least_upper_dtype` (dtype.py:186-187) = min intersection of recursive parents.
- `from_py` (dtype.py:99-106) infers: bool→bool, float→weakfloat, int→weakint, lists→strong max dtype (bool checked before int since `isinstance(True, int)`).
- `strong_dtype`/`weak_dtype` (dtype.py:166-169) resolve weaks to `DEFAULT_FLOAT`/`DEFAULT_INT` env defaults (dtype.py:141-144).
- `can_lossless_cast` (dtype.py:194-211) — np-style `can_cast`.
- `sum_acc_dtype` (dtype.py:213-217) — unsigned→uint, int→int, float→`SUM_DTYPE` env (default float32).
- `bitcast(x, in_dtype, out_dtype)` scalar bitcast helper (dtype.py:296-300), itemsize must match.
- NumPy/torch interop: `_to_np_dtype`/`_from_np_dtype` (dtype.py:304-310), `_to_torch_dtype`/`_from_torch_dtype` (dtype.py:312-324); bf16/fp8 map to float32/uint8 respectively.

## Casting ops

`tinygrad/mixin/dtype.py` (139 lines) — `DTypeMixin`, mixed into `Tensor` and `UOp`-wrapping types. All ops are thin wrappers over UOp ops:

- `cast(dtype)` → `self._uop.alu(Ops.CAST, arg=dt)`; no-op if same dtype (dtype.py:33 in mixin — line 33: `return self if self.dtype == (dt:=to_dtype(dtype)) else self._wrap_uop(...)`)
- `bitcast(dtype)` → `Ops.BITCAST`; **refuses weak dtypes** (`RuntimeError("bitcast requires concrete dtypes")`, mixin/dtype.py:49); docstring notes itemsize mismatch rescales last axis
- `element_size()` → `dtype.itemsize` (mixin/dtype.py:61-62)
- `is_floating_point()` → `dtypes.is_float` (mixin/dtype.py:74)
- Convenience casts (mixin/dtype.py:76-139): `float()`→float32, `half()`→float16, `int()`→int32, `bool()`→bool, `bfloat16()`, `double()`, `long()`, `short()`

Symbolic-level cast folding lives in `tinygrad/uop/symbolic.py`: `pm_fold_cast_const` (symbolic.py:101), cast/bitcast of same dtype removed (symbolic.py:159), `b.cast(a).cast(b) -> b` when `can_lossless_cast` (symbolic.py:162), `cast(bool)` → `x != 0` (symbolic.py:165), lossless intermediate-cast fusion (symbolic.py:285-287), 64-bit→32-bit math demotion (symbolic.py:289-292).

## Multi-tensor / sharding

**Naming note:** classes `MultiLazyBuffer`/`MultiTensor` no longer exist (only a stale comment in renderer/nir.py:226). Multi-device is now entirely UOp-level via `UNSHARD`/`MSTACK`/`MSELECT`/`COPY`/`ALLREDUCE` ops.

### Syntax

- `Tensor.shard(devices, axis=None)` (tensor.py:560-574): creates the UOp via `self.uop.shard(devices, axis)`; requires `uop.device is not None`, errors if self is already multi ("can't shard a multi-device tensor"), `len(devices)==1` degenerates to `.to(device)`.
- `Tensor.shard_(devices, axis=None)` (tensor.py:576-580): in-place via `self.replace(...)`.
- `Tensor.shard_like(y)` (tensor.py:582-588): copies sharding (devices + axis) from another tensor.
- Core: `UOp.shard(devices, axis)` (ops.py:745-747) = `copy_to_device(devices)` then, if axis given, `_shard(axis, DEVICE range).unshard(axis)`.
- `_shard(axis, rng)` (ops.py:739-744): SHRINK `(rng*sz, rng*sz+sz)` on the axis; errors if `shape[axis] % dcount != 0` ("multi axis uneven"); scalars pass through.
- `unshard(axis, device_range)` (ops.py:671-683): `Ops.UNSHARD` node carrying `(value, *ranges)`, arg = sorted tuple of sharded axes. Range need not be DEVICE — a LOCAL range shards a kernel tile into per-thread fragments.
- `.sharding` property (ops.py:686-688): `((axis, RANGE), ...)` pairs; source of truth for shard bounds/counts.
- `.axis` (ops.py:696-732): computes effective single shard axis through ALU/STACK/RESHAPE/PERMUTE/EXPAND/REDUCE/SHRINK (SHRINK on the axis removes sharding; RESHAPE that "moves items between shards" raises).
- `mselect(i)` → `Ops.MSELECT` (ops.py:754); `copy_to_device` uses MSELECT + COPY + shrink (ops.py:749-753).

### Realize mechanics — `tinygrad/schedule/multi.py` (319 lines)

`multi_pm` PatternMatcher (multi.py:285-319) resolves UNSHARD-based values into per-device ops before scheduling:

- `param_to_multi` (multi.py:280-282): sharded PARAM → `UOp.param(...).unshard(axis)`.
- `alu_multi` (multi.py:83-101): all srcs sharded identically (peel UNSHARD), or whole-tile values take per-shard sub-view (`shard_subview`, multi.py:74-81: `_shard` along every sharded axis; EXPANDed scalar re-expands over shard shape); reshard fallback via `shard_srcs` (multi.py:50-72) normalizing srcs to local shards.
- `reduce_multi` (multi.py:103-119): axes fully reduced → `allreduce` (with `ALLREDUCE_CAST` bf16/fp16 fast path casting through a higher-precision local reduce); else piecewise with remaining sharding preserved. **"partial allreduce not supported for multi-axis sharding"** (multi.py:110).
- `reshape_multi` (multi.py:121-136): maps sharded axes through reshape; axis boundary must survive intact and stay divisible by shard count.
- `expand_multi` (multi.py:138-141), `pad_multi` (multi.py:143-148: only full-axis pads), `permute_multi` (multi.py:150-153: all permutes supported), `shrink_multi` (multi.py:155-177), `flip_multi` (multi.py:179-182: no flip on sharded axis), `stack_multi` (multi.py:184-196), `index_multi` (multi.py:198-218: contiguous or strided ownership patterns).
- `copy_multi` (multi.py:224-248): sharded→single device reconstructs by MSELECT + concat along axes (last to first); sharded→tuple device pads + ALLREDUCE(ADD).
- STORE patterns (multi.py:250-262): `store_after_multi` (dest.after(store)), `store_value_multi` (sharded value into unsharded dest → per-shard sub-view store), `store_dest_multi` (sharded dest: UNSHARD srcs peel, full-shape values sub-view).
- `passthrough_multi` (multi.py:264-266) for CAST/BITCAST/CONTIGUOUS/DETACH/CONTIGUOUS_BACKWARD and non-value-producing CALLs; `rewrite_into_function` (multi.py:268-278) rewrites FUNCTION bodies per-shard and re-wraps GETTUPLEs in UNSHARD.
- `replace_allreduce` (multi.py:28-41): BROADCAST copy expansion + MSTACK combine; COPY from multi to single → MSELECT(0); MSELECT∘MSTACK → direct element; shrink hoisted before MSTACK; MSELECT hoisted above movement ops. `handle_allreduce` (from schedule/allreduce.py) may run early if `LATE_ALLREDUCE=0` (multi.py:43-46).

### Interplay with allreduce — `tinygrad/schedule/allreduce.py` (65 lines)

`handle_allreduce` (allreduce.py:6-58): naive = MSELECT each device + copy + ALU-tree; otherwise choose **ALL2ALL** or **RING** algorithm when `ndev > 2` and numel > `RING_ALLREDUCE_THRESHOLD` (default 256_000) and env `ALL2ALL`/`RING` ≥ thresholds; chunks into ndev pieces, reduce-scatter then allgather, reassemble with pad+usum. `create_allreduce_function` (allreduce.py:60-65) wraps in a precompiled FUNCTION.

## LLM module

Files: `tinygrad/llm/{model,gguf,cli,serve}.py`, `__main__.py`, `chat.html` (42 lines).

### Model classes — `tinygrad/llm/model.py` (452 lines)

- `TransformerConfig` frozen dataclass (model.py:46-75): num_blocks, dim, hidden_dim, n_heads, n_kv_heads, norm_eps, vocab_size, head_dim, rope_theta, rope_dim, v_head_dim, max_context, qk_norm, num_experts(_per_tok), norm_topk_prob, q_lora_rank, kv_lora_rank, shared_expert_dim, ssm_layers, attn_output_gate, ssm (SSMConfig), shared_expert_gate, leading_dense_blocks, dense_hidden_dim, routed_scaling_factor, qkv_bias, expert_bias.
- `SSMConfig` (model.py:37-44): conv_kernel, state_size, group_count, time_step_rank, inner_size, kda.
- `ExpertWeights` (model.py:15-21): 3D weight `(num_experts, out, in)` Linear; `__call__(sel, x)` indexes experts by selection.
- `FFNBlock` (model.py:77-139): RMSNorms + dense or MoE FFN (router `ffn_gate_inp`, `ExpertWeights` gate/up/down, optional shared expert with sigmoid gate; `pairwise_topk` selection at model.py:29-35, optional expert bias probs). `__call__` wraps `_run` in `@function(precompile=True, allow_implicit=True)` (model.py:135-139) so weights are implicit buffers unpacked from GGUF on the fly.
- `TransformerBlock` (model.py:141-192): GQA attention, qk_norm support, attn_output_gate (qwen35 style), RoPE via `apply_rope` (model.py:23-27) + `precompute_freqs_cis` (model.py:9-13); KV cache write uses `cache_kv.uop.after(...store(...))` (model.py:172) because `@function` doesn't support state mutation well; causal mask built with `triu(start_pos+1)` gated on `resolve(T != 1)`.
- `MLATransformerBlock` (model.py:194-239): DeepSeek-style MLA with q_lora_rank/kv_lora_rank, compressed c_kv cache, no softmax-scale, hand-rolled attention matmul.
- `GatedDeltaNetBlock` (model.py:241-306): linear-attention/SSM block (Kimi-K2 / Qwen3.5 hybrid); recurrent + conv state; T==1 only (model.py:263); state stored via `.uop.after()`; full state reset on divergence (`_state_reset_ops`, model.py:299-301).
- `Transformer` (model.py:308-452): builds `self.blk` list picking block class per layer (leading dense blocks use dense_config; SSM layers per `ssm_layers` mask); token_embd Embedding, output_norm RMSNorm, output Linear; two specialized JITs — `prefill_jit` and `rollout_jit` selected on `resolve(tokens.shape[1] != 1)` (model.py:321-335).
- **`forward`** (model.py:326-332): embeds → blocks → output projection on last token only → **Gumbel-max sampling**: `argmax(logits/temp - log(-log(uniform)))` — sampling baked into the graph, no separate Sampler class.
- `from_gguf` (model.py:337-418): loads GGUF → casts all state to float16 unless `HALF=0` (model.py:344) → ties output.weight to token_embd if absent → per-arch key remapping (qwen35/qwen35moe/glm4moe `post_attention_norm`→`ffn_norm`, kimi-linear state surgery merging q/k/v into `attn_qkv`, model.py:358-368) → RoPE weight permute from interleaved to half-split layout (model.py:376-387) → builds TransformerConfig from kv → `nn.state.load_state_dict(..., realize=False)`; optional `REALIZE=1` env materializes params (model.py:415-417).
- `generate` (model.py:431-452): **symbolic chunked generation** — `UOp.variable("start_pos", 0, max_context-1)` and `"toks"` (1..chunk_size, default 32; forced 1 for recurrent models) bound per step (`v.bind`, model.py:445); prompt padded to max_context, sliced `t[:, sp:sp+nt]`; yields tokens as a Python generator (chat CLI drives it); `get_start_pos` reuses cache prefix (recurrent models: only when tokens extend the cached prefix, model.py:423-429).
- `warmup` (model.py:420-421): two generate steps to compile JITs.

### GGUF — `tinygrad/llm/gguf.py` (176 lines)

- Native ggml types (gguf.py:16-17): f32, f16, i8, i16, i32, i64, f64, bf16 → `bitcast`.
- Quantized types (gguf.py:20-21, 29-32): Q4_0(2), Q4_1(3), Q5_0(6), Q5_1(7), Q8_0(8), Q4_K(12), Q5_K(13), Q6_K(14), IQ3_XXS(18), IQ3_S(21), IQ2_S(22), IQ4_XS(23), MXFP4(39), Q1_0(41) — each dequantized **as tinygrad graph ops** (`ggml_data_to_tensor`, gguf.py:23-119); IQ formats use precomputed grids from `tinygrad.runtime.autogen.ggml_common` (gguf.py:44, `_ggml_iq_grid` gguf.py:10-13).
- Parsing: `TensorIO` (nn/state.py:8) wraps the file as a uint8 Tensor streamed via `io.BufferedReader` (gguf.py:135); GGUF v2/v3 magic check (gguf.py:137); kv + tensor infos + alignment read (gguf.py:139-146); state_dict built lazily as reshaped slices of the file tensor (gguf.py:148).
- Multi-part splits: `_gguf_split_paths` (gguf.py:151-155) matches `-00001-of-NNNNN.gguf` naming; `gguf_load` (gguf.py:157-176) merges parts when given a path (Tensor input can't merge).

**No runtime quantization** — dequantize-only. Quantization choice is baked into the GGUF file the user downloads; the CLI menu itself is curated by quant (cli.py:76-94).

### CLI — `tinygrad/llm/cli.py` (203 lines)

- `SimpleTokenizer` (cli.py:11-74): pure-Python GGUF tokenizer from kv (`from_gguf_kv`, cli.py:40-47) — GPT-2 byte-level BPE decoder, unicode category regex ranges, greedy byte-pair merge encode; presets: llama3, llama-v3, llama-bpe, qwen2 (qwen35 aliases), olmo, kimi-k2, tekken, glm4 (cli.py:14-16).
- `models` dict (cli.py:76-94): ~17 presets (llama3.2 1b/3b, llama3.1 8b, qwen3 0.6b→30b-a3b, qwen3.5, qwen3.6, olmoe, moonlight, glm-4.7-flash) — all HuggingFace GGUF URLs.
- Args (cli.py:133-139): `--model/-m` (preset or local path), `--max_context` (default 4096), `--serve [PORT]` (default 8000), `--warmup`, `--benchmark [COUNT]` (tok/s via `Timing`).
- `FallbackTemplate` (cli.py:96-128): minimal jinja2-compatible chat template if jinja2 missing; real jinja2 used when `tokenizer.chat_template` present (cli.py:152-163), with `tojson`/`raise_exception`/`strftime_now` globals.
- Weight fetching: `fetch(models.get(args.model, args.model))` (cli.py:142) → `helpers.fetch` (helpers.py:462-487): URL hash-named cache in downloads dir, 16KB chunks, progress bar, optional sha256 check, `DISABLE_HTTP_CACHE` env; local paths (starting `/` or `.`) pass through (helpers.py:465).
- Chat loop (cli.py:189-201): prompt → template.render → encode → `model.generate(ids)` → incremental UTF-8 decoder streaming to stdout.

### Server — `tinygrad/llm/serve.py` (167 lines)

- `LLMServer(TCPServerWithReuse)` (serve.py:164-167) + `Handler(HTTPRequestHandler)` (serve.py:63-163): OpenAI-compatible `/v1/chat/completions` (POST) and `/v1/models` (GET); any other GET serves `chat.html`.
- Streaming SSE chunks: role delta, `content`/`reasoning_content` via `StreamRouter` (serve.py:35-61) which detects `<think>` blocks and `<tool_call>` regions; tool calls parsed from Hermes-JSON or XML format (`parse_tool_call`, serve.py:10-25) and emitted as OpenAI tool_calls deltas (serve.py:100-111).
- Non-stream mode aggregates chunks into `message` + `finish_reason` (serve.py:146-160); usage stats optional (serve.py:142-143, 114-116).
- Context-length overflow → 400 `context_length_exceeded` (serve.py:134-138).
- `chat.html` (42 lines): single-file dark-mode UI posting SSE to `/v1/chat/completions`, renders `reasoning_content` in gray (chat.html:34-36).

## Symbolic shapes primer

- `sint = int|UOp` (uop/ops.py:1773) — every Tensor shape/axis is `sint`; concrete ints auto-promote to CONST UOps in ops. A Tensor shape can thus contain any UOp expression (e.g. `start_pos+T`).
- The old `Variable` class is gone: `Variable = UOp` (ops.py:1774) and `tinygrad.Variable = UOp.variable` (tinygrad/__init__.py:9).
- `UOp.variable(name, min_val, max_val, dtype=weakint, multiple_of=1)` (ops.py:975-977): creates an ALU-addrspace `Ops.PARAM` with range constraints — a symbolic unknown.
- `.bind(val)` (ops.py:982-987): asserts value within `[vmin, vmax]` and divides `multiple_of`; returns `Ops.BIND`.
- `.unbind()/.unbind_all()` (ops.py:988-992) recover `{PARAM: val}` dicts; `.variables()` (ops.py:994-997) lists PARAMs + DEVICE ranges.
- Range info flows everywhere: `vmin/vmax` bounds drive simplification — e.g. `index_multi` resolves sharded indexing by checking `local.vmin >= 0 and local.vmax < shard_sz` (multi.py:207), and symbolic rules fold `x < c` via `lt_folding` (symbolic.py:186-190), `ALu/variable min==max -> CONST` (symbolic.py:248-249).
- Canonical usage (llm/model.py:433-446):
  ```python
  v_start_pos = UOp.variable("start_pos", 0, self.max_context-1)
  v_toks = UOp.variable("toks", 1, chunk_size)
  sp, nt = v_start_pos.bind(start_pos), v_toks.bind(n_toks)
  out = self(t[:, sp:sp+nt], sp, temp)  # symbolic shapes: slices by bound PARAMs
  ```
  One compiled kernel serves all `(start_pos, n_toks)` bindings — this replaces the old "Variable+reshape to size 1" trick.

## Surprises

- **No `PtrDType`, `ImageDType`, `vec` field** — the DType refactor flattened everything; image support now lives behind `IMAGE` env/`IMAGE` helper import (symbolic.py:6) not a dtype class.
- **Gumbel-max sampling is inside `Transformer.forward`** (model.py:331-332) — there is no separate `Sampler` class and no post-processing sampling; `temperature` is a Tensor arg.
- **Dequantization is lazy graph code** — GGUF quantized weights are never converted to float arrays; each Q4_K etc. is a graph of shifts/masks/grid-indexing executed inside the JIT'd forward (gguf.py:46-118). Weights stay on-disk as one big mmap-like Tensor; `REALIZE=1` is opt-in (model.py:339).
- **KV cache writes avoid `assign`** — the commented-out `self.cache_kv[...].assign(...)` (model.py:176-178) shows the `@function` API can't express in-place state; they use `Tensor(cache.uop.after(store))` instead (model.py:172).
- **Two JITs per model** (`prefill_jit`/`rollout_jit`, model.py:323-324) instead of specializing on shape; `resolve(T != 1)` gates the causal mask.
- **Multi-axis sharding exists in UOp land** (`unshard` accepts axis tuples, ops.py:671-683) but many rules (reduce_multi partial, copy, shrink fallback) still only fully support single-axis; `shard_` public API is single-axis.
- **Tokenizer is a hand-written reimplementation** of GGUF BPE (no sentencepiece/huggingface-tokenizers dependency), with presets for 8 families.
- **`function(precompile=True, allow_implicit=True)`** (model.py:135) is what lets model weights be captured as implicit buffers rather than explicit args — the GGUF "unpack on the fly" design.

## Gaps

- No model-side quantization (no GGUF writer/quantizer); only dequantize-on-load. No fp8/other runtime quant paths in llm/.
- No batched/multi-user inference in serve.py (single sequential generate loop).
- `Tensor.shard_`/`shard` don't expose multi-axis sharding, though UOp supports it.
- `SimpleTokenizer` has no add-token API; training/tokenizer modification unsupported.
- `DType.itemsize` for weaks is 100 (bitsize 800 → 100 bytes) — weak dtypes leak into itemsize unless `element_size()` guards (mixin/dtype.py:61).
- `float64` max promo parent is itself; no complex dtypes (explicitly "we don't support complex type", dtype.py:172).
