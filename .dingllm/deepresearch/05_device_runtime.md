# 05 — Device & Runtime

Scope: device abstraction (`tinygrad/device.py`), kernel launch path (`tinygrad/engine/realize.py`), all runtime backends (`tinygrad/runtime/ops_*.py`), graph capture, compiler infrastructure, kernel/binary caching, env vars. All claims cite `file:line`, verified against actual file contents. No web access used.

## Device abstraction (class structure, file:line)

### `_Device` — singleton registry (`tinygrad/device.py`)
- `ALL_DEVICES = ["METAL", "AMD", "NV", "CUDA", "QCOM", "CL", "CPU", "DSP", "WEBGPU"]` — `device.py:14`
- `class _Device` — `device.py:15`:
  - Backends are **discovered by globbing** the runtime dir: `self._devices = [x.stem[len("ops_"):].upper() for x in (pathlib.Path(__file__).parent/"runtime").iterdir() if x.stem.startswith("ops_")]` — `device.py:17`
  - `_canonicalize` strips `:0` suffix and upper-cases the base — `device.py:20`
  - `get_class` dynamically imports `tinygrad.runtime.ops_{x}` and finds the class whose name (lowercased) is `{x}device` — `device.py:28-31`
  - `__get_canonicalized_item` is `@functools.cache`d → **device objects are singletons per canonical name** — `device.py:32-37`
  - `ALLOW_DEVICE_USAGE` gate: only DISK/TINYFS/NPY/PYTHON allowed when disabled — `device.py:25`
- Singleton instance: `Device: _Device = _Device()` — `device.py:56`
- `atexit.register(lambda: [Device[dn].finalize() for dn in Device._opened_devices])` — `device.py:57`
- Default device selection: `DEV.device or self._select_device` — `device.py:44`; `_select_device` asserts no deprecated `GPU=1`/`CPU=1` style vars (`device.py:48-50`), then yields the first available device and **writes `DEV` into `os.environ` for spawned children** — `device.py:51-55`
- `Device.DEFAULT` is a read-only property; setting raises (use `Context(DEV=...)` or `DEV.value = ...`) — `device.py:45-46`
- `canonicalize_device()` (module-level, plural) — `device.py:59-61`

### Profiling dataclasses (`device.py:65-75`)
`ProfileDeviceEvent`, `ProfileProgramEvent`, `ProfileGraphEntry`, `ProfileGraphEvent` (frozen dataclasses extending `ProfileEvent`). `Compiled.profile_events` initialized with a fake CPU device entry — `device.py:334`.

### `BufferSpec` (`device.py:79-86`)
Frozen dataclass: `uncached, cpu_access, host, nolru, external_ptr`. (Note: there is **no** `DeviceSpec` — the spec dataclass is `BufferSpec`.)

### `Buffer` (`device.py:101-216`)
- Holds `device, size, dtype, options, offset`; `_bufs: dict[str, Any]` maps device→opaque handle — `device.py:103-107`
- Views: `base`-buffer chains with `offset`, `allocated_views` refcounting — `device.py:117-120, 151-154`
- `allocate()` calls `Device[self.device].allocator.alloc(self.nbytes, self.options)` and updates `GlobalCounters.mem_used(_per_device)` — `device.py:143-161`
- `deallocate()` — `device.py:162-174`; `__del__` uses `@suppress_finalizing` — `device.py:189-190`
- `as_memoryview()` zero-copy only via `allocator._as_buffer`; otherwise round-trips through a `PYTHON` buffer and `copy_from` — `device.py:194-201`
- `copy_from(src)` builds a `LINEAR` uop with `Ops.LINEAR` and runs it — `device.py:206-213`; `view()` — `device.py:214-216`
- `MultiBuffer` (multi-device) — `device.py:88-99`
- Pickle support via `__reduce_ex__` (uses `pickle.PickleBuffer`, protocol 5+) — `device.py:175-182`

### `Allocator` interface (`device.py:221-247`)
- `__init__(dev, supports_copy_from_disk=True, supports_transfer=True)` — `device.py:222-225`
- Implemented-by-runtime methods: `_alloc`, `_free`, `_copyin(dest, src:memoryview)`, `_copyout(dest:memoryview, src)`, `_map`, `_unmap`, `_offset`, `_transfer` (optional, commented), `_encode_decode` (optional) — `device.py:238-247`
- `alloc()` wraps `_alloc` and re-raises `MemoryError` with device usage info — `device.py:227-231`

### `LRUAllocator` (`device.py:249-269`)
- `self.cache: dict[tuple[int, BufferSpec|None], Any]` — freelist keyed by **(size, options)** — `device.py:254-255`
- `alloc()` pops from cache, on OOM calls `free_cache()` and retries — `device.py:257-262`
- `free()` appends to cache when `LRU` env is set and buffer is not `nolru`/`external_ptr` — `device.py:267-269`

### `DepsTracker` (`device.py:271-297`)
Tracks per-base-buffer (offset, end, dep) ranges in write/read maps; used for graph dependency scheduling — `device.py:271-297`.

### `Compiler` + `TinyELF` (`device.py:301-326`)
- `Compiler.__init__(cachekey)` — cachekey only kept if `CCACHE` — `device.py:304`
- `compile_cached(src)`: sqlite diskcache lookup by `(cachekey, src)`; compiles and stores on miss; `ASSERT_COMPILE` env forces a miss to be an error — `device.py:306-311`
- `TinyELF` dataclass: `lib: bytes, name, target, signature` (tuples of `(name, slot, dtype, shape)`) — `device.py:314-320`; `iter_sig` yields packed `(offset, dtype)` for scalar vars — `device.py:322-326`

### `Program` / `Compiled` (`device.py:328-389`)
- `Program.__call__(*bufs, global_size, local_size, vals, wait=False) -> float|None` — the kernel-launch interface every backend implements — `device.py:329-331`
- `Compiled.__init__(device, allocator, renderers, runtime, graph=None, arch=None)` — `device.py:341-345`
- `renderer` property → `_select_renderer()`: picks by `DEV.target(dev)` with `arch`; asserts no deprecated `{DEVICE}_{RENDERER}=1` vars — `device.py:360-365`
- `runtime(obj: TinyELF) -> Program` — `device.py:355`
- `count()`, `synchronize()`, `finalize()`, `_at_profile_finalize()` — `device.py:367-389`
- PROFILE finalize: pickles `cpu_events + Compiled.profile_events + Buffer.profile_events` to `temp("profile.pkl")` and launches the viz — `device.py:391-402`
- `enumerate_devices_str()` — `device.py:404-427` (prints interfaces and renderers per device, runs a tiny matmul per renderer)

## Backend inventory (`tinygrad/runtime/ops_*.py`)

17 backends. LOC from `wc -l`.

| File | Backend | Kernel language | Buffer/copy semantics | Dependencies | LOC | Notes |
|---|---|---|---|---|---|---|
| `ops_amd.py` | AMD | raw PM4 packets (compute), SDMA copy packets; HIF/HIP/AMD-LLVM renderers | `_copyin/_copyout/_transfer` via HCQ SDMA queues with batched host staging buffers | ctypes; autogen `kfd,hsa,sqtt,amdgpu_kd,amdgpu_drm`; `support.hcq, elf, am.amdev, system, usb, memory, amd` | 1107 | The flagship raw-driver backend. 3 ifaces (`KFDIface, PCIIface, USBIface` + mocks, `ops_amd.py:945`); AQL queues when multi-XCC (`:989`); SQTT shader tracing (`:1024-1032`) and PMC counters (`:1007-1022`) profiling; scratch/tmpring sizing (`:1060-1091`); `AMD_DISABLE_SDMA` (`:1053-1058`) |
| `ops_nv.py` | NV (open driver) | raw NV method/FIFO commands (QMD kernel descriptors, semaphores); CUDARenderer/PTX/NVCC/NAK renderers | compute GPFifo + separate NVCopyQueue (DMA) via `_transfer` | ctypes; autogen `nv_570/580/610, mesa`; `support.hcq, elf, nv.nvdev, system` | 848 | Talks to `nv_570` module by default (`:20`); builds QMD v3/v5 structs (`:44-76`); GPFifo rings with work-submit tokens (`:363, 643-666`); PMA profiling (`:638-639`); Blackwell `sm_120` arch mapping (`:632`) |
| `ops_cuda.py` | CUDA | PTX/SASS via driver API `cuModuleLoadData` | `_copyin` via pinned host mem + async HtoD, `_copyout` via sync DtoH, `_transfer` via DtoD + events | ctypes; autogen `cuda`; `support.compiler_cuda` (pretty_ptx), `support.c` | 134 | Simplest mature GPU backend. LRUAllocator with pending_copyin deferred frees (`:80-81,129`); peer-access enable (`:108-115`); `CUDAGraph` wired at `:121`; MOCKGPU passthrough (`:11,61`); arch `sm_{major}{minor}` (`:122`) |
| `ops_cl.py` | CL (OpenCL) | OpenCL C → binary via `clBuildProgram` | `_copyin` via `clEnqueueWriteBuffer` (keeps src alive in `pending_copyin`), `_copyout` via `clEnqueueReadBuffer`+finish | ctypes; autogen `opencl`; `support.c` | 130 | `CLCompiler` caches binaries under key `compile_cl_{md5(device_name+driver_version)}` (`:118`); image2d-from-buffer support with pitch alignment in arch (`:121-123`); OSX timing ratio hack `125/3` (`:13-14`) |
| `ops_cpu.py` | CPU | native machine code (C→clang→ELF→`jit_loader`; also LVP LLVM, X86 asm) | HCQ device: ring buffer + worker thread, `sem_post`/spin wait; `_as_buffer` zero-copy mmap | ctypes, mmap; autogen `libc`; `support.hcq, elf` | 221 | CPU is an HCQ device with its own "hardware queue" emulated by a daemon thread consuming a ring (`:46-56, 86-94`); signal/wait/timestamp/quit/worker are tiny compiled kernels (`:22-45, 192-194`); macOS MAP_JIT + `pthread_jit_write_protect_np` (`:122-130`); renderers: `Clang, CPULLVM, LVP, X86` (`:179`) |
| `ops_disk.py` | DISK | none (storage) | mmap'd file; `_copyout_sharded` streams with io_uring async reads | ctypes, mmap; autogen `io_uring, libc`; `_posixshmem` | 141 | `DISK:path` device; `shm:` prefix uses `shm_open` (`:26-29`); io_uring SQ/CQ ring mapped manually (`:48-69`); O_DIRECT + ftruncate (`:31-33`); refcounted open/close (`:19-47`) |
| `ops_dsp.py` | DSP (Hexagon) | Hexagon C via clang (`--target=hexagon -mcpu=hexagonv65 -mhvx=v65`) | FastRPC `remote_arg` dma-fds; HAP_mmap of ION fds | ctypes; autogen `qcom_dsp, libc`; subprocess clang+lld | 297 | Custom `DSPRenderer` entry wrapper with `HAP_power_set`/DCVS TURBO (`:36-53`); ION allocator (`:86-104`); 16-buffer max (`:72`); `MOCKDSP` env for testing (`:88`); links with custom 4k-aligned linker script (`:110-119`) |
| `ops_hip.py` | HIP | HIP runtime API (`hipModuleLoadData` on compiled HSACO) | `_copyin` sync `hipMemcpy` H2D, `_copyout` D2H after `synchronize` | ctypes; autogen `hip`; `support.c` | 70 | Thin; `hipGetDeviceProperties.gcnArchName` is the arch (`:15`); event-pair timing on `wait=True` (`:49-57`); LRUAllocator; no graph |
| `ops_metal.py` | METAL | Metal Shading Language → MTLB via private `MTLCodeGenServiceBuildRequest` | `_copyin/_copyout` via `_as_buffer` zero-copy memcpy (StorageModeShared), `_transfer` via blit encoder + timeline event | ctypes; `support.objc`; autogen `metal`; DLL `MTLCompiler`/`CoreGraphics` | 192 | Metal is *not* HCQ. Command buffers per kernel; shared event timeline for cross-device transfer (`:173-185`); `MetalGraph` unless virtualized GPU (`:48-49`); arch from `enum_MTLGPUFamily` (`:41,50`); disassembler via applegpu (`:104-112`) |
| `ops_npy.py` | NPY | none | `np.empty` byte buffers, `_as_buffer` zero-copy | numpy | 11 | Trivial numpy-backed device |
| `ops_null.py` | NULL | any (emulates all renderers) | no-op; copyout raises unless `NULL_ALLOW_COPYOUT` | — | 57 | `NullRenderer` emits **AMD assembly** via `assemble_linear` (`:14-17`); registers every `Renderer` subclass for renderer testing (`:55-56`); `NullGraph` fakes profile events (`:33-49`) |
| `ops_python.py` | PYTHON | pickled uops (b64), interpreted | bytearray memoryviews | stdlib only | 239 | Pure-python uops interpreter ("the living definition of uops", `:2-4`); per-device WMMA/tensor-core emulation (METAL/AMD/CUDA layouts, `:137-193`); `PythonRenderer` remaps arch → device for TC testing (`:209-221`) |
| `ops_qcom.py` | QCOM (Adreno) | kgsl CP packets (TYPE4/TYPE7); QCOMCL/IR3 renderers | HCQ; `CP_WAIT_REG_MEM`-based waits; `timestamp_divider=19.2` (19.2MHz clock) | ctypes; autogen `kgsl, mesa`; `support.hcq, system` | 415 | Adreno a630 focus (IR3); `dcache_flush` kernel built on CPU device (`:19-28`); `CP_EVENT_WRITE` signal, `CP_REG_TO_MEM` timestamp (`:83-96`); kgsl `IOCTL_KGSL_GPU_COMMAND` submit (`:117-120`) |
| `ops_rdma.py` | RDMA | none (NIC) | RDMA copies between peer groups via Mellanox QP rings | ctypes, mmap; autogen `mlx5`; `support.hcq, system, memory, mlx.mlxdev` | 106 | ConnectX-5 (`vendor=0x15b3, devices=0x101b`, `:51`); `RDMACopyQueue.copy` builds send/receive WQEs (`:28-37`); used automatically by `HCQAllocator._transfer` when peer groups differ (hcq.py:630) |
| `ops_tinyfs.py` | TINYFS | none (network store) | `LOAD/STORE/INFO/CHUNK_OUT` protocol over TCP | socket, asyncio | 128 | Content-addressed blob store client; async parallel chunk copyout with connection pools (`:57-72, 108-125`); `TINYFS_ENDPOINT/TINYFS_TIMEOUT` env (`:6-7`) |
| `ops_webgpu.py` | WEBGPU | WGSL | `wgpuQueueWriteBuffer` copyin; copyout via MapRead staging buffer | ctypes; autogen `webgpu`; `support.c` | 221 | Uses WGPU C API (dawn/wgpu-native); async→sync adapter via `wgpuInstanceWaitAny` (`:23-43`); re-creates pipeline/bind-group per launch (`:74-107`); timestamp query timing (`:112-146`); `WEBGPU_BACKEND` env (`:169`) |

Maturity indicators: `ops_cuda/cl/hip/npy/null/python` are small, stable, feature-complete. `ops_amd/nv/qcom/rdma/cpu` are large active works — full HCQ semantics, profiling (SQTT/PMC/PMA), recoverable faults (`can_recover`, hcq.py:422), PCIe+USB interfaces, firmware loading. `ops_dsp` and `ops_webgpu` are mid-size with visible TODO/limit notes. `ops_tinyfs/disk` are specialized storage backends.

## Kernel launch path (`tinygrad/engine/realize.py`)

**Important**: the legacy `ExecItem`/`ScheduleItem` classes do not exist in this tree (`rg ExecItem|ScheduleItem → 0 hits`). The modern path operates on a `LINEAR` UOp graph of `CALL` nodes.

- `run_linear(linear, var_vals, input_uops, update_stats, jit, wait)` — `realize.py:276-280`; non-jit path runs `link_linear(compile_linear(...))` first.
- `compile_linear` — `realize.py:267-272`: rewrites with `pm_validate` (optional CPU validation), `pm_beam` (BEAM search), `pm_compile` (SINK→PROGRAM via `to_program`), then `hcq_compile` if `HCQ2=1` (imports `tinygrad.runtime.support.hcq2` at `realize.py:265`), then `pm_optimize_local_size`.
- `pm_exec` pattern matcher — `realize.py:256-263` — dispatches each `CALL` by its body op:
  - `Ops.COPY` → `exec_copy` (`:154-165`): prefers `allocator._transfer` (same backend family), then `copy_from_disk` (io_uring sharded path, ≥4096 bytes), then zero-copy `_copyout`, else `_copyin`.
  - `Ops.PROGRAM` → `exec_kernel` (`:167-177`): resolves buffers, `get_runtime(device, ast)`, computes launch dims via `ast.arg.launch_dims(var_vals)`, calls `rt(*bufs, global_size, local_size, vals, wait=...)`. `unwrap_multi` splits `MultiBuffer` per device and injects `_device_num` var (`:145-152`).
  - `CUSTOM_FUNCTION "encdec"` → `exec_encdec` (`:190-195`); `"graph"` → `exec_graph` (`:197-200`); `"hcq"` → `exec_hcq` (`:202-226`, hcq2: patches input addr table, waits with `HCQDEV_WAIT_TIMEOUT_MS`, collects per-kernel profile signals); `"validate"` → `exec_validate` (CPU golden run + `np.testing.assert_allclose`, `:179-188`).
- `track_stats` — `realize.py:49-81`: PROFILE events, kernel_count/ops/mem accounting, DEBUG≥2 GFLOPS print.
- `optimize_local_size` — `realize.py:83-107`: if a program lacks explicit local_size and the renderer `has_local`, it **auto-tunes** workgroup size by timing candidates (`local_size_cache` keyed by `prg.key`), restricted to `MAX_WORKGROUP=1024`.
- `time_call` — `realize.py:282-290`: single-call timing with optional L2 clear (`invalidate_caches` or a dummy 1024×1024 matmul).

## Graph capture (`tinygrad/runtime/graph/`)

Graph capture bakes a whole `LINEAR` graph into one driver-level replayable object. Base classes in `tinygrad/engine/jit.py`: `GraphRunner` (`jit.py:89`) and `MultiGraphRunner` (`jit.py:155`); selection + batching driven by `JIT_BATCH_SIZE` (`jit.py:73`).

- `cuda.py` (74 LOC): `CUDAGraph` — builds `cuGraph` of kernel nodes (`cuGraphAddKernelNode` with `CUDA_KERNEL_NODE_PARAMS_v1`, `cuda.py:24-26`) and memcpy nodes (`cuGraphAddMemcpyNode`, `:33-36`); `cuGraphInstantiate_v2` (`:40`). Per-launch updates: buffer pointers in pre-encoded c_args struct, var_vals, and launch dims, applied via `cuGraphExecKernelNodeSetParams` / `cuGraphExecMemcpyNodeSetParams` (`:47-68`). deps via `new_node` using `DepsTracker` (`:43-45`).
- `metal.py` (118 LOC): `MetalGraph` — encodes every kernel into an `MTLIndirectCommandBuffer` (ICB) once (`:16-24`), per-launch only re-binds changed buffer offsets + var_vals into a packed var buffer and `executeCommandsInBuffer` (`:56-99`). Known M1/M2 crash workaround `FIX_METAL_ICB` re-binds all pipelines with zero-size dispatches (`:84-88`); rejects ICB when a buffer offset would exceed 32 bits (`:113-118`).
- `hcq.py` (336 LOC): `HCQGraph` — the generic graph for all HCQ devices (AMD/NV/QCOM/CPU/RDMA). Allocates one kernargs buffer per device with a `BumpAllocator` (`:27-41`); replaces input buffers with UOp `Variable`s (`:19-25`); creates per-device compute queues, lazy per-queue copy (SDMA) queues keyed `(device, queue_idx)` with `HCQ_NUM_SDMA` fan-out (`:50-53`), and lazy RDMA queues per device pair (`:106-107`); per-peer-group `kick_signals` + per-device timeline `signals` synchronize external work and cross-device buffer access (`:60-68`); prof signals allocated per jit item at `2*j, 2*j+1` (`:70-72`). Cross-peer-group copies become RDMA ops (`is_rdma`, `:89`).

What graph capture provides: single submission instead of N, per-launch only patching pointers/dims/vals (no re-encoding), and batched profiling events.

## Compiler infrastructure (`tinygrad/runtime/support/`)

### `support/compilers` (one para each)
- `compiler_cuda.py` (92): `NVRTCCompiler` (libnvrtc via ctypes; `--gpu-architecture={arch}`, `--minimal` on ≥12.4; cachekey `compile_cuda_{arch}`, `:44-57`); `NVCCCompiler` (subprocess nvcc, cachekey includes sha256 of options, `:60-71`); `PTXCompiler` (pure template: replaces `TARGET`/`VERSION` tokens in PTX source, `:73-79`); `NVPTXCompiler` (links PTX→cubin with nvJitLink, cachekey `nv_ptx`, `:81-92`). `pretty_ptx`/`cuda_disassemble` (nvdisasm/ptxas) helpers. `CUDA_PATH` env for include dirs (`:7`).
- `compiler_amd.py` (109): `HIPCompiler` — comgr (ROCm) HIP source→HSACO (`compile_hip`, `:35-78`; assembly path when source starts with `.text`); `HIPCCCompiler` — hipcc subprocess two-stage (`-c -emit-llvm` then target `amdgcn-amd-amdhsa`, `:95-108`); `NO_HIPCC=1` makes it return empty. Handles comgr v3 enum break (`:4-10`).
- `compiler_llvm.py` (94): `LLVMCompiler` — libLLVM C API: parse IR, `default<O2>` pass pipeline (vectorize/unroll/SLP), emit object file; `jit=True` post-processes with `jit_loader` (`:13-67`); per-instance LLVM context for fork safety (`:35-36`); `CPULLVMCompiler` resolves `native` CPU + feature string, adds `+reserve-x18` on arm64 (`:70-81`); `AMDLLVMCompiler` (`jit=False`, `+cumode`, requires LLVM ≥18 for `@llvm.amdgcn` intrinsics, `:83-94`).
- `compiler_cpu.py` (33): `ClangCompiler` — subprocess `clang -c -x c -O2 -fPIC -ffreestanding -fno-math-errno -nostdlib --target={arch}-none-unknown-elf` → `jit_loader` (`:19-25`); arm64 uses `-mcpu` + `-ffixed-x18` (`:14`); `X86Compiler` — hex string → raw bytes for the ISA renderer (`:30-33`). `CC` env overrides compiler (`:22`).
- `compiler_mesa.py` (133): `LVPCompiler` — feeds base64-serialized NIR into Mesa lavapipe's gallivm and emits LLVM object code (`:19-49`); `NAKCompiler` — Mesa's Nouveau backend (NIR→SASS, needs `nak_compiler_create` with `nv_device_info`, `:53-73`); `IR3Compiler` — Adreno a630 `ir3` NIR→CP code (`:96-125`); `disas_adreno` helper. Mesa glsl type cache must be managed externally (`:7`).
- `compiler_qcom.py` (59): `QCOMCompiler` — proprietary `libllvm_qcom` (cl_compiler) for Adreno OpenCL-C; on non-aarch64 hosts it downloads a qcom toolchain sysroot and drives compilation over qemu-aarch64-static or docker (`:13-20`); subprocess mode on `__main__` (`:51-59`).

### `support/am/` (abstract machine for AMD ISA)
- `amdev.py` (334): `AMDev` — top-level AMD device state: loads real GPU firmware (SOS, SMU, SDMA, PFP/ME/MEC microcode) from `fetch_fw` (`:24-70`), register read/write via `AMRegister` (`:13-22`), `AMMemoryManager`. This is the "AM" (amdgpu without kernel driver) infrastructure used by the PCIe/USB interfaces.
- `ip.py` (703): `AM_IP` hierarchy — `AM_SOC, AM_GMC, AM_IH, AM_PSP, AM_SMU, AM_GFX, AM_SDMA` — each with `init_sw/init_hw/fini_hw/set_clockgating_state` hooks (`:8-13`); doorbell programming (`AM_SOC.doorbell_enable`, `:42-48`), VM aperture/FB sizing (`AM_GMC`, `:50-69`). Pure register-level init, no kernel driver.
- `support/amd.py` (47): `AMDReg` (name→addr bitfield container) and `AMDIP` (per-IP register map).

### `support/hcq.py` (645) — the HCQ common runtime
- `HWQueue` — generic hardware queue with symbolic `sint` support: `q()`, `signal()`, `wait()`, `timestamp()`, `memory_barrier()`, `exec()`, `write()`, `poll_bit()`, `copy()`, `bind()`; unresolved symbolic values patched at submit via `_apply_var_vals` (`:75-241`)
- `HCQSignal` — value/timestamp signal backed by a shared 16-byte slot in per-peer-group signal pages (`:243-298`); `timestamp_divider` per backend (AMD 100, QCOM 19.2)
- `HCQArgsState`/`CLikeArgsState` — kernel arg encoding with 64-bit pointer/val interleaving (`:315-332`)
- `HCQProgram` — program base with `kernargs_alloc_size`, `fill_kernargs`, queue-encoded exec (`:333-383`)
- `HCQCompiled` — `signal_pages`/`signal_pool` per peer group (`:388-391`), timeline signal wrapping at 2^31 (`:481-484`), interface selection (`_select_iface`, deprecated `{DEVICE}_IFACE` check `:494-502`), `rdma_dev()` peer-group lookup (`:506-510`), `can_recover` fault model (`:422-423, 429-441`)
- `HCQBuffer` — `va_addr` (symbolic-capable), `cpu_view()`, per-device `mappings`, `offset()` chains (`:519-541`)
- `HCQAllocatorBase/Allocator` — `_copyin` stages through batched host buffers (`b`, 32×2MB) submitted to the copy queue with timeline waits (`:577-594`); `copy_from_disk` sharded streaming (`:596-612`); `_copyout` batched (`:614-627`); `_transfer` uses SDMA for same peer-group, RDMA across groups (`:629-644`); cross-device `_map` caches mappings on the buffer (`:555-564`)

### `support/hcq2.py` (639) — next-gen HCQ (opt-in via `HCQ2=1`)
- Generates **command buffers as UOps**: `make_cmdbuf`, `make_signal`, `make_submit`, `make_call`, `encode_kernargs_clike` (`:61-82`); patches split into link-time vs runtime (`make_patches`, `:51-54`)
- `hcq_compile`/`hcq_link` hook into `compile_linear`/`link_linear` (`realize.py:265,271,274`)
- Currently only AMD enabled: `HCQ_DEVS = frozenset(("AMD",))`, `HCQ_P2P_DEVS = HCQ_DEVS | frozenset(("CPU",))` (`:25-26`); staging copies for non-P2P devices (`:97`)
- `ops_amd.py:1107`: `if getenv("HCQ2"): from extra.hcq2.ops_amd2 import *` — implementation lives in `extra/`.

### `support/autogen.py` (289) — ctypes binding generator
Header comment context: it's a libclang-based C header parser (deps on `tinygrad.runtime.autogen.libclang`, regenerated with `REGEN=1`, `:3`). It walks C cursors, flattens anonymous structs/unions (`all_fields`, `:29-34`), tokenizes + regex-normalizes declarations (`base_rules`, `:82-85`), and emits ctypes bindings. The *output* modules live in `tinygrad/runtime/autogen/` (40 modules): `cuda, hip, opencl, hsa, kfd, amdgpu_drm, amdgpu_kd, kgsl, mesa, llvm, llvm_qcom, nvrtc, nvjitlink, comgr(_3), webgpu, metal, libc, io_uring, qcom_dsp, pci, vfio, mlx5, sqtt, rocprof, nv_570/580/610, nv_regs/*` (15 files), `am/*` (am.py, fw.py, pm4_soc15/nv, sdma_4/5/6_0_0, smu_13_0_x, soc_9/11/12, navi/vega_offsets, regs.py, pmc.py), `amd_gpu.py`. Generated modules use `c.record`/`c.Struct` + `register_fields` with explicit field offsets (see `autogen/am/am.py` header).

### Other support
- `memory.py` (281): `BumpAllocator` (`:5-12`) and `TLSFAllocator` — two-level segregated fit for VRAM (`:14-80`), `VirtMapping`, `AddrSpace`, `MemoryManager`
- `elf.py` (82): `elf_loader` (parse sections/symtab/relocs, build image) and `jit_loader` — pure-python ELF relocator for x86_64 (`R_X86_64_PC32/PLT32`) and aarch64 (`ADR_PREL_PG_HI21`, `ADD_ABS_LO12`, `CALL26` with trampolines), plus `link_sym` to resolve undefined symbols against system libs (`:9-13, 52-82`)
- `c.py` (141): ctypes ergonomics — generic `POINTER/CFUNCTYPE/Array`, `Struct` with lazy `Field` descriptors (bitfields, offsets), ioctl macros `_IO/_IOW/_IOR/_IOWR` (`:6-18`)
- `system.py` (445): `PCIIfaceBase`, `System.list_devices`, `MAP_FIXED`/`MAP_NORESERVE` mmap plumbing, `PCIAllocationMeta`
- `usb.py` (203): USB3 interface (AMD USB dongle / openpilot path)
- `objc.py` (73): objc message dispatch for Metal
- `mlx/mlxdev.py` (248): MLX5 ConnectX QP driver for RDMA; `nv/nvdev.py` (163): NVDev/NVMemoryManager for the open NV driver

## Caching (kernel cache, binary cache — where & key)

1. **Disk cache (SQLite)** — `diskcache_get/put` in `helpers.py:414-434`. DB path: `CACHEDB = getenv("CACHEDB", ~/.cache/tinygrad/cache.db)` (`helpers.py:392-393`, `cache_dir` honors `XDG_CACHE_HOME`; on macOS `~/Library/Caches/tinygrad`). Tables are versioned: `'{table}_{VERSION}'` with `VERSION = 22` (`helpers.py:395`, `:420`) — bumping VERSION invalidates all caches. Gated by `CACHELEVEL` env (`helpers.py:241`, default 2; `diskcache_get` returns None if <1).
2. **Binary cache** — `Compiler.compile_cached` (`device.py:306-311`): table name = the compiler's `cachekey` (e.g. `compile_nvrtc_sm_86`, `compile_hip_gfx1100`, `compile_cl_{md5}`), key = the rendered **source string**. Value = compiled bytes (PTX/HSACO/MTLB/obj). Gated by `CCACHE` (`device.py:304`, `helpers.py:275`, default 1). Arch embedded in the table name → per-GPU-arch isolation.
3. **In-memory runtime cache** — `runtime_cache: dict[tuple[bytes, str], Any]` keyed by `(ast.key, device)` (`realize.py:111-116`) — the compiled `Program` object, so repeated launches of the same UOp ast skip compilation entirely.
4. **Graph cache** — `graph_cache: WeakKeyDictionary[UOp, Any]` (`realize.py:118-123`) — one `GraphRunner` per captured ast.
5. **Local-size autotune cache** — `local_size_cache[prg.key]` (`realize.py:83,88,104`).
6. **Ast key** — `ast.key` is a UOp-level content hash (used everywhere above). `TinyELF` is produced by `UOp.to_elf()` (`tinygrad/uop/ops.py:1184-1188`) which packages `self.src[3].arg` (rendered lib), function name, target, and a signature of `(name, slot, dtype, shape)` tuples.
7. `first_run_cache` (per-process set for DEBUG print header colors) — `realize.py:48,72,81`.

## Env vars table

Source: `getenv(...)` calls in `device.py`, `engine/realize.py`, `runtime/ops_*`, `runtime/graph/*`, `runtime/support/*` + `ContextVar` declarations in `helpers.py`.

| Var | Where | Purpose |
|---|---|---|
| `DEV` | helpers.py:231 (used device.py:44,363) | Default device target, format `DEV:rend[:arch]+iface:indices`; multi via `;` |
| `CACHELEVEL` | helpers.py:241, diskcache_get:415 | 0=off, 1=no load, 2=full disk cache |
| `CCACHE` | helpers.py:275, device.py:304 | 0 disables compiler binary cache |
| `XDG_CACHE_HOME`, `CACHEDB` | helpers.py:392-393 | Cache DB location |
| `DEBUG` | helpers.py:231 | 1=dev open, 2=timing, 3=compile, 5=PTX, 7=alloc traces |
| `ALLOW_DEVICE_USAGE` | helpers.py:246, device.py:25 | Restrict devices to DISK/TINYFS/NPY/PYTHON |
| `MAX_BUFFER_SIZE` | helpers.py:246, device.py:146 | Guard against huge allocs |
| `LRU` | helpers.py:239, device.py:268 | Enable LRU buffer freelists |
| `ASSERT_COMPILE` | device.py:308 | Fail if cache miss would require compiling |
| `HCQ2` | realize.py:265, ops_amd.py:1107 | Enable hcq2 command-buffer infra |
| `HCQDEV_WAIT_TIMEOUT_MS` | realize.py:209 | hcq2 input-addr wait timeout (default 30000) |
| `HCQ_NUM_SDMA` | graph/hcq.py:53 | Number of parallel SDMA copy queues in graphs |
| `HCQ_VISIBLE_DEVICES` | support/hcq.py:63 | Filter visible HCQ devices |
| `IOCTL` | ops_amd.py:22, ops_nv.py:18, ops_cuda.py:10, ops_hip.py:7, ops_dsp.py:10, ops_qcom.py:15 | Use alternate ioctl driver backends from `extra/` |
| `CUDA_PATH` | support/compiler_cuda.py:7 | nvrtc include dir |
| `ROCM_PATH` | support/compiler_amd.py:102 | hipcc include dir (default /opt/rocm) |
| `NO_HIPCC` | support/compiler_amd.py:92 | Force hipcc compiler to emit nothing |
| `LLVMOPT` | support/compiler_llvm.py:26 | 0 → LLVM O0 instead of O2 |
| `CC` | support/compiler_cpu.py:22 | C compiler binary (default clang) |
| `WEBGPU_BACKEND` | ops_webgpu.py:169 | Select wgpu backend type |
| `MOCKGPU` | ops_cuda.py:11 (via `DEV.target(...).interface`) | Mock CUDA interface |
| `MOCKDSP` | ops_dsp.py:88 | Mock DSP allocator (anon mmap) |
| `EMULATE` | ops_null.py:53, ops_python.py:210 (deprecated) | Deprecated emulation selector |
| `NULL_ALLOW_COPYOUT` | helpers.py:263, ops_null.py:28 | Allow copyout from NULL |
| `AMD_AQL` | ops_amd.py:984 | Force AQL queues (default on multi-XCC) |
| `AMD_DISABLE_SDMA` | ops_amd.py:1054 | Disable SDMA copy queue |
| `AMD_KFD_QUEUE_PRIORITY`, `AMD_SDMA_BIND` | ops_amd.py | KFD queue tuning |
| `SQTT_BUFFER_SIZE` | ops_amd.py:1029 | SQTT trace buffer size (MB/SE) |
| `PMC_COUNTERS` | ops_amd.py:1017 | Comma-separated hardware PMC counter names |
| `AM_DEBUG`, `AM_RESET`, `AM_POWER_LIMIT` | support/am/amdev.py:11, ops_amd.py | AM (driver-less) device control |
| `PMA_BUFFER_SIZE` | ops_nv.py | PMA profiler buffer |
| `NV_DEBUG`, `MM_DEBUG`, `GMMU`, `WAVES_PER_SH` | ops_nv.py | NV driver debug |
| `VFIO` | support/system.py | VFIO PCI path |
| `MLX_IP`, `MLX_DEBUG` | support/mlx/mlxdev.py | RDMA NIC config |
| `QCOM_PRIORITY` | ops_qcom.py | kgsl queue priority |
| `TINYFS_ENDPOINT`, `TINYFS_TIMEOUT` | ops_tinyfs.py:6-7 | Store address + socket timeout |
| `ASYNC_COPY_WORKERS` | ops_tinyfs.py:62 | Per-location connection pool size |
| `FIX_METAL_ICB` | graph/metal.py:85 | Force M1/M2 ICB pipeline workaround |
| `TRACE` | ops_python.py:61 | Print every interpreted uop |
| `REMOTE`, `REMOTE_TIMEOUT`, `APL_REMOTE_SOCK` | runtime/support | Remote device helpers |
| Deprecated: `GPU=1`, `CPU=1`… | device.py:49 | Old per-backend selectors (assert) |
| Deprecated: `{DEV}_{RENDERER}=1` | device.py:361 | Old renderer selectors (assert) |
| Deprecated: `{DEV}_CC` | helpers.py:227 | Old compiler selectors (assert) |
| Deprecated: `{DEV}_IFACE` | hcq.py:495 | Old interface selectors (assert) |

## Surprises

- **`ExecItem`/`ScheduleItem`/`Runner`/`CompiledRunner`/`RUNTIME_GLOBAL_SIZE` are gone** — `rg` finds 0 hits anywhere. This tree's engine is fully UOp-based: `LINEAR`→`CALL` nodes dispatched by `pm_exec` (`realize.py:256-263`). Anything written against the old class names needs rewriting against `Program.__call__` + `exec_kernel`.
- **CPU is an HCQ device** with a ring buffer and a worker thread; signal/wait/timestamp/quit are *compiled kernels* (`ops_cpu.py:22-45,192-194`). The CPU can thus participate in HCQGraphs (always scheduled last, `graph/hcq.py:15-16`).
- **Three separate AMD paths**: raw PM4 (`ops_amd`), HIP runtime (`ops_hip`), and ROCm comgr vs hipcc compilers; plus a driver-less "AM" mode that loads real GPU microcode itself (`support/am/amdev.py:24-70`) and supports USB dongles (`ops_amd.py:945`).
- **Device class discovery is filesystem-driven**: add `runtime/ops_foo.py` with `FooDevice` and it becomes a backend automatically (`device.py:17,31`).
- **Graph capture is per-backend**: CUDA driver graphs, Metal ICB, and a hand-rolled cross-device scheduler for all HCQ backends (including SDMA fan-out `HCQ_NUM_SDMA` and RDMA between peer groups).
- **Binary cache keys are raw source strings** in SQLite; tables are arch-scoped by naming (`compile_nvrtc_sm_86`), `VERSION=22` global invalidation (`helpers.py:395`).
- `Device.DEFAULT` setter raises with migration instructions (`device.py:46`); the codebase aggressively **asserts against a dozen deprecated env vars**.
- Metal compilation goes through a private, undocumented `MTLCodeGenServiceBuildRequest` block-callback API (`ops_metal.py:9-10,74-103`); QCOM compilation shells out to qemu/docker on non-ARM hosts (`compiler_qcom.py:13-20`).
- `NullDevice` doubles as an **AMD assembly assembler** (`assemble_linear`, `ops_null.py:14-17`) and registers every renderer for testing.

## Gaps

- `extra/hcq2/ops_amd2.py` is referenced (`ops_amd.py:1107`) but lives outside `tinygrad/`; hcq2 is AMD-only and opt-in.
- `ops_webgpu.py` recreates pipeline/bind-group/bind-layout on **every launch** (`ops_webgpu.py:74-107`) — no caching, noted as an obvious optimization opportunity.
- Metal has no real multi-device support; `_transfer` synchronizes and is "used only for tests" (`ops_metal.py:183-185`).
- QCOM signal path only supports pre-7.3 Adreno; `CP_EVENT_WRITE7` raises `NotImplementedError` (`ops_qcom.py:88-90`); IR3/QCOMCL compilers assert `a630` only (`compiler_mesa.py:98`, `compiler_qcom.py:12`).
- `ops_dsp` supports only hexagonv65/128b HVX and ≤16 kernel buffers; no offset-capable `_as_buffer`-free zero-copy beyond mmap.
- No graph support for CUDA's mock interface (`ops_cuda.py:121` passes `None`), Metal on virtualized GPUs, or the HIP/CL backends.
- `hcq2.py` has numerous `TODO: move to hcq2` markers in `ops_cpu.py` (`:191,203`) — CPU still uses hybrid HCQ1/2 machinery.
- Cache has no size eviction policy: the SQLite `CACHEDB` grows unboundedly (`helpers.py:400-434`); `diskcache_clear()` is manual.
