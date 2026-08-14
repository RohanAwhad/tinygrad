# 10 — Backend & Compiler Chain Comparison

Scope: `tinygrad/runtime/` (all `ops_*.py` backends), allocators in `tinygrad/device.py` + `runtime/support/memory.py`, HCQ infra in `runtime/support/hcq.py`/`hcq2.py`, compiler chain (`renderer/` → `runtime/support/compiler_*.py`), disk cache in `tinygrad/helpers.py`, graph capture in `runtime/graph/` + `engine/jit.py`. All line refs verified by reading the files.

---

## Backend matrix (big table)

Device classes are discovered automatically: any file `tinygrad/runtime/ops_<x>.py` becomes device `X` — `_Device.__init__` globs `ops_*.py` stems (`device.py:17`) and `get_class` imports `tinygrad.runtime.ops_<x>` and looks for a class named `<x>device` (`device.py:28-31`). `ALL_DEVICES` (`device.py:14`) is only used for enumeration/debug.

| Backend | LOC | Comments | Kernel language | Driver mechanism | Copy primitives | Allocator | Maturity signals | Key class |
|---|---|---|---|---|---|---|---|---|
| **AMD** | 1107 | 51 | HIP C++ (comgr), AMDGPU LLVM IR, or hand-assembled ISA | **HCQ + raw PM4 packets**. 3 ifaces: `KFDIface` (`/dev/kfd` ioctls, `ops_amd.py:690`), `PCIIface` (raw PCIe bar + hand-written page tables, `ops_amd.py:847`), `USBIface` (`ops_amd.py:914`) | SDMA packets (`SDMA_OP_COPY`, `ops_amd.py:474-484`); signal=RELEASE_MEM (`:385`), wait=WAIT_REG_MEM GEQ (`:370`) | `HCQAllocator` w/ staged copy bufs; KFD `AMDKFD_IOC_ALLOC_MEMORY_OF_GPU` VRAM/USERPTR/GTT (`:745-753`) | **SQTT thread trace + PMC perf counters** (`:1024-1032`, `:1007-1022`), multi-XCC, AQL queues, cwsr, fault recovery, device hang reporting, USB GPU support | `AMDDevice` `ops_amd.py:944`; `AMDComputeQueue` `:51` |
| **NV** | 848 | 29 | PTX via nvJitLink, or NAK (mesa) SASS, or C-source via nvrtc | **HCQ + GPFifo**. `NVKIface` (`/dev/nvidiactl` NV_ESC_RM_* ioctls, `ops_nv.py:370`) or raw PCIe + **GSP RPC firmware** (`PCIIface`, `:556`); QMD v3/v5 queue meta data | NVC6B5 DMA copy class (`ops_nv.py:199-205`); semaphore methods NVC56F_SEM_ADDR_LO acq/release (`:97-101`, `:159-178`); **NVDEC HEVC decode queue** (`:214-239`) | `HCQAllocator`; UVM (`UVM_MAP_EXTERNAL_ALLOCATION`, `:540`) | **PMA hardware profiler + PC sampling** (`:759-782`), SM/MMU fault reports (`:739-757`), P2P via UVM peer access (`:457-459`), Blackwell QMDv5 (`:292`) | `NVDevice` `ops_nv.py:585`; `NVComputeQueue` `:128` |
| **QCOM** | 415 | 22 | Qualcomm CL or IR3 (freedreno NIR) | **HCQ + Adreno PM4**: `/dev/kgsl-3d0` ioctls, `CP_TYPE4_PKT`/`CP_TYPE7_PKT` packets (`pkt4_hdr` `:47`, `pkt7_hdr` `:45`) | `_do_copy` = CPU memmove (`:332-337`); wait=CP_WAIT_REG_MEM (`:98`), signal=CP_EVENT_WRITE (`:83`) | `HCQAllocatorBase` w/ KGSL `IOCTL_KGSL_GPUOBJ_ALLOC` (`:379-387`) | a7xx compute, finegrain preemption, dcache flush kernels JITed on CPU (`:19-28`), ir3 NIR descriptors (`:239-258`) | `QCOMDevice` `ops_qcom.py:345`; `QCOMComputeQueue` `:59` |
| **CPU** | 221 | 13 | C (Clang), LLVM IR→x86/ARM JIT, or hand-written x86 ISA | **HCQ**: ring buffer of fn pointers + worker thread woken by posix semaphore / Win32 spin (`:86-94`, `:212-215`); generated `worker_prog`/`signal_prog` etc. as machine code (`:22-56`) | direct memmove in HCQAllocator (no copy queue, `hcq.py:578-581`) | `HCQAllocator`; `mmap` anonymous (`:151-155`) | pthread JIT (`MAP_JIT`/`pthread_jit_write_protect_np` on mac, `:122-130`), 4 renderers incl. LVP (gallivm) | `CPUDevice` `ops_cpu.py:162`; `CPUComputeQueue` `:69` |
| **Metal** | 192 | 27 | Metal Shading Language (C-style) | **ObjC runtime via ctypes msg** (`support/objc.py`); MTLCompiler private framework for compilation | blit encoder `copyFromBuffer...` (`:167-185`), cross-device via `MTLSharedEvent` timeline (`:173-179`) | `MetalAllocator(LRUAllocator)` — `newBufferWithLength_options` shared mode (`:155-163`) | **ICB graph** (`graph/metal.py`), GPU timing via GPUStartTime/EndTime (`:55-58`), arch from MTLGPUFamily | `MetalDevice` `ops_metal.py:31`; `MetalProgram` `:114` |
| **CUDA** | 134 | 1 | PTX / CUDA C (nvrtc / nvcc) | **ctypes CUDA driver API** (`runtime/autogen/cuda.py`) | `cuMemcpyHtoDAsync_v2` / `cuMemcpyDtoH_v2` / `cuMemcpyDtoDAsync_v2` (`:83-94`); events for timing (`:26-35`) | `CUDAAllocator(LRUAllocator)`; host pinned buffers for copyin (`:78-84`) | **CUDA graphs** (`graph/cuda.py`), peer access for multigpu (`:108-115`) | `CUDADevice` `ops_cuda.py:97`; `CUDAProgram` `:37` |
| **HIP** | 70 | 0 | HIP C++ | ctypes HIP runtime (`autogen/hip.py`) | `hipMemcpy` sync H2D/D2H (`:64-69`) | `HIPAllocator(LRUAllocator)`, `hipMalloc` (`:59-62`) | events for timing | `HIPDevice` `ops_hip.py:12` |
| **CL** | 130 | 1 | OpenCL C | ctypes OpenCL ICD (`autogen/opencl.py`) | `clEnqueueWrite/ReadBuffer` (`:83-89`); images for 2D (`:59-64`) | `CLAllocator(LRUAllocator)`, `clCreateBuffer` (`:78-80`) | `cl_khr_image2d_from_buffer` pitch arch (`:120-123`) | `CLDevice` `ops_cl.py:91`; `CLCompiler` `:21` |
| **WebGPU** | 221 | 19 | WGSL | wgpu C API (dawn `webgpu_dawn`), futures wrapped into sync callbacks (`:23-43`) | `wgpuQueueWriteBuffer`, copy-buffer-to-buffer + MapRead staging (`:206-219`) | `Allocator`, `wgpuDeviceCreateBuffer` Storage+CpyDst+CpySrc (`:149-153`) | timestamp query passthrough, per-val uniform buffers (`:201-205`) | `WebGpuDevice` `ops_webgpu.py:165` |
| **Python** | 239 | 15 | pickled uops | **Python interpreter loop over serialized UOps** (`PythonProgram.__call__` `:47-200`) | direct memoryview slice copy (`:230-233`) | `Allocator`, `bytearray` (`:227-229`) | WMMA/TC models for METAL/AMD/CUDA lanes (`:137-193`) — "living definition of uops" | `PythonDevice` `ops_python.py:237` |
| **DSP** | 297 | 10 | C (Clang for Hexagon) | Qualcomm fastrpc (`FASTRPC_IOCTL_INVOKE_ATTRS` `:162`), loads `/dsp/cdsp/fastrpc_shell_3` (`:139`) | memmove via ion mmaps | `DSPAllocator` (`:86`) | dcvs turbo request in kernel preamble (`:37-41`) | `DSPDevice` `ops_dsp.py:133` |
| **RDMA** | 106 | 3 | — (no compute) | MLX5 ConnectX NIC raw PCIe (`MLXDev`, `support/mlx/`) + HCQ hooks; QP WQEs + doorbells (`:28-47`) | RDMA Send WQE between peer-group buffers (`:86-100`) | `HCQAllocatorBase`, NIC MR registration per page (`:72-84`) | cross-peer-group `_transfer` routed here from HCQ (`hcq.py:630`); per-QP head variables in graphs | `RDMADevice` `ops_rdma.py:102` |
| **Disk** | 141 | 3 | — (storage) | `mmap` of file or POSIX shm; **io_uring** for async sharded reads (`:98-139`) | `_copyout_sharded` feeds HCQ `copy_from_disk` (`hcq.py:596-612`) | `Allocator` (no LRU) | MAP_LOCKED/MAP_POPULATE, O_DIRECT | `DiskDevice` `ops_disk.py:9` |
| **TinyFS** | 128 | 3 | — (network storage) | TCP to tinyfs server (`TINYFS_ENDPOINT`, `:6`), content-addressed chunks (CHUNK_SIZE 2^20, `helpers.py:234`) | async chunked copyout with connection pool (`:108-125`) | `Allocator` | LOAD/STORE ops, hash-tree manifests | `TinyFSDevice` `ops_tinyfs.py:9` |
| **Null** | 57 | 2 | any renderer (fake) | none — NullProgram returns 1e-3 (`:21-22`) | no-ops | `NullAllocator` | **NullGraph** fakes profile events evenly spaced (`:33-49`); can emulate AMD ISA via `assemble_linear` (`:14-17`) | `NullDevice` `ops_null.py:51` |
| **NPY** | 11 | 0 | — | numpy arrays in RAM (for pickling buffers) | `_copyout` via flat_mv | `Allocator` | — | `NpyDevice` `ops_npy.py:10` |

Ranking by LOC: AMD (1107) > NV (848) > QCOM (415) > DSP (297) > Python (239) > CPU (221) = WebGPU (221) > Metal (192) > Disk (141) > CUDA (134) > CL (130) > TinyFS (128) > RDMA (106) > HIP (70) > Null (57) > NPY (11).

Comment density (comments/LOC): Metal 14% > QCOM 5.3% > Python 6.3% (see table) > CPU 5.9% > NV 3.4% > AMD 4.6%; CUDA/CL/HIP/RDMA nearly zero comments (1/0/0/3).

## Allocators (base/LRU/unified)

### Base `Allocator` — `tinygrad/device.py:221-247`
- Contract methods a backend may implement: `_alloc`, `_free` (default no-op, `device.py:239`), `_copyin`, `_copyout`, `_map`/`_unmap`, `_as_buffer`, `_offset`, `_transfer`, `_encode_decode` (optional HW decode, `device.py:247`).
- `alloc()` (`device.py:227`) wraps failures in `MemoryError` reporting size + per-device usage from `GlobalCounters.mem_used_per_device` (`device.py:230-231`).
- `map(buf)` (`device.py:235`) calls `_map(buf.ensure_allocated()._buf)` — used by `Buffer.get_buf` for foreign-device access (`device.py:136-141`).

### `LRUAllocator` — `device.py:249-269`
- `self.cache: dict[tuple[int, BufferSpec|None], list[Any]]` — keyed by exact `(size, options)` (`device.py:255`).
- `free()` pushes the opaque back into the cache unless `LRU=0`, `options.nolru`, or `options.external_ptr` (`device.py:267-268`); otherwise real `_free`.
- `alloc()` pops from cache; on `RuntimeError/MemoryError` from the underlying `_alloc` it calls `free_cache()` (frees everything cached) and retries once (`device.py:257-262`).
- `LRU` is a `ContextVar` defaulting 1 (`helpers.py:239`). Env-var controlled via `Context` (e.g. `CACHELEVEL=0` test at `device.py:419`).

### `Buffer` stats & options — `device.py:79-216`
- `BufferSpec` flags (`device.py:79-87`): `uncached`, `cpu_access`, `host`, `nolru`, `external_ptr`.
- Alloc/free track `GlobalCounters.mem_used` and `mem_used_per_device` (not reset across runs, `helpers.py:299-300`; updated at `device.py:158-159`, `166-168`).
- Views share a base buffer: `allocated_views` counting, `_offset` on base opaque (`device.py:151-154`).
- `Buffer.copy_from` lowers to a `Ops.LINEAR` COPY and runs it through `run_linear` (`device.py:206-213`) — so even `Tensor.copy` goes through the same realize path.

### `HCQAllocator(Base)` — `runtime/support/hcq.py:543-645`
- `batch_size=2MB, batch_cnt=32` staging buffers `self.b` (`hcq.py:550-552`), timeline-protected ring: `b_timeline`, `b_next`.
- `_copyin` (`hcq.py:577-594`): memcpy chunk into staging, SDMA copy to device, signal timeline. `_copyout` (`:614-627`) synchronizes device first, then SDMA→staging→host per chunk. No copy queue → plain memmove fallback.
- `copy_from_disk` (`:596-612`) uses `DiskDevice._copyout_sharded` (io_uring) to stream file→GPU through staging buffers.
- `_transfer` (`:629-645`): same peer group → SDMA copy with both timelines; **different peer group → routed to the RDMA device** (`src_dev.rdma_dev()`).
- `_map` (`:555-564`): unified VA — maps a foreign buffer once (`_do_map`), caches `buf.mappings[dev]`, records `mapped_devs`. `_free` (`:566-570`) synchronizes all mapped devices first.
- Per-peer-group signal pages: `HCQCompiled.new_signal` (`hcq.py:452-458`) allocates `sigalloc_size` page(s), slices 16-byte signals, maps into every device of the peer group.

### Unified memory vs dedicated (AMD/NV VRAM)
- AMD KFD (`ops_amd.py:745-773`): `USERPTR` flag for host memory; `VRAM` flag for device memory; uncached → `GTT|COHERENT|UNCACHED`. Non-userptr VRAM gets CPU-mapped only when `cpu_access` via drm `mmap`; **host-visible VRAM requires resizable BAR** (explicit error at `ops_amd.py:762-763`). Peer mapping via `AMDKFD_IOC_MAP_MEMORY_TO_GPU` (`:783-789`).
- NV (`ops_nv.py:478-543`): host = `NV01_MEMORY_SYSTEM_OS_DESCRIPTOR` + anon mmap; device = `NV1_MEMORY_USER` (uncached → `NV1_MEMORY_SYSTEM` + `LOCATION_PCI` attr); UVM binds VAs via `UVM_CREATE_EXTERNAL_RANGE` + `UVM_MAP_EXTERNAL_ALLOCATION` per-GPU UUID; peer access `UVM_ENABLE_PEER_ACCESS` (`:457-459`). Two VA bump allocators: low (cpu-visible) and 48-bit (`:380-381`).
- AM/NV PCIe-driver path (`support/system.py PCIIfaceBase`, `support/am/amdev.py`, `support/nv/nvdev.py`): `MemoryManager` (`memory.py:172-281`) with TLSF VA allocator (`va_allocator`), boot/pa/page-table TLSF allocators, page-table walk context (`PageTableTraverseContext`, `memory.py:115`), huge-page fragmentation (`_frag_size` `:186`), `GMMU=0` identity-mapping escape hatch (`:240`).

### Allocator/cache env vars
- `LRU=0` disables buffer caching; `CACHELEVEL` (0/1/2, default 2) gates disk cache; `CCACHE=0` disables compiler cache (`helpers.py:241,275`); `CACHEDB` overrides db path; `MAX_BUFFER_SIZE` guards absurd allocs (`device.py:146`); `SCACHE` scheduler cache (`helpers.py:279`); `IGNORE_BEAM_CACHE`; `XDG_CACHE_HOME` affects cache dir (`helpers.py:392-393`).

## HCQ & PM4 (what they do, which backends)

### HCQ (`runtime/support/hcq.py`)
- `MMIOInterface` (`hcq.py:15-21`): memoryview over a device VA with fmt casting.
- `FileIOInterface` (`:23-57`): os fd + ioctl + mmap HAL (libc bindings), `eventfd`, anon_mmap. Mocked via `DEV.interface=MOCK` (`:59`).
- `HWQueue` (`:75-241`): generic command queue builder. `q()` appends dwords; **symbolic sints** supported (`q_sints`/`mv_sints` patched at submit, `:88-106`, `:217-228`). Abstract cmds: `timestamp`, `signal`, `wait`, `memory_barrier`, `exec`, `write`, `poll_bit` (copy queues: `copy`). `bind(dev)` uploads the queue into device memory and submits an indirect-buffer packet (AMD: `ops_amd.py:396-405`; NV: `ops_nv.py:105-112`; QCOM: `ops_qcom.py:110-115`). `submit(dev, var_vals)` resolves sints then `_submit`.
- `HCQSignal` (`:243-296`): 16-byte slot = `value` (Q@0) + `timestamp` (Q@8). `wait()` spin-polls `value` with `_sleep` hook (KFD waits events, QCOM KGSL WAITTIMESTAMP), 30s default timeout (`HCQDEV_WAIT_TIMEOUT_MS`, `:291`), progress resets timer. `timestamp_divider` converts ticks→µs (AMD 100, QCOM 19.2).
- `HCQProgram` (`:333-382`): `fill_kernargs` slices from a per-device `kernargs_buf` via `BumpAllocator`; `__call__` = wait(timeline-1) → memory_barrier → exec → signal(next_timeline) → submit; timing from signal timestamps when `wait`.
- `HCQCompiled` (`:384-517`): timeline_value counter, `next_timeline()`, per-peer-group signal pools/pages, `can_recover`/`error_state` (synchronize raises saved exception, `:429-441`), timeline wrap at 2^31 (`:443`, `:481-484`), `_select_iface` via `DEV=<X>:<IFACE>` target interface (`:494-502`), `rdma_dev()` lookup, `hw_compute_queues`/`hw_copy_queues` enumeration, `_at_profile_finalize` measures queue latency via timestamps (`:467-479`).
- `HCQArgsState`/`CLikeArgsState` (`:315-331`): writes buffer VAs + vals into a kernargs buffer, with deferred sint binding.
- Users: **AMD** (`ops_amd.py:6`), **NV** (`ops_nv.py:6`), **QCOM** (`ops_qcom.py:6`), **CPU** (`ops_cpu.py:7`), **RDMA** (`ops_rdma.py:5`). NOT: CUDA, HIP, CL, Metal, WebGPU (all ctypes-API driven).

### HCQ2 (`runtime/support/hcq2.py`, experimental)
- Different model: **uop-level cmdbufs**. `make_cmdbuf` (`hcq2.py:61-67`) packs a byte blob of commands with symbolic patches; `make_signal` (`:69`), `make_submit` (`:72`, custom function `submit_cmdbuf`), `make_call` (`:76`).
- `HCQ_DEVS = ("AMD",)` only (`hcq2.py:25`); enabled with `HCQ2=1`: `ops_amd.py:1107` does `from extra.hcq2.ops_amd2 import *`.
- Uses rewrite patterns (`pm_host_opsel`/`encode_host_queue` also in `ops_cpu.py:61-67`) — "subset of hcq2 for now" (`ops_cpu.py:64`). CPU device declares `pm_lower`/`pm_bufferize` matchers (`ops_cpu.py:163-171`).

### PM4 packets (AMD) — `ops_amd.py` `AMDComputeQueue`
- `pkt3(cmd, *vals)` → `PACKET3(cmd, len(vals)-1)` (`ops_amd.py:60`). PM4 enums/bitfields autogenerated per SOC: `runtime/autogen/am/pm4_nv.py` (navi) / `pm4_soc15.py` (vega), selected at `ops_amd.py:976`.
- Register writes: `wreg` (`:62-69`) chooses `PACKET3_SET_SH_REG` or `PACKET3_SET_UCONFIG_REG` by address range.
- Synchronization: `wait_reg_mem` (`:85-90`) = `PACKET3_WAIT_REG_MEM` with GEQ on a memory location (op `WAIT_REG_MEM_FUNCTION_GEQ=5`, `:30`); `acquire_mem` (`:92-108`) / `release_mem` (`:110-131`) emit L1/L2 cache invalidation + EOP timestamp event dwords; `memory_barrier` (`:133-137`) = HDP_FLUSH_REQ/DONE reg wait + acquire_mem (PCIe mode).
- Kernel launch `exec` (`:320-368`): set `COMPUTE_PGM_LO` (program VA>>8), `COMPUTE_PGM_RSRC1/2/3` (from AMDHSA kernel descriptor), `COMPUTE_TMPRING_SIZE`, scratch base per XCC, `COMPUTE_USER_DATA_0` (kernargs VA), `COMPUTE_START_X`, then `PACKET3_DISPATCH_DIRECT` (`:362-364`) + `EVENT_WRITE CS_PARTIAL_FLUSH`.
- `signal` (`:385-394`) = RELEASE_MEM with `cache_flush=True` (+ mailbox write + interrupt for non-AM ifaces); `timestamp` (`:372-377`) = RELEASE_MEM with `data_sel = send_gpu_clock_counter`.
- Multi-XCC handled via `PACKET3_PRED_EXEC` masks (`:71-78`); `bind()` uploads to a device page and submits via `PACKET3_INDIRECT_BUFFER` (`:396-405`); ring submission + doorbell at `AMDQueueDesc.signal_doorbell` (`:675-688`, flushes GMC HDP first in PCIe mode).
- AQL variant `AMDComputeAQLQueue` (`:422-463`) wraps PM4 chunks as vendor packets around `hsa_kernel_dispatch_packet_t` (used when `AMD_AQL=1` or multi-XCC).
- SDMA copy engine: `AMDCopyQueue` (`:465-558`) — `SDMA_OP_COPY` linear (`:480-481`), `SDMA_OP_FENCE` for signal (`:486-493`), `SDMA_OP_POLL_REGMEM` GEQ for wait (`:495-499`), `SDMA_OP_WRITE`, `SDMA_OP_TIMESTAMP`, indirect IB submit with 8-dword alignment. SDMA packet enums autogenerated `autogen/am/sdma_*.py`.
- Profile mode requires stable clocks: `require_profile_mode` writes `power_dpm_force_performance_level=profile_standard` via sudo (`ops_amd.py:829-838`).

## Compiler chain walkthroughs (Metal/CUDA/AMD)

Common plumbing: `Compiled.renderer` picks the active `Renderer` from `DEV=<dev>:<renderer>` / `<dev>_CC` / target arch (`device.py:360-365`). `Compiled.compiler` = `renderer.compiler` (`device.py:350-353`). `get_runtime` → `Device[dev].runtime(ast.to_elf())` (`realize.py:112-116`). `to_elf` (`uop/ops.py:1184-1188`) builds `TinyELF(lib, function_name, target, signature)` where `lib` is the renderer's compiled binary (slot 3 of the PROGRAM ast).

### Metal
1. `MetalRenderer` (`renderer/cstyle.py`) renders UOps → Metal compute C-ish source (`render()`).
2. `MetalCompiler` (`ops_metal.py:61-103`): **calls Apple's private MTLCompiler framework** — `MTLCodeGenServiceCreate("tinygrad")` then `MTLCodeGenServiceBuildRequest(..., REQUEST_TYPE_COMPILE=13, ...)` (`:100`); the "callback" is actually a C Block passed via `ctypes.byref(callback, -0x10)` trick (`:96-100`). Reply contains an `MTLB...ENDT` binary (`:102`). Must preload LLVM to avoid symbol clashes (`:62-66` comment). Cache key `compile_metal_direct` (`:72`).
3. `MetalProgram` (`:114-128`): `newLibraryWithData` → `newFunctionWithName` → `MTLComputePipelineState` (with `setSupportIndirectCommandBuffers(True)` for ICB).
4. Launch (`:130-150`): commandBuffer → computeCommandEncoder → setBuffer/setBytes per signature slot → `dispatchThreadgroups` → commit; `wait` returns GPUEndTime−GPUStartTime.

### CUDA
1. `CUDARenderer` (cstyle) or `PTXRenderer` (`renderer/ptx.py`) produce C/PTX source.
2. `NVRTCCompiler` (`compiler_cuda.py:44-58`): **nvrtc via ctypes** (`autogen/nvrtc.py`) — `nvrtcCreateProgram`/`CompileProgram`/`GetPTX`; `--minimal` flag on nvrtc ≥ 12.4; alternate `NVCCCompiler` (nvcc subprocess, `:60-71`) or `PTXCompiler` (pure string template `TARGET`/`VERSION` replacement, `:73-79`). For NV backend, `NVPTXCompiler` (`:81-92`) links PTX→cubin with **nvJitLink**.
3. `CUDAProgram` (`ops_cuda.py:37-53`): `cuModuleLoadData(PTX)` (driver JITs to SASS) → `cuModuleGetFunction` → `cuFuncSetAttribute` for dynamic smem; launch `cuLaunchKernel` with a packed arg struct (`encode_args`, `:18-24`); timing via cuEvents (`:26-35`).

### AMD
1. `HIPRenderer` (HIP C++ source) or `AMDLLVMRenderer` (`renderer/llvmir.py`, LLVM IR with AMDGPU intrinsics) or `HIPCCRenderer`.
2. `HIPCompiler` (`compiler_amd.py:80-88`): **comgr library via ctypes** (`autogen/comgr.py`, v3 variant swapped at runtime, `:4-9`). `compile_hip` (`:35-78`): `COMPILE_SOURCE_WITH_DEVICE_LIBS_TO_BC` → `CODEGEN_BC_TO_RELOCATABLE` → `LINK_RELOCATABLE_TO_EXECUTABLE` → executable ELF (hsaco). `HIPCCCompiler` shells out to hipcc (`:90-108`). `AMDLLVMCompiler` (`compiler_llvm.py:83-94`): LLVM-C API parse IR → `default<O2>` passes → emit object → `jit_loader` relocation (lib path trick: `llvm.py` autogen + `LLVMInitializeAMDGPU*`).
3. `AMDProgram` (`ops_amd.py:560-606`): `elf_loader` parses the ELF, applies `R_AMDGPU_REL64` relocs (`:570-572`), copies to GPU (`nolru` buffer), reads `llvm_amdhsa_kernel_descriptor_t` from `.rodata` for group/private segment sizes, rsrc1/2/3, `prog_addr = base + rodata + entry_offset` (`:595-596`), scratch sizing (`dev._ensure_has_local_memory`, `:1060-1091`).

### How the binary lands in the SQLite disk cache
`Compiler.compile_cached(src)` (`device.py:306-311`): if `cachekey` set (i.e. `CCACHE` truthy, `:304`) → `diskcache_get(cachekey, src)`; miss → `compile(src)` → `diskcache_put`. Cache keyed by the exact source string; each compiler sets a unique table name (`compile_metal_direct`, `compile_cuda_sm_XX`, `compile_hip_gfx1100`, `compile_llvm_<proc>_<feats>`, `compile_cl_<md5>`, `compile_nvcc_...`).

## autogen explained

- Location: `tinygrad/runtime/autogen/` (~149k LOC generated Python), loader `autogen/__init__.py`, generator `runtime/support/autogen.py`.
- `load(name, files, **kwargs)` (`autogen/__init__.py:30-51`): if `<name>.py` is missing **or `REGEN=1` is set** (`:31`), it fetches pinned source headers (URLs pinned to commits: nv_570/580/610 at `:5-7`, mesa-25.2.7 `:159`, ROCm 7.1.1 `:9`, ffmpeg 8.0.1 `:8`, OpenCL headers `:16`, macOS SDK for Metal `:17`, linux-libc-dev debs `:10-11`, liburing `:12`) and calls `support/autogen.gen()` which **parses C headers with libclang** (cindex AST walking: `children`, `fields`, `nm`/`extent` helpers, `autogen.py:5-101`) and emits ctypes `Struct`/enums/functions Python.
- What's generated: whole driver APIs — `cuda.py`, `hip.py`, `hsa.py`, `kfd.py`, `kgsl.py`, `opencl.py`, `nvrtc.py`, `nvjitlink.py`, `comgr*.py`, `llvm.py`, `libclang.py`, `metal.py` (Objective-C!), `webgpu.py`, `io_uring.py`, `libc.py`, `mesa.py` (NIR/ir3/nak structs), `mlx5.py`, `sqtt.py`, `rocprof.py`, `amdgpu_drm.py`, `nv_570/580/610.py` (NVIDIA open kernel module headers) + the `am/` package: `regs.py` (5.5k lines of register bitfields), `pm4_nv.py`/`pm4_soc15.py` (PM4 packet encoders), `sdma_*.py`, `soc_*.py`, `*_offsets.py`, `pmc.py`.
- Regeneration: `REGEN=1 python -c "import tinygrad.runtime.autogen as a; a.nv_570"` style — deleted or REGEN-forced files are re-fetched + re-parsed and the `.py` is rewritten (`:48`). Generated files are committed to the repo so normal users never touch clang/libclang.
- The generator's own libclang bindings can also be regenerated (`autogen.py:3` comment `REGEN=1`).
- Not generated: hand-written runtime support — `support/am/` (AMDev boot/init code), `support/nv/` (NVDev/GSP), `support/mlx/`, `support/system.py`, `support/elf.py` (ELF loader `elf_loader`/`jit_loader`), `support/objc.py`.

## Graph capture (per-backend)

Capture trigger is uniform and in the engine, not the backends:
- `TinyJit` (`engine/jit.py:220-287`): run 1 = warmup, run 2 = **capture** (`capturing.append(self)`, `:255`), run ≥3 = replay. `jit_lower` (`jit.py:66-75`) memory-plans then `graph_split_rewrite(linear, max_batch_size=JIT_BATCH_SIZE)` (`:73`).
- `graph_split_rewrite` (`jit.py:32-57`): groups consecutive `PROGRAM`/`COPY` calls into a `CUSTOM_FUNCTION("graph")` call (`create_graph_call`, `:26-29`) if `dev.graph` class exists and `supports_uop` returns True (`:48-51`). Single-kernel batches skipped unless `GRAPH_ONE_KERNEL=1` (`:37`). `JIT=0` disables entirely; `JIT<2` splits (`:73`).
- `GraphRunner.supports_uop` (`jit.py:151`): one device, PROGRAM only. `MultiGraphRunner.supports_uop` (`jit.py:157`): PROGRAM+COPY, same device class.
- Replay updates: buffer pointers (`uop_replace`), scalar vals (`var_vals_replace`, `jit.py:102,114-116`), symbolic launch dims (`launch_dims_replace`/`updated_launch_dims`, `jit.py:118-121,137-140`).

| Backend | Graph impl | What's captured | Mechanism |
|---|---|---|---|
| CUDA | `CUDAGraph` `graph/cuda.py:10` | PROGRAM → `cuGraphAddKernelNode`, COPY → `cuGraphAddMemcpyNode` (`:26`, `:36`) | `cuGraphInstantiate` once; per-replay `cuGraphExecKernelNodeSetParams`/`cuGraphExecMemcpyNodeSetParams` for pointers, grid/block dims, vals (`:65-68`); launch `cuGraphLaunch` |
| Metal | `MetalGraph` `graph/metal.py:10` | PROGRAM dispatches into `MTLIndirectCommandBuffer` (`ConcurrentDispatch`, maxKernelBufferBindCount=31, `:16-23`) | `executeCommandsInBuffer_withRange` (`:90`); pointer rebind via `setKernelBuffer_offset_atIndex` (`:66`); scalar vals in a `var_buf` patched by `struct.pack_into` (`:73`); `needs_icb_fix` zero-dispatch hack for Apple<9 (`:25`, `:85-88`); rejects buffers with >32-bit offsets (`:114-118`) |
| AMD/NV/QCOM/CPU (+RDMA) | `HCQGraph` `graph/hcq.py:10` | full HWQueue sequences: waits + exec + SDMA copies + RDMA + signals, with input VAs and kickoff as **symbolic variables** | queues prebuilt + `bind()`ed at capture (`:217-218`); replay = patch var_vals (VA addrs, timeline values, QP heads) and `submit` each queue (`:275-296`); kickoff signals increment per call (`:271,296`); multi-device dep resolution + SDMA queue striping (`HCQ_NUM_SDMA`, `:53`) + cross-peer-group RDMA ops (`:176-197`) |
| Python/Null | `NullGraph` (MultiGraphRunner) | nothing real; synthesizes evenly-spaced profile events (`ops_null.py:33-49`) | — |

What breaks/disables capture:
- `JIT=0` env (or ContextVar) — no capture at all (`jit.py:244`).
- Device has `graph=None` (CUDA on MOCKGPU `ops_cuda.py:121`, Metal in VMs `ops_metal.py:48-49`, Python/NPY/etc.).
- Mixed device types: `MultiGraphRunner` requires one `type(d)` (`jit.py:159`); HCQ graph requires all-HCQ + same peer group (or RDMA present) (`hcq.py:319-336`); MOCK ifaces unsupported (`hcq.py:335`).
- Anything that interrupts the LINEAR stream — host syncs (`synchronize`), `copyout` to CPU, `realize()` with `JIT` off, dynamic control flow that changes the graph structure — splits batches; JIT inputs must be real buffers (`jit.py:208`), and `TinyJit` raises on mismatched args (`jit.py:281-283`).
- Dynamic shapes are handled (launch-dims patched per replay), but shape-dependent memory-plan changes force a new capture.
- `CAPTURING` ContextVar (`helpers.py:235`) suppresses capture (used by `time_call` to avoid nested JIT, `realize.py:287`); `CAPTURE_PROCESS_REPLAY` (`helpers.py:250`).

## Adding a new backend (contract checklist)

From the dispatch code:

1. **File + class naming**: create `tinygrad/runtime/ops_<name>.py` with class `<Name>Device(Compiled)` — auto-discovered (`device.py:17`) and instantiated as `Device["NAME"]` via `get_class` (`device.py:28-31`).
2. **`Compiled.__init__` args** (`device.py:341-345`): `(device, allocator, renderers, runtime, graph=None, arch=None)`. `arch` feeds renderer target selection.
3. **Allocator**: subclass `Allocator` or `LRUAllocator`; must implement `_alloc`, `_copyin`, `_copyout`, `_offset` (`device.py:238-245`; `_free` optional). Copy dispatch (`realize.py:154-165`): tries `_transfer` (same device family), `copy_from_disk`, `_as_buffer`, else `_copyin`.
4. **Program**: class `Program` subclass with `__init__(dev, obj:TinyELF)` and `__call__(*bufs, global_size, local_size, vals, wait)` — `exec_kernel` calls it (`realize.py:167-177`); `TinyELF` has `.lib/.name/.target/.signature` (`device.py:314-326`).
5. **Ops to support**: only `Ops.PROGRAM` and `Ops.COPY` hit the device (`pm_exec` patterns, `realize.py:257-258`; `exec_kernel`/`exec_copy`). SIGNAL/WAIT/TIMESTAMP are not engine ops anymore — they exist only inside backends (HCQ `HWQueue`) and graph capture. Optional: `_encode_decode` for "encdec" calls (`realize.py:190-195`), `_map`/`_unmap` for foreign-device access (`device.py:136-141`), `invalidate_caches` (`realize.py:284`), `count()`.
6. **Renderer**: subclass `Renderer` (`renderer/__init__.py:59-83`): set `code_for_op`, `suffix`, `supported_dtypes`, `compiler` (a `Compiler` with `compile(src)->bytes`, cache keyed by `self.cachekey` when `CCACHE`), `render(uops)->str`. Selection: `DEV=NAME:RENDERER` (`device.py:360-365`).
7. **Graph (optional)**: subclass `GraphRunner`/`MultiGraphRunner` with `supports_uop` (`jit.py:145-159`), pass as `graph=` to `Compiled`.
8. **DeviceSpec**: does not exist — the closest thing is per-buffer `BufferSpec` (`device.py:79-87`). There is no `spec/` directory; backend "specs" live in each ops file.
9. **Activation**: env `DEV=NAME` (`helpers.py:231`) or auto-selection by `get_available_devices()` iterating `ALL_DEVICES` (`device.py:14,40-42`). Renderer overrides via `DEV=NAME:SUFFIX`; interface overrides via `DEV=NAME:IFACE` for HCQ devices (`hcq.py:494-502`).
10. **Minimal examples**: `ops_npy.py` (11 LOC, allocator only), `ops_python.py` (interpreter as renderer+program), `ops_hip.py` (70 LOC, full ctypes backend).

## Disk cache internals

All in `tinygrad/helpers.py:390-447`:
- **Location**: `CACHEDB` env or `$XDG_CACHE_HOME/tinygrad/cache.db` (`~/Library/Caches/tinygrad/cache.db` on macOS, `:392-393`).
- **Connection** (`db_connection`, `:397-407`): singleton `sqlite3.connect(timeout=60, isolation_level="IMMEDIATE")`, `PRAGMA journal_mode=WAL`, `PRAGMA synchronous=NORMAL`, trace callback at `DEBUG>=8`.
- **Schema** (`diskcache_put`, `:426-440`): one table per cache domain named `'<table>_<VERSION>'` with `VERSION = 22` (`:395`); columns from key dict types (str→text, bool/int→integer, float→numeric, bytes→blob) + `val blob`, `PRIMARY KEY(key cols)`; upsert via `REPLACE INTO`; values are **pickled**. Tables auto-created on first put, cached in `_db_tables` (`:425`).
- **Read** (`diskcache_get`, `:414-423`): `SELECT val ... WHERE key=? AND ...`; missing table → None (OperationalError swallowed); `pickle.loads`.
- **Gate**: `CACHELEVEL < 1` → no reads AND no writes (`:415`, `:427`); default `CACHELEVEL=2` (`:241`).
- **Compiler integration**: `Compiler.compile_cached` (`device.py:306-311`) — key = **exact source string** (plus arch/options embedded in the table name by each compiler's cachekey, e.g. `compile_cuda_sm_80`); `CCACHE=0` → `cachekey=None` → always compile. `ASSERT_COMPILE=1` asserts no recomputation (`:308`).
- **Compiler errors are never cached**: `compile()` raises `CompileError` → exception propagates before `diskcache_put`, so a fixed source retries cleanly next run.
- **Generic decorator** `@diskcache` (`:442-447`): sha256 of pickled args for arbitrary functions; used by beam search (`codegen/opt/search.py:118,185`) with `CACHELEVEL>=1` and `IGNORE_BEAM_CACHE`.
- `diskcache_clear()` drops every table + VACUUM (`:409-412`).
- Per-process runtime cache on top: `runtime_cache` keyed `(ast.key, device)` (`realize.py:111-116`) and `graph_cache` weak-keyed on the graph ast (`realize.py:118-123`).

## Gotchas

- **Metal LLVM symbol clash**: MetalCompiler imports `tinygrad.runtime.autogen.llvm` first so MTLCompiler's RTLD_GLOBAL llvm reuses symbols (`ops_metal.py:62-66`).
- **Block-as-callback**: `MTLCodeGenServiceBuildRequest`'s completion is an Apple Block, faked with `ctypes.byref(callback, -0x10)` (`ops_metal.py:96-100`).
- **CUDA copyin lifetime**: pinned host memory is recycled only on `synchronize()` via `pending_copyin` (`ops_cuda.py:81,126-130`); same pattern in CL (`ops_cl.py:86,130`).
- **AMD/NV bind-upload**: `HWQueue.bind` copies the queue to device memory and submits indirect-buffer packets; free path via `__del__` allocator free with `nolru` (`ops_amd.py:396-405`, `ops_nv.py:105-112`).
- **NV QMD chaining**: consecutive kernels on the same queue chain `dependent_qmd0_pointer` instead of re-sending `SEND_PCAS` (`ops_nv.py:149-156`) — the graph dep optimizer knows (`hcq.py:250-254`).
- **AMD SDMA bind is opt-in** (`AMD_SDMA_BIND=1`, `ops_amd.py:511`); SDMA ring submit handles wrap + IB 8-DW alignment (`:522-558`).
- **Timeline wrap**: timeline signals swap at 2^31 (`hcq.py:443,481-484`).
- **Signal wait timeout**: 30s default (`HCQDEV_WAIT_TIMEOUT_MS`, `hcq.py:291`); AMD/NV/QCOM override `_sleep` to yield to kernel wait paths.
- **NV autogen selection at runtime**: driver version picks `nv_570/580/610` module (`ops_nv.py:393-395`); Blackwell needs QMDv5 (`:292`).
- **PCIIface vs kernel iface conflicts**: NV raises if PCIIface used after NVKIface initialized (UVM corruption risk, `ops_nv.py:558-559`).
- **RDMA addresses hardcoded**: `10.0.0.{dev_id}` (`ops_rdma.py:54`); RDMA only used across peer groups (`hcq.py:630`).
- **MetalGraph M1/M2 crash workaround**: zero-size dispatches of every pipeline as `useResources` hack (`graph/metal.py:80-88`), disabled on Apple9+.
- **KFD cpu-visible VRAM needs resizable BAR** (`ops_amd.py:762-763`); uncached allocations go to GTT (coherent).
- **CPU worker**: posix sem + function-pointer ring; must finalize worker with `quit_prog` (`ops_cpu.py:217-221`); `MAP_JIT` + `pthread_jit_write_protect_np` on Apple Silicon (`:122-130`).
- **Memory faults are surfaced**: AMD KFD event page + `on_device_hang` MMU/HW fault report (`ops_amd.py:815-827`), NV SM error states via GT200_DEBUGGER (`ops_nv.py:739-757`).
- **`enumerate_devices_str` probe** runs with `CACHELEVEL=0` and per-renderer `DEV=` to smoke-test every renderer (`device.py:419`).
