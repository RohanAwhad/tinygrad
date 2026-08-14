# devlogs

## 2026-08-13 — Deep research: full codebase (commit 95ca5081f, v0.13.0)

- Ran 3-stage deep-research pipeline (7 breadth + 4 deep-dive agents) over tinygrad/; all output in `.dingllm/deepresearch/` (12 files, ~2.4k lines)
- Key discovery: post-refactor tree — ScheduleItem/Kernel/Linearizer/ExecItem/LazyBuffer all gone; single UOp IR with SINK/LINEAR/CALL + KernelInfo; mixin Tensor, registry-based autograd (no requires_grad)
- Highlights: 17 runtime backends (5 HCQ raw-driver), SQLite binary cache (cache.db VERSION=22), iterative beam search off by default, TLSF graph-substitution memory planner, sz.py 26k-line CI budget
- Entry point: `.dingllm/deepresearch/00_master_report.md`; index: `.dingllm/deepresearch/README.md`

Remaining: none
