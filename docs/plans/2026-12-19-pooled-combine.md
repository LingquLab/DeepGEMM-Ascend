# Pooled Combine v2 implementation

Authoritative contract: `docs/specs/megamoe-pooled/05-combine.md`, public
`megamoe_pooled/common.hpp`, and the user-confirmed Z-direct/PollCQ semantics.
Target: Ascend A5, repository CANN 9.3.0 / dav-3510 direct-launch C API model.

1. Add C-private sizing, UB planning and launch validation without changing the
   shared v2 ABI. Keep the pre-existing untracked v1 prototype untouched.
2. Implement a bounded, transport-independent progress engine over the public
   descriptors/signals: rotating contiguous Send partitions, per-slot Free,
   DataDone/NotifyDone, all-rank Ready, token ownership, first error and stop.
3. Implement the A5 adapter: registered Z direct WRITE, bounded CQ progress,
   local/peer MTE copies, independent abort queue, A2 input/output buffers,
   adaptive H slices and existing SIMD reduction/RMS numerical semantics.
4. Add regression tests under `tests/megamoe_pooled/` using the same progress
   engine with delayed transport and producer events. Add a direct-launch A5
   snapshot runner and compile/run commands. Preserve phase 0 regression.
5. Review memory lifetime, queue wrap, single-AIV progress, signal publication,
   tails, precision and failure paths using LingquLab AscendC skills. Record
   actual evidence and outstanding integration responsibilities in validation.

Public entry owns cross-rank writable/retired handshakes and late-abort handling
after CEnd. C-private initialization must run after retirement and before the
entry announces writable; the C kernel must not clear live RankReady slots.
No other pool implementation or existing Python API changes are in scope.

Validation: strict C++20 CPU build, shared ABI tests, delayed multi-rank replay,
ASan/UBSan, then target device compile and snapshot correctness when CANN is
available. CPU evidence is not A5/network proof. Performance requires hardware.

## Approved review fixes and delivery

The user authorized segment-local full-row MTE ping/pong, drained on every
transfer exit, with synchronous single-AIV and control-message paths retained.
Keep URMA Z direct send, its single completion sequence, and the public ABI.
Add Send UB planning and shared Host/Device pipeline scheduling; exercise odd
rows, mixed routes, backpressure, errors, B=1 and buffer reuse in CPU regressions.

Stop Send transfer scans after DataDone. Continue owned-slot release work until
the final expected Free values are reached, then stop those scans as well. Keep
notification progress until NotifyDone, and keep S0 completion/error handling
and single-AIV Reduce work alive. Verify quiescent workers with counted GM reads.

Include the existing local remote-region validation, CEnd return-value and peer
index fixes in one scoped delivery. Simplify/review the final diff, run strict
CPU and sanitizer regressions, record unavailable A5 checks, commit on the
established Combine branch and push normally. Preserve the pre-existing v1 drafts.

Completed: both new Send changes and the three earlier local review fixes are
implemented with the spec and validation record updated. Strict CPU replay,
common ABI regression, ASan/UBSan, shell syntax and diff whitespace checks pass.
The scoped diff received a simplification pass, main-agent review and independent
read-only review with no blocking findings. Target compile stops at missing
ASCEND_HOME_PATH on this machine; A5 correctness and performance remain unmeasured.
