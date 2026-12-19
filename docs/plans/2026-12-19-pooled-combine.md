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
