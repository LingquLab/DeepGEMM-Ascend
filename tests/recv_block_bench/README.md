# Supplied single-card receive benchmark

`recv_bench_final.asc` is byte-for-byte the device kernel in the supplied
`recv-block-bench.zip`. It measures core 0 while launching 32 cores, each
copying eight rows, with the inbox already populated. Its AoS row is 5120B
of X plus **80B of SF**; the production MegaMoE layout uses **160B of SF**
and separate X/SF packet regions. Its simplified initialization and absence
of communication waiting must remain explicit when comparing results.

The harness retains the supplied device counters and adds:

- Fatal validation before timing; every sample requires ready=1, rows=8 and progress=256.
- A fresh nonperiodic data pattern after timing to detect stale output and row aliases.
- Raw cycle CSV, sample standard deviation and coefficient of variation.
- Process-owned cleanup without resetting the device.

Compile with the qualified CANN 9.2.1 environment and the chosen checkout's
`deep_gemm/include`. For the two symbols instantiate/run
`_ZN2rb10recv_blockILi0EEEvPh` and `_ZN2rb10recv_blockILi1EEEvPh`:

```sh
./recv_harness kernel.o 7 500 _ZN2rb10recv_blockILi1EEEvPh optimized.csv
python3 analyze.py optimized.csv --output optimized --variant optimized --device 7 --host ep64-59 --repetitions 500
```

Run only on a device confirmed idle immediately before launch. The cross-zone
controller performs this check and records hardware health without using it
as a gate. It stores raw samples, native trace JSON, identities and summaries
on the Green desktop. It does not stop external jobs or guards.

`trace.json` gives each invocation an independent relative clock starting at
zero. It does not invent a shared timeline between host submissions. These
device-body samples are separate from the EP64 full MegaMoE profiler window
(AllReduce, one synchronize, 20 exp calls, 30 consecutive MegaMoE calls,
discard five and retain 25).

The URMA migration in `ep64_dispatch/mega_moe.hpp` uses the actual metadata
stride, 128B SO epoch slots, 160B SF rows and peer-mapped same-host inputs.
Its timer v5 complete-block envelope includes successful cursor acquisition,
initialization, readiness retries, copies/reordering and progress publication.
Uniform full blocks use three payload staging slots; other shapes retain the
general receiver. EP64 correctness must compare against the macro0 receiver,
including same-host peers, repeated epochs, nonuniform routing and tail blocks.

`readiness_probe.asc` and its C++ harness check the production two-source metadata
stride and 128B epoch slots on one device. They demonstrate that indexing a 2×32B
`ub_ptr` selects whole 64B stages and reads the following progress allocation.
The corrected layout uses two 1×32B stages and must return epoch 7 for both rows.
This is a correctness probe; it does not measure receive latency.

`metadata_visibility_probe` checks 32 sequential rounds of a 256-thread SIMT
publisher followed by an explicitly awaited Scalar/MTE2 consumer on one AIV.
It uses one pointer launch argument, six adjacent experts and the production
source stride. The load policies are 0=NOTALLOC_DROP, 1=NOTALLOC_KEEP and
2=NORMAL_LAST_VICTIM, with identical Scalar clearing. Snapshots record GM
values before any DMA, after the first read/clear, and at a UB mismatch. This establishes the basic publication/read/clear contract
before testing concurrent lifetime changes. It is not a performance or EP64 proof.

On CANN 9.2.1 / arch 3510, the preserved policy probe fails in round 0 with
NOTALLOC_DROP: the first metadata DMA discards another expert's live record
in the same L2 line. This also happens when no records are explicitly cleared.
NOTALLOC_KEEP and NORMAL_LAST_VICTIM each pass 32 rounds with identical Scalar
clearing. Production metadata DMA therefore uses NORMAL_LAST_VICTIM and epoch
polling uses NOTALLOC_KEEP. The full EP64 result must still be validated and
reported separately from this focused regression.
