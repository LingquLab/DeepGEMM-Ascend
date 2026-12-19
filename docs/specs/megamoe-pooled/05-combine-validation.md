# Combine v2 implementation and validation

## Implementation boundary

Target: Ascend A5, repository C API / SIMD model, CANN 9.3.0 `dav-3510` direct
launch. The standard `run_combine_pool(const RunConfig&, local_id, pool_size)`
is implemented in `deep_gemm/include/deep_gemm/megamoe_pooled/combine/combine.hpp`.
No shared v2 structure or other pool implementation is changed.

- `config.hpp`: C-private sizes, continuous rotating partitions, checked UB
  plan and C-specific launch validation. Default split is half Send, half Reduce
  (16 = 8+8); one AIV executes both roles. Build-time
  `DEEP_GEMM_COMBINE_SEND_WORKERS` selects another valid split and must match Host.
- `engine.hpp`: actual Host/Device-shared progress state machine, per-slot source
  retirement and Free, all-Send DataDone, per-destination Ready ownership,
  all-rank receive gate, token ownership, first error and stop propagation.
- `transport.hpp`: registered Z direct WRITE, UB WQE batches of up to 16,
  tail flush, ordered batch completion and bounded CQ progress. One manager owns
  each physical SQ/CQ, including aliases across peers. S0 owns one independent
  all-rank abort QP. Local/peer-memory paths copy through a 4 KiB UB scratch.
- `reduce.hpp`: separate input/output ping/pong, vector-aligned H slices with
  tightly packed actual tail widths, existing `vf_combine_reduce`, runtime-H RMS
  with the existing instruction order and BF16 intermediate rounding.

Z is not copied into a network staging buffer. `c_send_staging` contains only
128-byte isolated, immutable epoch words for network Ready/PeerAbort sources.
Data channel source registrations must cover Z and the worker's epoch word.
Abort registrations must cover S0's epoch word. Both remain valid until drain.
`channel_handle` is a GM pointer to `deep_gemm::tilexr::TileXRChannel`, with the
exact TileXR `info` and QP selected by Host, not derived from physical AIV ids.
`queue_depth` is the SQ depth in 64-byte basic blocks, equal to the selected
`UDMAWQCtx::depth`. Abort URMA descriptors across peers alias S0's one physical
control SQ/CQ; they cannot alias any data SQ or CQ.

The user confirmed successful PollCQ covers destination-AIV readability. The
incremental CQ manager uses TileXR owner/status/entryIdx semantics and treats
ordered batch completion as covering previous data requests on that SQ. It does
not assume ordering between different QPs. Cross-QP Ready follows local DataDone
acquisition from every Send worker.

The common entry owns previous-use retirement, writable handshakes and late
abort handling after local CEnd. Before announcing writable it must zero C's
private progress and return controls and populate registered epoch sources.
`initialize_host_workspace(run, host_image)` prepares a CPU-accessible image;
it must never be passed a raw device pointer as its Host image argument. An ACL
launcher can perform equivalent device resets/copies after global retirement.
The C kernel never clears live incoming RankReady slots. Run `combine::validate`
in addition to public validation before launch. Unfittable UB shapes are rejected.
On a local failure before DEnd, S0 keeps polling the responsibility handoff
instead of exiting just before D publishes DEnd. If an aborted D never publishes
DEnd, the bounded kernel timeout leaves Abort set and Host must isolate the
workspace. No normal CEnd is fabricated on this path.

## Sources inspected

- LingquLab harness main `9d6850af4cad7d48d36b8cfb128c6bd0966b348d`,
  `ascendc-development` 0.3.1: operator development, API practices, environment
  inspection and code review skills.
- TileXR main `f750841119d7bb5c32e8264b528df73d401f9f7b`, DeepEP memory
  `src/ep/kernels/tilexr_ep_{dispatch,combine}_memory_kernel.h`: buffer ownership,
  MTE read/write retirement and separate input/output event dependencies. Its
  TPipe model and data-as-flag transport are not copied into the v2 protocol.
- Existing MegaMoE `ep64_dispatch/mega_moe.hpp` and `combine_tilexr.hpp`:
  GM output row SGE source, UB-built WQEs and ordered completion frontier.

Pre-existing untracked v1 files `combine/{progress,snapshot,local}.hpp` and
`tests/pooled_combine/` are preserved and are not included by the v2 implementation.

## Executed evidence (2026-12-19)

Local machine: Linux x86_64; no CANN installation/compiler or NPU tools found by
the LingquLab environment inspector. No target-compile or device-run claim.

`bash tests/megamoe_pooled/run_combine.sh cpu` passed strict C++20 compilation
(`-Wall -Wextra -Werror`) and the public stage-0 ABI/layout/validation regression.
`bash tests/megamoe_pooled/run_combine.sh sanitize` passed the same tests with
AddressSanitizer and UndefinedBehaviorSanitizer.

The CPU integration replay uses the production Engine, public v2 descriptors
and workspace calculator. Network packets retain the original Z pointer until
delayed completion; producers immediately reuse Free slots. This covers:

- contiguous partitions for 1/3/8 Send workers, valid=1/3/13/127/128 and rotating
  logical blocks; physical-index and uint32-counter completion wrap arithmetic;
- pool sizes 1/3/6/16, B=1/3, reverse worker progress, tail blocks, late RouteReady;
- R=1/3/64, unequal T including an empty rank computing remote routes,
  empty calls, zero-data notifications and full all-rank Ready gates;
- default/sparse and compact non-affine mappings, P=32, F=0/1/2, BF16/FP32,
  RMS on/off, automatic H slicing, output guards and bytewise Return checks;
- withheld GDone and zero-data RankReady, invalid return id, simulated CQ errors,
  independent abort progress while data queues cannot drain, DEnd error handoff,
  epoch 7/9/7 reuse, empty/shared-only inputs, a cancellation-sensitive TopK-order
  counterexample and the BF16-before-RMS rounding counterexample;
- rejection of missing/aliased channels, unregistered Z, undersized data/control
  workspace and oversized UB plans. CPU model arithmetic is not device VF proof.

## Pending target validation

The attempted `bash tests/megamoe_pooled/run_combine.sh compile` stopped at the
explicit missing `ASCEND_HOME_PATH` check. On the target CANN/TileXR environment:

```bash
export TILEXR_INCLUDE_DIR=/path/to/target/TileXR/include
bash tests/megamoe_pooled/run_combine.sh compile
bash tests/megamoe_pooled/run_combine.sh device DEVICE
COMBINE_SLICE_CHANNELS=1024 bash tests/megamoe_pooled/run_combine.sh device DEVICE
```

The standalone binary/ACL runner exercises the actual C entry with public Mock
D/G snapshots, H=5120, T=3, P=6/32, F=0/2, pool sizes 1/3/16, both output types
and RMS modes. It checks Return, Y, Free, CEnd and output guards. It does not test
network, true simultaneous D/G producers, or global entry handshake/retirement.

Before EP8/EP64 integration, supply exact registered channel descriptors and
independent D/C data/control queues. Verify real CQ wrap and batch completion,
FIX-to-NIC Z visibility, peer MTE-to-AIV visibility, DataDone-to-Ready ordering,
B=1 overwrite, interrupted calls and global writable/retired handshakes, including
CEnd-to-global-retirement abort ownership with the common-entry maintainer.

No kernel latency, throughput, cache hit rate or speedup has been measured.
