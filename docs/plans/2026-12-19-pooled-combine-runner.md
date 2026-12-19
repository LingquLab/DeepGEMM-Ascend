# Independent pooled Combine multi-host runner

Implement the user-approved C-only test: Mock Dispatch/GMM data and signals,
direct `run_combine_pool`, real TileXR registration/channel setup, all-rank
retirement and numerical checks. Add machine count configuration with exactly
eight ranks per host, 1–32 hosts / 8–256 NPUs, including non-power-of-two worlds.
Keep the public ABI and all production kernels unchanged. Preserve unrelated
untracked v1 drafts. Commit and normally push to `codex/megamoe-pooled-combine`.

## Contract and ownership

- `combine_distributed.hpp`: portable Host fixture/options, deterministic dense
  routes and reverse return mapping, preloaded Block/Row/Z and final D/G signals,
  BF16/FP32/RMS reference and checks. Counts and capacities use the public layout.
- `combine_distributed_host.cpp`: one native ACL process per NPU. Reuse TileXR
  main shared-QP domain and owned registered peer memory, reserving
  its public flag prefix explicitly. Same-host mapped MTE and cross-host URMA
  descriptors use actual registry/UDMA metadata. Send workers have private data
  QPs; S0 has another abort QP. Use the supported 32-QP profile independent of
  world size, with at most 61 C AIVs (D/W/S placeholders need three AIVs).
- `run_combine_distributed.sh`: build the existing C-only device entry and the
  native Host runner against CANN/TileXR into a persistent build directory.
- `run_combine_distributed.py`: standard-library-only per-host launcher. CLI
  `--nnodes`, `--node-rank`, `--master-addr`, `--master-port`, `--domain`,
  `--build-dir`, `--tokens`, `--topk`, `--hidden`, `--shared`, `--aivs`,
  `--iterations`, `--timeout`, `--fp32`, `--rms`, `--dry-run`.
  Start eight processes, map global rank = node_rank*8 + local_rank, save rank
  logs, fail on child errors/deadline and stop remaining owned child processes.
  Each host is started explicitly; no embedded hosts, credentials or SSH policy.

Host CLI matches the launcher, plus `--binary` and `--local-rank`; `--timeout`
is seconds for bounded Host collectives and launcher execution. TileXR bootstrap
uses `TILEXR_COMM_ID=master_addr:master_port`; its actual listen port adds domain.
Launcher passes all shape/test arguments explicitly to every child.

Initialize a fixed shared-QP domain with peer-memory registration enabled. Verify
eight-rank physical host grouping, compatible case configuration on all ranks,
workspace capacity, actual registered addresses and physical SQ/CQ ownership.
Preload all logical blocks (B >= nblocks); this runner does not claim concurrent
GMM production or hardware ring-slot refill. Barrier after initialization before
launch; globally retire before resetting signals or epoch sources. Reuse the
registered workspace across iterations, using distinct epochs. Validate all
Return rows, optional Shared, output/guards, Free, Ready, CEnd and absence of Abort.

## Implementation and validation

1. Main agent owns portable fixture, native Host adapter, build script and docs.
   A disjoint launcher workstream owns Python launcher and its integration tests.
2. CPU checks exercise 8/16/24/32/256 worlds, routing/mapping bijection, empty and
   tail shapes, cross-host descriptor ranges and numerical/reference contracts.
   Launcher checks dry-run mappings and argument rejection without CANN/NPU.
3. Keep existing CPU/common ABI regressions, run strict C++20 and sanitizers,
   Python and shell checks. Simplify and independently review the final diff.
4. Target compile on the known green CANN/TileXR environment when available;
   report actual target evidence separately from CPU stubs. Real NPU execution
   requires available authorized devices and a bounded coordinated launch.
   Record exact remaining commands and limitations if unavailable.
5. Commit scoped implementation/docs/tests, push normally, verify remote SHA.

No system dependency installation, persistent environment edits, device reset,
production integration, performance framework or unrelated cleanup is included.

Offline implementation is complete: new fixture/launcher CPU tests, fixture
ASan/UBSan, original Combine/common regressions, shell/Python syntax, and native
Host syntax with real TileXR headers plus temporary ACL declarations pass.
The scoped code received simplification, main-agent review and independent
read-only review with no blocking findings. The pushed `858572f` candidate then
passed actual CANN 9.2.0 device compile/link and native Host compile/link on the
green `.61` host, after correcting device GM-reference qualification and local
launch-POD loading. Full evidence is in
`docs/specs/megamoe-pooled/05-combine-validation.md`; no NPU run is claimed. The
final delivery also records this validation result.

PR #1's final guide additionally confirms separate SDK source/build/install
directories, core-SDK-only dependency and per-node RootInfo. Public Host/UDMA
headers used for implementation at `f7508411` are unchanged in current main
`2fc73dd7` (PR279), which removes unused QP bind/unbind loader dependencies.
The new runner guide now links these setup requirements explicitly.
