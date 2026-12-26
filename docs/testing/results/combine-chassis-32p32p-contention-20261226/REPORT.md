# Single-Chassis 64P Topology Contention Study: Concurrent Front 32P + Back 32P vs Full-Chassis 64P (2026-12-26)

## Verdict

**NO MUTUAL BANDWIDTH CONTENTION between Front 32P and Back 32P inside the same 64P physical chassis.**

- Under verified microsecond-level simultaneous wire overlap (`30/30` formal rounds, intra-group hardware release skew `1 cycle = 0.001 us`, inter-group release skew `~32.1 us`, `~88.7%` kernel overlap on the wire), both halves match their solo baselines within measurement noise:
  - **Front 32P (`Case C_sync`)**: `slowest_p50 = 284.577 us` vs solo `284.336 us` (**`+0.241 us / +0.08%`**) and same-binary solo control `Case A_sync = 284.990 us` (**`-0.413 us / -0.14%`**); `all_ranks_mean = 280.882 us` vs `280.644 / 281.230 us`.
  - **Back 32P (`Case C_sync`)**: `slowest_p50 = 284.802 us` vs solo `284.231 us` (**`+0.571 us / +0.20%`**); `all_ranks_mean = 281.416 us` vs `280.746 us` (`+0.670 us / +0.24%`).
- **Combined 64P Aggregate Bandwidth (`Front 32P + Back 32P` concurrent in one chassis)**:
  - **Total**: **`14.14 TB/s`** (`7.07 + 7.07 TB/s`) — **`+44.6%`** higher than Full-Chassis 64P (`9.78 TB/s`).
  - **CLOS**: **`10.61 TB/s`** (`5.31 + 5.30 TB/s`) — **`+23.9%`** higher than Full-Chassis 64P (`8.56 TB/s`).
- **Topology Implication**: The Front 4 hosts (32P) and Back 4 hosts (32P) of a 64P chassis have **independent intra-half CLOS switching capacity** (`~5.31 TB/s` CLOS per half). The slowdown of Full-Chassis 64P (`411.668 us`, `8.56 TB/s` CLOS, `133.73 GB/s/rank`) is caused specifically by **cross-half traffic (`Front 32P <-> Back 32P`, accounting for `4/7 = 57.1%` of inter-node traffic in full-chassis EP64)** hitting the inter-half fabric / fan-in bottleneck, not by a shared `~8.6-9.2 TB/s` whole-chassis ceiling.

---

## Test Setup & Methodology

- **Physical Topology**: 1 complete 8-host (64P) physical chassis (`Front 4 hosts = slots 0..3`, `Back 4 hosts = slots 4..7`), clean environment (`performance_valid = 4/4` or `8/8`, `foreign_pids = 0` on all runs).
- **Kernel Under Test**: Unmodified Stage 16G (`4f8f2733c66e253b60e638f87516b125806a7ecb`) standalone Combine `plain` binary (`combine.o` SHA-256 `95e44881d2c9b5daff1ed809ecdf79bcea8cf48313b820ae3fb710ab903b058a`).
- **Workload Parameters**: `T=1024, L=6, P=6, H=5120, --aivs 32, --shared 0, --intra-urma 0, --qp-ports auto, --clock-align 1 --clock-align-mode each`, per-round full-rank bit-exact verification + `msprof --task-time=on` hardware timing.
- **Bandwidth Accounting**: `64 MiB = 62,914,560 B/rank` total payload; CLOS fraction `24/32 = 75.0%` for EP32 and `56/64 = 87.5%` for EP64, computed from `slowest_p50`.

### Catching & Eliminating the Duty-Cycle False Negative

1. **Naive Concurrent Run (`Case C_naive`)**: Launching both 32P groups simultaneously with the standard `run_combine_profile.py` runner overlapped their macro wall-clock spans by `98.8% / 99.0%` (`45.7 s`), yet microsecond-level `msprof` interval auditing revealed **`n_us_overlaps = 0`** (`min_gap_ms = [17.01, 285.42, 675.68] ms`) because per-round H2D/D2H + CPU verification takes `~1.5 s` while the kernel lasts `~285 us` (`0.018%` duty cycle).
2. **True Microsecond-Synced Concurrent Run (`Case C_sync`)**: Using a temporary host wrapper (zero edits to `combine.o` or the repo) that adds a dual `TCP_NODELAY` handshake between Front rank 0 and Back rank 0 around `sample_clock` and removes the 1 ms ceiling rounding in `reference`, both groups release `pooled_clock_release` at the same physical instant `t_sync + 200 ms`:
   - **Intra-group hardware release skew**: `COMBINE_CLOCK release_skew = 1 cycle (0.001 us)` on both Front 32P and Back 32P.
   - **Inter-group physical release skew**: Measured `Front rank 0 <-> Back rank 0` TCP RTT `min / p50 / max = 58.4 / 64.3 / 118.3 us` (`~32.1 us` half-RTT skew); adjacent-epoch `reference` advances matched within `6.4-7.1 us` over `1.55 s` (`4.1-4.5 ppm` NPU crystal ratio).
   - **Verified on-wire overlap**: `30/30` formal rounds overlapped by **`~252 us / 284.6 us` (`~88.7%`)**.

---

## Full Benchmark Matrix

| Case (Same 64P Physical Chassis, `foreign_pids = 0`) | Ranks | Formal Rounds | `perf_valid` | `all_ranks_mean` (us) | `all_ranks_p50` (us) | `slowest_p50` (us) | `slowest_mean` (us) | `slowest min / p95 / max` (us) | `stddev` (us) | Per-Rank BW Total / CLOS (GB/s) | Agg BW Total / CLOS (TB/s) |
|---|---:|---:|---|---:|---:|---:|---:|---|---:|---|---|
| **Case A** (Front 32P solo, standard runner) | 32 | 30 | 4/4 | 280.644 | 280.427 | **284.336** | 284.500 | 281.582 / 287.784 / 288.146 | 1.629 | 221.27 / 165.95 | 7.08 / 5.31 |
| **Case A_sync** (Front 32P solo, sync binary control) | 32 | 20 | 4/4 | 281.230 | 280.909 | **284.990** | 285.187 | 281.823 / 287.604 / 288.749 | 1.728 | 220.76 / 165.57 | 7.06 / 5.30 |
| **Case B** (Back 32P solo, standard runner) | 32 | 30 | 4/4 | 280.746 | 280.660 | **284.231** | 284.462 | 280.841 / 287.095 / 287.643 | 1.551 | 221.35 / 166.01 | 7.08 / 5.31 |
| **Case C_sync — Front 32P** (true ~89% wire overlap) | 32 | 30 | 4/4 | **280.882** | **280.740** | **284.577** | **284.593** | 281.565 / 286.955 / 287.149 | 1.569 | **221.08 / 165.81** | **7.07 / 5.31** |
| **Case C_sync — Back 32P** (true ~89% wire overlap) | 32 | 30 | 4/4 | **281.416** | **281.082** | **284.802** | **285.658** | 281.572 / 290.033 / 291.896 | 2.458 | **220.91 / 165.68** | **7.07 / 5.30** |
| **Case C_sync Combined (Front + Back)** | **64** | 30 | 8/8 | — | — | — | — | — | — | — | **14.14 / 10.61** |
| **Case D** (Full-Chassis 64P, EP64) | **64** | 20 | 8/8 | **407.573** | **407.326** | **411.668** | **412.833** | 409.258 / 417.995 / 418.089 | 2.973 | **152.83 / 133.73** | **9.78 / 8.56** |

*(For completeness, the naive non-overlapping `Case C_naive` run measured Front `slowest_p50 = 285.219 us` / Back `284.264 us` with `0/30` microsecond overlaps and is excluded from the contention verdict.)*
