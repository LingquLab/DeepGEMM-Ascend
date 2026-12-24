# Full 5-Pool Cross-Chassis 32+32 EP64 — Stage 15L (`--shared 1 --split32 1`, `8S+24R` + `W_end` Early `SharedGMM2`) Report

## 1. Test Configuration
- **Topology**: Cross-chassis 32+32 EP64 (8 nodes × 8 NPUs, 4+4 across 2 chassis), zero external NPU interference (`fast_back_to_back` 4-run continuous batch).
- **Workload**: `T=1024, L=6, P=6, F=1, H=5120, I=2304, B=76`, `--split32 1 --gmm-opt 737 --cold-l2 1`, `32G+16W+32D+16S+0C`.
- **Variants**:
  - **`dev`** (`origin/codex/megamoe-pooled-dev` @ `a19867b`): `16 Send + 16 Reduce` (31-worker post-`data_done` Reduce), `SharedGMM2` scheduled at tail (`600..710 μs`).
  - **`15L`** (`origin/combine-merge` @ `8dafb3d`): `8 Send + 24 Reduce` (`PRE_GEND=1`), `early_shared_gmm2` promoted to P1 at `W_end`.

## 2. Back-to-Back Results (`--shared 1 --split32 1`)

All 64 ranks passed 2-epoch numerical verification (`total_checked_elems=335544320`, `global_max_rel=0.003891`).

### A. Cold L2 (20 measured iters) & 96-Core Profile (8 measured iters)

| Variant | Combine Workers | Cold L2 `slowest_p50` | Cold L2 `min / mean / p95` | Cold L2 `all_ranks_mean` | Profile `slowest_p50` | Profile Ep10 Mean | Profile Ep10 Fastest / Slowest (Skew) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `dev` (`a19867b`) | 16S + 31R (post-data) | **807.29 μs** | 799.93 / 806.60 / 814.50 | 797.88 μs | 810.86 μs | 806.30 μs | 803.55 / 810.88 (7.34 μs) |
| `15K-8S` (ref, `00353f5`) | 8S + 24R | 813.09 μs | — | 794.66 μs | 812.56 μs | 793.59 μs | — / 809.85 |
| **`15L`** (`8dafb3d`) | **8S + 24R + early SharedGMM2** | **809.08 μs** (`+1.79` vs dev, `-4.01` vs 15K-8S) | 804.16 / 808.35 / 812.19 | **792.83 μs** (`-5.05` vs dev) | **806.16 μs** (`-4.70` vs dev) | **791.21 μs** (`-15.09` vs dev) | **779.21** / **807.97** (28.76 μs) |

### B. Ep10 Cluster Timeline Breakdown (64-rank means, μs)

| Variant | `D_end` | `W_end` | `G_end` | `G_busy` (`G1/G2/Sh`) | `C_data_done` | `G_end -> C_data_done` | `C_first_reduce` (overlap ranks) | `C_reduce_done` | `C_end` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `dev` (`a19867b`) | 171.82 | 395.67 | **709.43** | 660.51 (371.3/186.5/102.7) | **734.39** | **24.96** | 761.77 (0/64, min +39.72) | 801.36 | 806.30 |
| `15K-8S` (ref) | 171.5 | 394.0 | 712.92 | 663.2 | 745.93 | 33.01 | 716.72 (28/64, min -27.63) | 788.42 | 793.59 |
| **`15L`** (`8dafb3d`) | 170.24 | 395.56 | **723.39** (`+13.96`) | 667.43 (372.6/188.2/106.6) | **759.64** (`+25.25`) | **36.25** (slowest 45.9) | **694.75** (**64/64**, min **-67.74**) | **786.07** (`-15.29`) | **791.21** |

### C. `chrome_trace` Rank 0 Audit

| Metric | `dev` (`a19867b`) | `15L` (`8dafb3d`) | Observation |
|---|---:|---:|---|
| `SharedGMM2` tiles in `400_600` / `600_800` | `0 / 80` | **`80 / 0`** (`57` in `w_end..+50us`, `23` after) | Early `SharedGMM2` moved cleanly to `W_end` |
| `SharedGMM2` P50 / Mean (μs) | `11.32 / 11.39` | `11.41 / 11.44` | Zero slowdown |
| `GMM1` tiles in `600_800` | `29` | **`62` (+33 tiles!)** | Preempting `GMM1` at `W_end` pushed 33 `GMM1` tiles to tail |
| `GMM2` tiles in `600_800` | `100` | `110` (+10 tiles) | Tail of Pool G became Routed `GMM2` instead of `SharedGMM2` |
| `ActWait` events / sum (μs) | `0 / 0.0` | **`26 / 84.92`** | `W_end` P1 preemption created downstream activation wait |
| `GMM2` `overlap_c_reduce` P50 / Mean (μs) | `n=0` (`last_100us`: `11.47/11.68`) | `n=31`: **`10.88 / 10.92`** | Zero HBM slowdown from pre-`G_end` streaming Reduce |
| Rank 0 `c_send` / `c_reduce` end (μs) | `735.99 / 801.75` | `761.45 / 775.40` | Rank 0 Reduce finished only **`13.95 μs`** after `C_data_done`! |

## 3. Root-Cause Diagnosis & Stage 15M Recommendations

Stage 15L proved that unlocking `shared_out` achieves **64/64 rank pre-`G_end` overlap** with **zero single-tile `GMM2` slowdown** (`10.88 μs` P50) and drives rank 0 `c_reduce` completion to **`775.40 μs`** (fastest rank **`779.21 μs`**, cluster mean **`791.21 μs`**, `-15.09 μs` vs `dev`).

However, moving `SharedGMM2` to P1 at `W_end` introduced **two unintended side effects** that gave back `~25 μs` on `C_data_done` and widened cluster skew (`7.34 → 28.76 μs`):
1. **Lost `SharedGMM2`-vs-`C_send` tail overlap (`+11.3 ~ +13.7 μs` on `C_data_done`)**: In `dev` / `15K-8S`, `SharedGMM2` (local-only, zero RDMA send) occupies the final `~29 μs` of Pool G (`680..710 μs`), allowing Pool C Send workers to drain the last Routed `GMM2` rows in parallel. Moving `SharedGMM2` to `W_end` pushed Routed `GMM2` to the very end of Pool G, serializing the final RDMA sends after `G_end` (`G_end -> C_data_done` jumped from `24.96` to `36.25 μs`, slowest rank `45.9 μs`).
2. **Preempting `GMM1` at `W_end` stretched `G_end` (`+14.0 μs`: `709.4 → 723.4 μs`)**: Promoting `SharedGMM2` above `GMM1` pushed 33 extra `GMM1` tiles into `600_800` (`29 → 62`) and introduced `ActWait` (`26` events, `84.9 μs`), cascading late `GMM1 -> SwiGLU -> GMM2` right into `G_end`.

### Recommended Next Step (Stage 15M — Target `< 780 μs` on `--shared 1 --split32 1`)
1. **Revert `early_shared_gmm2` in `gmm_scheduler.hpp`** so `SharedGMM2` stays at the tail of Pool G (`G_end = 710 μs`, `C_data_done = 735–745 μs`, keeping 100% of `SharedGMM2`-vs-`C_send` tail overlap and zero `ActWait`).
2. **Decouple Routed pre-Reduce from `shared_out` in Pool C (`PRE_GEND=1`)**: Let the 24 Reduce workers stream-accumulate the 6 routed experts starting at `~625 μs` (matching `--shared 0`), and add `shared_out` either on-the-fly once `shared_ready` is set or in a lightweight vectorized `y_out += shared_out` epilogue (`~4–6 μs` across 24–31 AIVs). Projected `slowest_p50`: **`~775–785 μs`**.
3. **Optional combo**: Dynamic post-`C_data_done` work-stealing by `S1..S7` (upgrading tail Reduce from `24R -> 31R`, or `12S+20R` + `31R` post-`data_done` steal to recover both `C_data_done` and tail Reduce concurrency).
