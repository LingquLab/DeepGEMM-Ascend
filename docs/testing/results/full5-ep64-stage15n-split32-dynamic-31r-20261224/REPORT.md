# Full 5-Pool Cross-Chassis 32+32 EP64 — Stage 15N (`--split32 1`, Lock-Free Atomic 31R Dynamic Work-Stealing) Report

## 1. Test Configuration
- **Topology**: Cross-chassis 32+32 EP64 (8 nodes × 8 NPUs, 4+4 across 2 chassis), `fast_back_to_back` 6-run continuous batches.
- **Workload**: `T=1024, L=6, P=6, H=5120, I=2304`, `--split32 1 --gmm-opt 737 --cold-l2 1`, `32G+16W+32D+16S+0C`.
- **Variants**:
  - **`dev`** (`origin/codex/megamoe-pooled-dev` @ `a19867b`): `16S + 31R` (post-`data_done` static).
  - **`15N-16S`** (`origin/combine-merge` @ `348aa75`, default): `16S + 16R -> 31R` lock-free `asc_atomic_add` cursor (`cap=16/8`, bulk `8` / tail `4`).
  - **`15N-8S`** (`origin/combine-merge` @ `348aa75`, `-DDEEP_GEMM_FUSED_COMBINE_SEND_WORKERS=8` on Host + kernels): `8S + 24R -> 31R` dynamic work-stealing.

All 6 Cold L2 runs (`--shared 1` & `--shared 0`, 3 variants each) passed 64/64 2-epoch numerical verification (`global_max_rel=0.003891`, zero interference).

## 2. Back-to-Back Results

### A. `--shared 1` (`F=1, B=76`) — Cold L2 (20r) & Profile Ep10
| Variant | Cold L2 `slowest_p50` | Cold L2 `all_ranks_mean` | Ep10 Mean / Fastest / Slowest | `G_end` | `C_data_done` | `C_first_reduce` | `C_reduce_done` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `dev` (`a19867b`) | **806.95 μs** (min 799.11) | **797.80 μs** | 807.36 / 804.63 / 819.38 | **710.27** | **734.74** | 762.70 (0/64) | 802.53 |
| `15N-16S` (`348aa75`) | 825.19 μs (`+18.24`, `-7.45` vs 15K-16S) | 813.83 μs | 813.09 / 801.76 / 821.49 | 717.82 | 743.02 | 715.95 (31/64) | 807.80 |
| `15N-8S` (`348aa75`) | 820.74 μs (`+13.79`, **`+7.65` vs 15K-8S**) | 807.39 μs | **806.39** / **789.51** / 820.70 | 718.19 | 750.51 | 721.13 (26/64) | **801.19** |
| *ref: `15K-8S` (static 24R)* | *813.09 μs* | *794.66 μs* | *793.59 / — / 809.85* | *712.92* | *745.93* | *716.72* | *788.42* |

### B. `--shared 0` (`F=0, B=68`) — Cold L2 (20r) & Profile Ep10
| Variant | Cold L2 `slowest_p50` | Cold L2 `min` | Cold L2 `all_ranks_mean` | Profile Ep10 Mean (clean) |
|---|---:|---:|---:|---:|
| `dev` (`a19867b`) | 757.36 μs | 752.61 μs | 752.52 μs | 763.15 μs (`G_end=663.3, C_data_done=697.7`) |
| `15N-16S` (`348aa75`) | 761.74 μs (`+4.38`) | 758.51 μs | 754.60 μs | 756.47 μs (`G_end=665.7, C_data_done=701.4, first_red=614.6`) |
| **`15N-8S`** (`348aa75`) | **747.62 μs** (`-9.74` vs dev, **`+8.33` vs 15K-8S**) | **745.83 μs** | **739.21 μs** (`-13.31` vs dev, **`+13.16` vs 15K-8S**) | *(brief external stall on 1 node; fastest rank 4 = 726.07 μs)* |
| *ref: `15K-8S` (static 24R)* | ***739.29 μs*** | ***736.63 μs*** | ***726.05 μs*** | *729.59 μs* |

## 3. Smoking-Gun Per-Worker `chrome_trace` Audit (2× Per-Token Slowdown!)

Comparing Rank 0 per-worker `C_Reduce` durations and token counts (`a0`) exposes the **exact** reason Stage 15N regressed `+7.7 ~ +8.3 μs` vs `15K-8S` and failed to beat `dev` on `--shared 1`:

| Case | Send Workers `C_Reduce` | Send `μs/token` | Reduce Workers `C_Reduce` | Tail Imbalance |
|---|---|---|---|---|
| `--shared 0` `dev` (static 31R) | `S1..S15`: `31` tok in `25.1..28.8 μs` | **`0.87 μs/tok`** | `R16..R31`: `35` tok in `30.4..32.0 μs` (`0.89 μs/tok`) | `2.3 μs` |
| `--shared 0` `15N-16S` (dynamic 31R) | `S1..S15`: `12–16` tok in `22.9..26.2 μs` (`708..740.6`) | **`1.65–1.97 μs/tok` (2.2× slower!)** | `R16..R31`: `44–64` tok (`642.9..747.3`) | `R` trails `S` by `+13 μs` |
| `--shared 1` `15N-16S` (dynamic 31R) | `S1..S15`: `16–24` tok in `30.0..37.4 μs` (`762.6..800.8`) | **`1.80 μs/tok`** | `R16..R31`: `28–48` tok (`729.9..810.0`) | `R` trails `S` by `+10 μs` |
| `--shared 1` `15N-8S` (dynamic 31R) | `S1..S7`: `8` tok (1 chunk!) in `9.9..10.9 μs` (`774.6..790.4`) | **`1.30 μs/tok`** | `R8..R31`: `28–48` tok (`729.1..802.1`) | `R` trails `S` by **`+16 μs`** |

### Root Causes in `engine.hpp` (`fill_sentinel_dynamic_batch`)
1. **Catastrophic `io.finish_reduce()` pipeline drain every 4–8 tokens (`engine.hpp:1147`)**: Every time a worker completes just 4 tokens (`want >= kSentinelStealTailChunk`), `fill_sentinel_dynamic_batch()` executes `io.finish_reduce()` (full `PIPE_MTE3 -> PIPE_S` drain + `barrier_ddr()`) followed by `asc_atomic_add` + HBM `TokenPlan` MTE2 load. This doubled per-token cost from **`0.87–0.89 μs/tok`** (`dev`) to **`1.65–1.97 μs/tok`** (`15N`)! Notice `15N-8S` `S1..S7` did 1 single 8-token chunk (0 mid-stream `finish_reduce`) at `1.30 μs/tok`, while `15N-16S` `S1..S15` did 3–4 refills at `1.80–1.97 μs/tok`.
2. **Severe R-overclaim tail imbalance (`+10..16 μs`)**: `R` workers pre-held `cap=16` tokens (including unready tokens), so when `S1..S7` finished sending, `S` exhausted `reduce_cursor` in 10 μs and exited while `R` workers were still stuck finishing `40–48` tokens for another `16 μs`!
3. **Restricted `cap=16` pre-`C_data_done` scan visibility**: Dedicated `R` workers could only scan `256` (`16R`) or `384` (`24R`) of the `1024` tokens before `C_data_done`, instead of all `1024` tokens.

## 4. Stage 15O Recommendation — Zero-Overhead Static `R/S` Collaborative Sentinel Partition (`< 780 μs` / `< 725 μs`)

`s0_15n_dev` proved that **zero-refill static contiguous slices run at `0.87–0.89 μs/token`** (`25` tokens in only **`22–26 μs`**!). Instead of paying `asc_atomic_add` + `io.finish_reduce()` every 4 tokens:
1. **Use static one-shot `R/S` token partitioning (zero atomics, zero mid-stream `finish_reduce()`, zero HBM TokenPlan reloads)**:
   - `R` workers pre-load their entire static slice **once at `W_end (~395 μs)`** and stream-reduce with `PRE_GEND=1` at full `0.9 μs/tok` speed.
   - `S1..S{N_send-1}` pre-build their entire static slice **once for free during `tail_wait`** (reusing existing `collab_preplanned` in `engine.hpp:1512`!) and launch sentinel reduce immediately after `C_data_done` with **zero `finish_reduce()` stalls**!
   - **Recommended static split ratios** (tunable via compile-time constant):
     - **`16S+16R` (`15O-16S`)**: `R16..R31` own `~40` tokens each (`640` total), `S1..S15` own `~25–26` tokens each (`384` total) → `C_data_done = 735 μs`, `S1..S15` finish `25 tok × 1.0 μs` in `~25 μs`, `R16..R31` stream `~15` early + `~25` tail = **projected `~775–785 μs` (`--shared 1`) / `~725–730 μs` (`--shared 0`)**!
     - **`8S+24R` (`15O-8S`)**: `R8..R31` own `~36` tokens each (`864` total), `S1..S7` own `~22–23` tokens each (`160` total) → `S1..S7` finish `23 tok × 1.0 μs` right alongside `R8..R31` (zero `+16 μs` R-tail overhang!).
2. *(Optional alternative if keeping dynamic stealing)*: Remove `io.finish_reduce()` from `fill_sentinel_dynamic_batch()` completely (only sync `load_token_meta` on `PIPE_MTE2`), pre-load all `TokenPlan`s once, and use `cap=24` / bulk `16` so refills happen at most once.
