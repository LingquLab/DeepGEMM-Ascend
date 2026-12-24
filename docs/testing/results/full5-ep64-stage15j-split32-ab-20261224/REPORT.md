# EP64 Cross-Chassis (32+32) Full 5-Pool Stage 15J A/B Report (`dev c99b49e` vs `15J-A` vs `15J-B`, `--split32 0/1`)

- **Date**: 2026-12-24
- **Baseline (`dev`)**: `origin/codex/megamoe-pooled-dev` @ `c99b49ed5a91da6f3bccd340194fffe5f390188c` (`c99b49e`, `--split32 1` uses `16 Send + 16 Reduce`)
- **Candidate 1 (`15J-A`)**: `origin/combine-merge` @ `c0b16b9259a5e5b954dceb8480a3ced9245a8b20` (`c0b16b9`, default `DEEP_GEMM_COMBINE_SENTINEL_PRE_GEND=0`, `--split32 1` uses `8 Send + 24 Reduce`)
- **Candidate 2 (`15J-B`)**: `origin/combine-merge` @ `c0b16b9259a5e5b954dceb8480a3ced9245a8b20` (`c0b16b9`, `-DDEEP_GEMM_COMBINE_SENTINEL_PRE_GEND=1`, `--split32 1` uses `8 Send + 24 Reduce`)
- **Workload**: 8 nodes x 8 NPUs (64 ranks, cross-chassis 32+32 SuperPod), identical 8-node set with **zero external NPU interference** across all 6 primary suites.
  - `T=1024, L=6 (E=384), TopK=6, H=5120, I=2304, --gmm-opt 737, --cold-l2 1, --intra-node auto, --qp-ports auto`.
  - Cold L2: `warmup=10, iterations=30` (20 measured), `--verify 1` (64/64 ranks, 2 epochs).
  - 96-Core Profile: `warmup=2, iterations=10` (8 measured), `--profile 1`, Ep10 cluster + `chrome_trace_rank0_rank0.json`.

---

## 1. Executive Summary

### 1.1 Cold L2 20-Round Back-to-Back (`slowest_p50` / `all_ranks_mean`, all 64/64 2-Epoch Verify PASS `max_rel=0.003891`)

| Mode | `dev c99b49e` `slowest_p50` (`mean`) | `15J-A` `slowest_p50` (`mean`) | `15J-B` `slowest_p50` (`mean`) | Best vs `dev` | `15J-B` vs `15J-A` |
| --- | ---: | ---: | ---: | ---: | ---: |
| **`--shared 1, --split32 0`** (`C_send=8` all) | `844.57` (`838.83`) | `834.40` (`824.30`) | **`826.96`** (`805.23`) | **`15J-B -17.61 μs`** (`mean -33.60`) | **`-7.44 μs`** |
| **`--shared 1, --split32 1`** (`dev 16S` / `15J 8S`) | **`807.57`** (`798.70`) | `811.50` (`797.94`) | `812.26` (**`795.64`**) | `dev -3.93 μs` *(p50)* / `15J-B -3.06 μs` *(mean)* | `+0.76 μs` |
| **`--shared 0, --split32 1`** (`dev 16S` / `15J 8S`) | `756.39` (`752.76`) | `758.00` (`746.05`) | **`742.06`** (`min 737.61`, `mean 727.06`) | **`15J-B -14.33 μs`** (`mean -25.70`) | **`-15.94 μs`** |

*(Independent Set B replication on `--shared 0 --split32 1` confirmed `15J-A 760.18 μs` vs `15J-B 743.42 μs`, `min 739.95 μs`, `-16.76 μs`.)*

### 1.2 96-Core Profile (Epoch 10, 64-Rank Cluster Mean & Bench `slowest_p50`)

| Mode | `dev c99b49e` `p50` / Ep10 Mean | `15J-A` `p50` / Ep10 Mean | `15J-B` `p50` / Ep10 Mean | `15J-B` vs `dev` (Ep10 Mean) |
| --- | ---: | ---: | ---: | ---: |
| **`--shared 1, --split32 0`** | `859.93` / `857.86 μs` | `841.97` / `834.99 μs` | **`833.45` / `816.64 μs`** | **`-41.22 μs`** (`p50 -26.48 μs`) |
| **`--shared 1, --split32 1`** | **`806.39`** / `807.13 μs` | `812.93` / `800.13 μs` | `811.62` / **`794.69 μs`** | **`-12.44 μs`** *(Slowest `808.0` vs `819.6`)* |
| **`--shared 0, --split32 1`** | `764.29` / `764.96 μs` | `753.87` / `752.70 μs` | **`743.15` / `729.60 μs`** | **`-35.36 μs`** (`p50 -21.14 μs`) |

### 1.3 Direct Answers to Core Questions

1. **`--split32 1` vs `--split32 0` on `c99b49e` (same 8 nodes, `--shared 1`)**:
   - **`--split32 1` wins decisively across every variant**: `dev` improves `844.57 → 807.57 μs` (**`-37.00 μs`**), `15J-A` improves `834.40 → 811.50 μs` (**`-22.90 μs`**), `15J-B` improves `826.96 → 812.26 μs` (**`-14.70 μs`**), and workspace memory drops by `~710 MiB` (`1645 → 935 MiB`).
2. **`15J-B` (pre-`G_end` streaming overlap) vs `15J-A` (post-`G_end` gate)**:
   - **`15J-B` wins decisively whenever tokens can complete before `G_end`**: **`-15.94 μs`** (`742.06` vs `758.00 μs`) on `--shared 0 --split32 1` and **`-7.44 μs`** (`826.96` vs `834.40 μs`) on `--shared 1 --split32 0`.
   - Even with half the Send cores (`C_send=8` vs `dev C_send=16`), `15J-B` beats `dev` by **`-14.33 μs` Cold L2 / `-35.36 μs` Ep10 mean** on `--shared 0 --split32 1`, breaking the 750 μs barrier (`742.06 μs`, single-iter `min 737.61 μs`).
3. **Why `--shared 1 --split32 1` `15J-B` (`812.26 μs`) trailed `dev` (`807.57 μs`) by `+4.69 μs` on `slowest_p50` (despite winning `-12.44 μs` on Ep10 cluster mean)**:
   - **Cause 1 (`C_send=8` vs `dev C_send=16`)**: `C_data_done` is **`+12.34 μs` slower** in `15J-A/B` (`747.18 / 747.28 μs`) than `dev` (`734.94 μs`) because `dev` runs `16 Send` (`c_split=16:0`) while `15J` was pinned to `8 Send` (`c_split=8:0`).
   - **Cause 2 (Late `SharedGMM2` in `--split32 1`)**: In `--split32 0`, all 80 `SharedGMM2` tiles finish in `0–200 μs`, enabling `63/64` ranks to overlap `C_Reduce` with `Pool G` (`-63.1 μs` head start). In `--split32 1`, **all 80 `SharedGMM2` tiles run in `600–714 μs` (the final 100 μs before `G_end`)**, blocking all 1024 tokens from becoming ready until the very end of `Pool G` (only `18/64` ranks overlapped in `15J-B`).

---

## 2. 96-Core Profile Timeline Breakdown (Epoch 10, 64-Rank Means, μs)

### 2.1 `--shared 1 --split32 1`

| Metric | `dev c99b49e` (`16S+16R`) | `15J-A` (`8S+24R`) | `15J-B` (`8S+24R`) |
| --- | ---: | ---: | ---: |
| `D_end` / `W_end` | `169.81` / `396.18` | `169.63` / `392.01` | `171.12` / `392.77` |
| `G_end` (`AIC util`) | **`710.62`** (`93.0%`) | `714.17` (`92.9%`, `+3.55`) | `714.01` (`92.9%`, `+3.39`) |
| `S_end` | `708.70` | `712.13` | `712.00` |
| `C_data_done` | **`734.94`** | `747.18` (`+12.25`) | `747.28` (`+12.34`) |
| `C_notify_done` | `752.46` | **`747.86`** (`-4.60`) | **`748.18`** (`-4.27`) |
| `C_first_reduce` | `762.47` (`+51.84` post-`G`) | `734.24` (`+20.07` post-`G`) | **`720.18`** (`+6.17` mean; 18/64 pre-`G`) |
| `C_reduce_done` | `802.22` | `794.90` (`-7.32`) | **`789.36`** (`-12.86`) |
| **`C_end` (Ep10 Mean)** | `807.13` | `800.13` (`-7.00`) | **`794.69`** (`-12.44`) |

### 2.2 `--shared 1 --split32 0`

| Metric | `dev c99b49e` (`8S+24R`) | `15J-A` (`8S+24R`) | `15J-B` (`8S+24R`) |
| --- | ---: | ---: | ---: |
| `D_end` / `W_end` | `327.84` / `451.97` | `325.92` / `447.02` | `331.94` / `453.50` |
| `G_end` (`AIC util`) | `742.26` (`90.5%`) | `744.15` (`90.7%`, `+1.89`) | `746.71` (`90.5%`, `+4.45`) |
| `C_data_done` / `C_notify` | `786.92` / `803.85` | `785.73` / `786.14` | `792.60` / `793.01` |
| `C_first_reduce` | `814.39` (`+72.13` post-`G`) | `762.01` (`+17.86` post-`G`) | **`720.15`** (**`-26.56` pre-`G`**, 63/64 overlap!) |
| `C_reduce_done` | `852.27` | `830.32` (`-21.96`) | **`811.52`** (`-40.76`) |
| **`C_end` (Ep10 Mean)** | `857.86` | `834.99` (`-22.87`) | **`816.64`** (`-41.22`) |

### 2.3 `--shared 0 --split32 1`

| Metric | `dev c99b49e` (`16S+16R`) | `15J-A` (`8S+24R`) | `15J-B` (`8S+24R`) |
| --- | ---: | ---: | ---: |
| `D_end` / `W_end` | `177.49` / `388.31` | `170.51` / `390.89` | `172.33` / `390.93` |
| `G_end` (`AIC util`) | `663.45` (`84.6%`) | `668.65` (`84.5%`, `+5.19`) | **`666.31`** (`84.8%`, `+2.86`) |
| `C_data_done` / `C_notify` | `699.95` / `716.56` | `704.33` / `704.74` | `702.91` / `703.33` |
| `C_first_reduce` | `727.04` (`+63.58` post-`G`) | `682.86` (`+14.21` post-`G`) | **`618.54`** (**`-47.77` pre-`G`**, 64/64 overlap!) |
| `C_reduce_done` | `759.69` | `747.21` (`-12.47`) | **`724.40`** (`-35.28`) |
| **`C_end` (Ep10 Mean)** | `764.96` | `752.70` (`-12.27`) | **`729.60`** (`-35.36`) |

---

## 3. `chrome_trace` Per-Tile GMM Audit (`W_end..W_end+50us` Pre-Clear & `15J-B` `overlap_c_reduce`)

### 3.1 `W_end` Pre-Clear Window (`[W_end, W_end+50us]`) Impact on Single-Tile `GMM1` / `GMM2`

| Suite | `GMM1` `[W_end, +50us]` P50 / Mean (`dev` vs `15J-A` vs `15J-B`) | `GMM2` `[W_end, +50us]` P50 / Mean (`dev` vs `15J-A` vs `15J-B`) | Total `G_end` Delta (`15J-A` / `15J-B` vs `dev`) |
| --- | --- | --- | --- |
| `--shared 1, --split32 1` | `25.56/25.94` vs `25.98/27.62` vs `26.51/26.83` | `11.69/11.88` vs `12.77/14.88` vs `11.88/12.32` | `+3.55 μs` / `+3.39 μs` |
| `--shared 1, --split32 0` | `25.69/25.81` vs `26.25/27.21` vs `26.28/26.62` | `11.71/11.77` vs `12.31/13.79` vs `11.89/12.57` | `+1.89 μs` / `+4.45 μs` |
| `--shared 0, --split32 1` | `25.69/25.98` vs `26.27/26.99` vs `25.81/26.14` | `12.03/12.71` vs `12.21/13.32` vs `11.57/12.08` | `+5.19 μs` / `+2.86 μs` |

Observation: Moving `reset_inactive_bank()` to `W_end` creates a modest, localized `+0.8..+3.0 μs` HBM write bump on tiles inside `[W_end, W_end+50us]`, adding `+1.9..+3.6 μs` to `G_end` — far smaller than the `~28 μs` previously exposed after `G_end`.

### 3.2 `15J-B` `overlap_c_reduce` Single-Tile Latency (True Pre-`G_end` Streaming Overlap)

| Suite | Overlapping Ranks (of 64) | `min / max (c_first_reduce - g_end)` | `GMM1` `overlap_c_reduce` (n, P50 / Mean) vs `dev last_100us` | `GMM2` `overlap_c_reduce` (n, P50 / Mean) vs `dev last_100us` | `SharedGMM2` `overlap_c_reduce` | Net End-to-End Gain (`15J-B` vs `dev`) |
| --- | --- | ---: | --- | --- | --- | --- |
| **`--shared 1, --split32 0`** | **`63 / 64`** | `-63.09 / +3.87 μs` | `n=5`: `25.47 / 25.80` vs `25.50 / 25.67` (**`+0.13 μs`**) | `n=68`: `12.04 / 12.42` vs `11.28 / 11.72` (**`+0.71 μs` ≈ 6%**) | `n=10`: `11.45 / 11.75` (`0 μs`) | Cold L2 **`-17.61 μs`** / Ep10 Mean **`-41.22 μs`** |
| **`--shared 0, --split32 1`** | **`64 / 64`** | `-71.94 / -23.24 μs` | `n=7`: `25.71 / 26.05` vs `25.44 / 25.61` (**`+0.43 μs`**) | `n=62`: `11.54 / 11.71` vs `11.47 / 11.56` (**`+0.15 μs` ≈ 1.3%**) | N/A | Cold L2 **`-14.33 μs`** / Ep10 Mean **`-35.36 μs`** |
| `--shared 1, --split32 1` | `18 / 64` *(rank0=0)* | `-22.73 / +26.30 μs` | `n=0` on rank0 (`last_100us 25.38` vs `dev 25.42`) | `n=0` on rank0 (`last_100us 11.76` vs `dev 11.64`) | `n=0` *(all 80 tiles at 600-800 us)* | Cold L2 `+4.69 μs` *(8S vs 16S)* / Ep10 Mean **`-12.44 μs`** |

Note on `15J-A`'s `c_first_reduce - g_end` (`+11.9..+20.1 μs`): `reset_inactive_bank()` did finish at `W_end`, so the remaining gap after `G_end` is purely waiting for remote `C_Send` (`8 Send` cores) to finish delivering all `P=6` routed contributions for the first ready token (plus `S1..S7` joining Reduce after `C_data_done`).

---

## 4. Next-Step Recommendations (Stage 15K → Sub-790 μs `--shared 1` & ~735 μs `--shared 0`)

1. **Lock `15J-B` (`PRE_GEND=1`) as the winning Combine strategy**: Single-tile `GMM2` overlap penalty is only `1.3%` (`+0.15 μs` in `F=0`) to `6%` (`+0.71 μs` in `F=1`), yielding a **9x–12x end-to-end ROI**.
2. **Explore `--split32 1` Combine core split (`12 Send + 20 Reduce` / `16 Send + 16 Reduce`)**: `C_send=8` costs `+12.3 μs` on `C_data_done` in `--shared 1 --split32 1` compared to `dev`'s `16 Send`. Restoring `12` or `16` Send cores with `15J-B` directly removes that `+12.3 μs` deficit while retaining pre-`G_end` streaming overlap.
3. **Schedule `SharedGMM2` early (`0–200 μs`) in `--split32 1`**: Under `--split32 0`, early `SharedGMM2` unlocks `63/64` rank streaming overlap (`-41.2 μs` cluster mean); moving `SharedGMM2` out of the `600–714 μs` tail in `--split32 1` will unlock the same `15J-B` overlap gain on `--shared 1 --split32 1`, projecting **`~785–792 μs`** Cold L2!
