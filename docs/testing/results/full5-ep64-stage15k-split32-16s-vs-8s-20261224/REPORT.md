# EP64 Cross-Chassis (32+32) Full 5-Pool Stage 15K Report (`dev a19867b` vs `15K-16S` vs `15K-8S`, `--split32 1`)

- **Date**: 2026-12-24
- **Baseline (`dev`)**: `origin/codex/megamoe-pooled-dev` @ `a19867b6422d3e3e974901774017b2ff28113fb4` (`a19867b`, `16 Send + 16 Reduce`, 31-worker post-`data_done` Reduce)
- **Candidate 1 (`15K-16S`)**: `origin/combine-merge` @ `00353f54e52facf9e74f3b182ccaac3bee44ee80` (`00353f5`, default `PRE_GEND=1`, `16 Send + 16 Reduce`, 16 dedicated Reduce workers)
- **Candidate 2 (`15K-8S`)**: `origin/combine-merge` @ `00353f54e52facf9e74f3b182ccaac3bee44ee80` (`00353f5`, `-DDEEP_GEMM_FUSED_COMBINE_SEND_WORKERS=8` on Host + both `.asc` kernels, `8 Send + 24 Reduce`, 24 dedicated Reduce workers)
- **Workload**: 8 nodes x 8 NPUs (64 ranks, cross-chassis 32+32 SuperPod), `--split32 1 --gmm-opt 737 --cold-l2 1 --intra-node auto --qp-ports auto`, `T=1024, L=6 (E=384), TopK=6, H=5120, I=2304`. All runs passed 64/64 2-epoch numerical verification (`335,544,320` elems/epoch, `global_max_rel=0.003891`).

---

## 1. Executive Summary (`15K-8S` Crushes `15K-16S` by `~20–23 μs` on Both Modes)

### 1.1 Cold L2 20-Round Back-to-Back (`slowest_p50` / `all_ranks_mean`)

| Mode | `dev a19867b` (`16S+16R`, 31R) | `15K-16S` (`16S+16R`, 16R) | `15K-8S` (`8S+24R`, 24R) | `15K-8S` vs `15K-16S` | `15K-8S` vs `dev` |
| --- | ---: | ---: | ---: | ---: | ---: |
| **`--shared 1` (`F=1, B=76`)** | **`809.22`** (`798.27`) | `832.64` (`810.56`) | `813.09` (**`794.66`**) | **`-19.55 μs`** (`mean -15.90`) | `+3.87 μs` (`mean -3.61`) |
| **`--shared 0` (`F=0, B=68`)** | `755.75` (`752.63`) | `761.94` (`748.04`) | **`739.29`** (`min 736.63`, **`mean 726.05`**) | **`-22.65 μs`** (`mean -21.99`) | **`-16.46 μs`** (**`mean -26.58`**) |

### 1.2 96-Core Profile (Epoch 10, 64-Rank Cluster Means & Bench `slowest_p50`)

| Mode | `dev a19867b` `p50` / Ep10 Mean | `15K-16S` `p50` / Ep10 Mean | `15K-8S` `p50` / Ep10 Mean | `15K-8S` vs `dev` (Ep10 Mean) |
| --- | ---: | ---: | ---: | ---: |
| **`--shared 1` (`F=1, B=76`)** | **`808.60`** / `813.36 μs` | `830.41` / `812.35 μs` | `812.56` / **`793.59 μs`** | **`-19.77 μs`** *(Slowest `809.9` vs `824.6`)* |
| **`--shared 0` (`F=0, B=68`)** | `763.08` / `763.31 μs` | `760.86` / `752.37 μs` | **`744.44` / `729.59 μs`** | **`-33.72 μs`** *(Slowest `743.4` vs `768.1`)* |

---

## 2. Exact Root-Cause Breakdown (`C_data_done` vs `C_reduce_done` / `c_reduce_workers`)

### 2.1 `--shared 1 --split32 1` (Ep10, 64-Rank Means, μs)

| Metric | `dev a19867b` (`16S`, 31R) | `15K-16S` (`16S`, 16R) | `15K-8S` (`8S`, 24R) | Takeaway |
| --- | ---: | ---: | ---: | --- |
| `G_end` (`AIC util`) | `710.58` (`93.0%`) | `714.15` (`92.9%`) | `712.92` (`93.1%`) | `+2.3–3.6 μs` from `W_end` pre-clear |
| `C_data_done` | **`734.61`** | `739.89` (`-6.04` vs `8S`) | `745.93` (`+11.33` vs `dev`) | `16S` only saves `6.0 μs` on send |
| `C_first_reduce` | `768.59` (`0/64` ov) | `716.95` (`25/64` ov) | **`716.72`** (`28/64` ov) | Late `SharedGMM2` (600–714 μs) caps overlap |
| `C_reduce_done` | `808.31` | `807.11` (`+18.70` vs `8S`) | **`788.42`** | **16R adds `+18.7 μs` tail vs 24R!** |
| Post-`C_data_done` Reduce tail | `73.70` *(incl. notify/wait)* | `67.22` | **`42.49`** | `24R` is `24.7 μs` tighter post-`data_done` |
| **`C_end` (Ep10 Mean)** | `813.36` | `812.35` (`-1.01`) | **`793.59`** (**`-19.77 μs`**) | **`15K-8S` wins decisively over `15K-16S`** |

### 2.2 `--shared 0 --split32 1` (Ep10, 64-Rank Means, μs)

| Metric | `dev a19867b` (`16S`, 31R) | `15K-16S` (`16S`, 16R) | `15K-8S` (`8S`, 24R) | Takeaway |
| --- | ---: | ---: | ---: | --- |
| `G_end` (`AIC util`) | `664.53` (`84.5%`) | `669.16` (`84.4%`) | `667.56` (`84.7%`) | Only `+3.0 μs` with `62/64` rank overlap |
| `C_data_done` | **`698.21`** | `700.67` (`-2.18` vs `8S`) | `702.84` (`+4.64` vs `dev`) | `16S` saves only `2.2 μs` on send |
| `C_first_reduce` | `725.41` (`0/64` ov) | `628.31` (`64/64` ov) | **`625.75`** (`62/64` ov) | Streaming starts `~42 μs` before `G_end` |
| `C_reduce_done` | `758.19` | `747.29` (`+22.83` vs `8S`) | **`724.46`** | **16R adds `+22.8 μs` tail vs 24R!** |
| Post-`C_data_done` Reduce tail | `59.98` | `46.62` | **`21.62`** | `24R` finishes only `21.6 μs` after `data_done` |
| **`C_end` (Ep10 Mean)** | `763.31` | `752.37` (`-10.93`) | **`729.59`** (**`-33.72 μs`**) | **First sub-740 μs Cold L2 (`739.29 μs`)!** |

---

## 3. `chrome_trace` Per-Tile GMM Audit (`overlap_c_reduce` & `SharedGMM2`)

- **`--shared 0 --split32 1`** (`15K-8S` rank0: `62/64` cluster ranks overlap, `min -67.13 μs`):
  - `GMM1` (`overlap_c_reduce n=6`): P50 `26.18 / mean 26.29 μs` (vs `dev last_100us` `25.35 / 25.58 μs`, `+0.71 μs`).
  - `GMM2` (`overlap_c_reduce n=82`): P50 **`11.51 / mean 11.79 μs`** (vs `dev last_100us` `11.43 / 12.00 μs` — **zero slowdown**!).
  - `15K-16S` (`overlap_c_reduce` `GMM1 n=24` `25.54 / 25.58`, `GMM2 n=66` `11.29 / 12.36 μs`): also negligible GMM impact; its loss is 100% due to having only `16` reducers.
- **`--shared 1 --split32 1`**:
  - All 3 variants schedule **80/80 `SharedGMM2` tiles in `600_800` (`last_100us_before_gend`)** (`P50 11.35–11.36 μs`).
  - `GMM1` (`last_100us` P50): `dev 25.18` vs `15K-16S 25.35` vs `15K-8S 25.49 μs`.
  - `GMM2` (`last_100us` P50): `dev 11.59` vs `15K-16S 11.68` vs `15K-8S 11.41 μs`.

---

## 4. Next-Step Verdict (Stage 15L)

1. **Revert `--split32 1` default back to `8 Send + 24 Reduce` (`kFusedCombineSendWorkers = 8`)**: Without dynamic work-stealing by Send workers, `16S+16R` loses `~20–23 μs` to `8S+24R` across both `--shared 1` and `--shared 0` because cutting reducers from 24 → 16 inflates post-`data_done` Reduce tail by `+19..+25 μs` while saving only `2–6 μs` on `C_data_done`.
2. **Unlock `--shared 1 --split32 1` sub-790 μs**:
   - **High-leverage #1**: Schedule `SharedGMM2` early (`0–200 μs`, matching `--split32 0`) OR allow `15K-8S` to pre-reduce the 6 routed experts before `shared_out` arrives, freeing all 1024 tokens from the `600–714 μs` `SharedGMM2` barrier.
   - **High-leverage #2**: Let `S1..S7` (after finishing `C_data_done`) dynamically **work-steal** remaining unstarted tokens from `R0..R23` (31-worker tail burst, zero static pre-assignment penalty before `C_data_done`).
