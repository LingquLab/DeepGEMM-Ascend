# EP64 Cross-Chassis (32+32) Full 5-Pool A/B: PR #23 (`3d340b1`) vs PR #23 + Stage 15I (`33015b1`)

- **Date**: 2026-12-24
- **Baseline (`dev`)**: `origin/codex/megamoe-pooled-dev` @ `3d340b17bf0ed08162b58d5992c20728bbb671c8` (`3d340b1`, PR #23: AIV `GmmDispatcher` + O(1) bitmask + full-L W pacing + smooth GMM2 feed, default `--gmm-opt 737`)
- **Candidate (`cm`)**: `origin/combine-merge` @ `33015b1960c018074d90411d9cc952828f3c0953` (`33015b1`, synced `origin/codex/megamoe-pooled-combine` @ `c5cc3d6`, PR #23 + Stage 15I Part A+B, default `--gmm-opt 737`)
  - **Part A**: Reverts Stage 15H's `scanned >= 8` early break, restoring full 8-token 2-stage pipeline and `streak >= 8` fast path while keeping `shared_out`-first coarse probe.
  - **Part B**: In 5-pool mode, launches streaming sentinel Reduce immediately after `S_end` clears `inactive_bank` and loads 28 KB plans (without waiting for `G_end`; `R0..R23` interleave all 1024 tokens, `S1..S7` 0 tokens).
- **Workload**: 8 nodes x 8 NPUs (64 ranks, cross-chassis 32+32 SuperPod), `32G+16W+16D+16S+16C` (Pool W auto-assists Pool C to 32C), `T=1024, L=6 (E=384), TopK=6, H=5120, I=2304, --gmm-opt 737, --cold-l2 1, --intra-node auto, --qp-ports auto`.
  - Cold L2 benchmark: `warmup=10, iterations=30` (20 measured rounds), `--verify 1` (64/64 ranks, 2 epochs).
  - 96-core Profile: `warmup=3, iterations=13` (10 measured rounds), `--profile 1`, ep13 cluster + `chrome_trace_rank0_rank0.json`.

---

## 1. Executive Summary

| Mode | Suite | `dev 3d340b1` `slowest_p50` | `cm 33015b1` `slowest_p50` | Delta (`slowest_p50`) | `dev` `all_ranks_mean` | `cm` `all_ranks_mean` | Delta (`all_ranks_mean`) | 64/64 2-Epoch Verify |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **`--shared 1` (`F=1, B=76`)** | Cold L2 20r (Set A) | `844.21 μs` | **`834.18 μs`** | **`-10.03 μs`** | `838.28 μs` | **`817.17 μs`** | **`-21.11 μs`** | PASS (`max_rel=0.003891`) |
| **`--shared 1` (`F=1, B=76`)** | Cold L2 20r (Set B repl.) | `846.29 μs` | **`832.66 μs`** | **`-13.63 μs`** | `838.08 μs` | **`815.89 μs`** | **`-22.19 μs`** | PASS (`max_rel=0.003891`) |
| **`--shared 1` (`F=1, B=76`)** | 96-Core Profile 10r (Set A) | `857.29 μs` | **`836.89 μs`** | **`-20.40 μs`** | `851.49 μs` | **`822.38 μs`** | **`-29.11 μs`** | — |
| **`--shared 0` (`F=0, B=68`)** | Cold L2 20r (Set A) | `813.77 μs` | **`804.06 μs`** (`min 799.62`) | **`-9.71 μs`** | `809.67 μs` | **`787.43 μs`** | **`-22.24 μs`** | PASS (`max_rel=0.003891`) |
| **`--shared 0` (`F=0, B=68`)** | 96-Core Profile 10r (Set A) | `830.17 μs` | **`810.73 μs`** | **`-19.44 μs`** | `826.31 μs` | **`795.29 μs`** | **`-31.02 μs`** | — |

Key takeaways:
1. **Clean wins across every mode and metric**: Stage 15I beats the new PR #23 baseline by **`-10.0 ~ -13.6 μs` (`slowest_p50`) / `-21.1 ~ -22.2 μs` (`all_ranks_mean`)** on `--shared 1` Cold L2 (replicated across two disjoint 8-node chassis sets), **`-9.71 μs` (`slowest_p50`) / `-22.24 μs` (`all_ranks_mean`)** on `--shared 0` Cold L2 (first sub-800 μs single-iteration min: **`799.62 μs`**), and **`-19.4 ~ -20.4 μs` (`slowest_p50`) / `-29.1 ~ -31.0 μs` (`all_ranks_mean`)** on 96-core Profile.
2. **Zero GMM slowdown and zero `C_Reduce`/GMM overlap**: `chrome_trace` confirms **0/64 ranks** have any overlap between `Pool G` and `C_Reduce`, and single-tile `GMM1` (`post_w_end` P50 `25.43 / 25.52 μs`) and `GMM2` (`post_w_end` P50 `11.53 / 11.48 μs`) match `dev` (`25.54 / 25.55 μs` and `11.53 / 11.54 μs`) to within noise (`G_end` is actually `0.74–0.88 μs` faster in `cm`).
3. **Major Stage 15J discovery (`-25 ~ -29 μs` additional upside)**: Because PR #23 sped up `Pool G` by ~180 μs (`G_end = 742.2 / 720.2 μs`), `S_end` (`740.2 / 718.3 μs`) is now only **`2.0 μs` before `G_end`** (vs ~95 μs under PR #22). As a result, `reset_inactive_bank()` + 28 KB plan load (`~26–29 μs`) triggered at `S_end` still executes **after `G_end`**, exposing a **`+29.27 μs` (`F=1`) / `+26.58 μs` (`F=0`)** dead gap before `C_first_reduce`! Moving that trigger to **`W_end` (`441.9 / 433.3 μs`, `~287–300 μs` before `G_end`)** unlocks another ~25–29 μs.

---

## 2. 96-Core Profile Breakdown (Epoch 13, 64-Rank Cluster Means)

### 2.1 `--shared 1` (`F=1, B=76`, Set A Zero Contamination)

| Metric (64-rank mean, μs) | `dev 3d340b1` | `cm 33015b1` | Delta (`cm - dev`) |
| --- | ---: | ---: | ---: |
| `D_end` | `318.18` | `318.46` | `+0.28` |
| `W_end` | `442.55` | `441.87` | `-0.68` |
| `G_end` (`busy` / AIC util) | `742.97` (`671.74` / `90.4%`) | **`742.23`** (`672.71` / `90.6%`) | **`-0.74`** |
| `S_end` | `741.03` | `740.19` | `-0.84` |
| `C_first_send` | `130.84` | `136.00` | `+5.16` |
| `C_data_done` | `788.53` | `788.29` | `-0.24` |
| `C_notify_done` | `805.33` | **`788.70`** | **`-16.63`** |
| `C_first_reduce` | `816.26` | **`771.50`** | **`-44.77`** |
| `C_first_reduce - G_end` (post-`G_end` gap) | `+73.29` | **`+29.27`** | **`-44.02`** |
| `C_reduce_done` | `853.94` | **`823.89`** | **`-30.05`** |
| `C_red_dur` (`reduce_done - first_reduce`) | `37.68` | `52.39` | `+14.71` *(pacing w/ data_done)* |
| **`C_end` (Ep13 Cluster Mean)** | `859.66` | **`830.40`** | **`-29.26`** |
| Ep13 Slowest / Fastest / Skew | `864.90 / 855.59 / 9.31` | **`846.94 / 813.26 / 33.68`** | `-17.96 / -42.33 / +24.37` |

### 2.2 `--shared 0` (`F=0, B=68`, Set A Zero Contamination)

| Metric (64-rank mean, μs) | `dev 3d340b1` | `cm 33015b1` | Delta (`cm - dev`) |
| --- | ---: | ---: | ---: |
| `D_end` | `310.54` | `311.79` | `+1.25` |
| `W_end` | `432.00` | `433.28` | `+1.28` |
| `G_end` (`busy` / AIC util) | `721.08` (`563.80` / `78.2%`) | **`720.20`** (`564.28` / `78.4%`) | **`-0.88`** |
| `S_end` | `719.20` | `718.26` | `-0.94` |
| `C_first_send` | `186.40` | `187.70` | `+1.30` |
| `C_data_done` | `764.93` | `771.22` | `+6.29` |
| `C_notify_done` | `781.73` | **`771.63`** | **`-10.10`** |
| `C_first_reduce` | `791.87` | **`746.78`** | **`-45.10`** |
| `C_first_reduce - G_end` (post-`G_end` gap) | `+70.79` | **`+26.58`** | **`-44.21`** |
| `C_reduce_done` | `822.98` | **`797.52`** | **`-25.46`** |
| `C_red_dur` (`reduce_done - first_reduce`) | `31.11` | `50.75` | `+19.64` *(pacing w/ data_done)* |
| **`C_end` (Ep13 Cluster Mean)** | `829.90` | **`803.52`** | **`-26.38`** |
| Ep13 Slowest / Fastest / Skew | `834.12 / 827.46 / 6.65` | **`825.69 / 783.47 / 42.22`** | `-8.43 / -43.99 / +35.57` |

---

## 3. Per-Tile `chrome_trace_rank0_rank0.json` Audit (`overlap_c_reduce` & GMM Single-Tile Latency)

### 3.1 `--shared 1` (`F=1, B=76`)

| Metric | `dev 3d340b1` | `cm 33015b1` | Delta |
| --- | ---: | ---: | ---: |
| Ranks with `c_first_reduce < g_end` (64 ranks) | `0 / 64` | **`0 / 64`** | `0` |
| `min / max (c_first_reduce - g_end)` across 64 ranks | `+56.40 / +89.25 μs` | **`+12.88 / +38.62 μs`** | `-43.52 / -50.63 μs` |
| `c_reduce_workers` (rank0) | `31` | `24` | `-7` |
| `GMM1` (`n=432`) `overlap_c_reduce` count | `0` | **`0`** | `0` |
| `GMM1` all P50 / `post_w_end` P50 / min | `26.30 / 25.54 / 24.55 μs` | **`26.02 / 25.43 / 24.68 μs`** | `-0.28 / -0.11 μs` |
| `GMM2` (`n=480`) `overlap_c_reduce` count | `0` | **`0`** | `0` |
| `GMM2` all P50 / `post_w_end` P50 / min | `11.95 / 11.53 / 10.78 μs` | **`11.83 / 11.53 / 10.36 μs`** | `-0.11 / +0.00 μs` |
| `SharedGMM1` (`n=72`) all P50 / `overlap_c_reduce` | `30.64 μs` / `n=0` | `32.40 μs` / **`n=0`** | `+1.76 μs` *(all pre-`W_end`)* |
| `SharedGMM2` (`n=80`) all P50 / `post_w_end` P50 / `overlap_c_reduce` | `13.93 / — μs` / `n=0` | **`13.65 / 11.52 μs`** / **`n=0`** | `-0.28 μs` |

### 3.2 `--shared 0` (`F=0, B=68`)

| Metric | `dev 3d340b1` | `cm 33015b1` | Delta |
| --- | ---: | ---: | ---: |
| Ranks with `c_first_reduce < g_end` (64 ranks) | `0 / 64` | **`0 / 64`** | `0` |
| `min / max (c_first_reduce - g_end)` across 64 ranks | `+51.17 / +85.36 μs` | **`+18.71 / +32.32 μs`** | `-32.46 / -53.04 μs` |
| `c_reduce_workers` (rank0) | `31` | `24` | `-7` |
| `GMM1` (`n=432`) `overlap_c_reduce` count | `0` | **`0`** | `0` |
| `GMM1` all P50 / `post_w_end` P50 / `last_100us` P50 / min | `26.21 / 25.55 / 25.49 / 24.69 μs` | **`26.52 / 25.52 / 25.42 / 24.60 μs`** | `+0.31 / -0.03 / -0.07 μs` |
| `GMM2` (`n=480`) `overlap_c_reduce` count | `0` | **`0`** | `0` |
| `GMM2` all P50 / `post_w_end` P50 / `last_100us` P50 / min | `11.84 / 11.54 / 11.51 / 10.38 μs` | **`11.80 / 11.48 / 11.31 / 10.42 μs`** | `-0.05 / -0.06 / -0.21 μs` |

---

## 4. Architecture Diagnosis & Stage 15J Optimization Path (`-25 ~ -29 μs` Remaining)

1. **Why Stage 15I had `0/64` overlap and a `+26.6 ~ +29.3 μs` post-`G_end` dead gap under PR #23**:
   - Under PR #22 (`d9c4b12`), `S_end` (`~825 μs`) finished `~95 μs` ahead of `G_end` (`~920 μs`), so triggering `reset_inactive_bank()` + 28 KB plan load at `S_end` completely hid its `~28 μs` cost behind `Pool G`.
   - Under PR #23 (`3d340b1`), `Pool G` reaches `90.6%` AIC utilization (`F=1`), pulling `G_end` down to **`742.2 μs`** (`F=1`) / **`720.2 μs`** (`F=0`) — only **`2.0 μs`** after `S_end` (`740.2` / `718.3 μs`).
   - Thus, Stage 15I's `reset_inactive_bank()` + plan load (`~28–29 μs`) executes **almost entirely after `G_end`**, pushing `C_first_reduce` out to `771.5 μs` (`F=1`, `+29.3 μs` after `G_end`) and `746.8 μs` (`F=0`, `+26.6 μs` after `G_end`).
2. **Stage 15J Recommendation — Move `reset_inactive_bank()` + plan load to `W_end` (`~442 / 433 μs`)**:
   - `Pool W` finishes at **`W_end = 441.9 μs` (`F=1`) / `433.3 μs` (`F=0`)**, leaving **`~287–300 μs` of free headroom before `G_end`** — more than 10x the `~28 μs` needed for `reset_inactive_bank()` + 28 KB plan load!
   - Once Pool W enters `run_reduce_helper` (after `W_end`, when `route_ready == epoch` is already satisfied since `D` completes `route_rdy` at `~25–28 μs`), all 16 W-helper AIVs (plus idle C-reduce AIVs) can immediately clear `inactive_bank` and load plans while `Pool G` is still running `442..742 μs`.
   - **Recommended Stage 15J A/B pair**:
     - **Stage 15J-A (Safe / Zero-Overlap)**: Pre-clear `inactive_bank` + load plans right after `W_end`, keep `C_Reduce` gated on `G_end` (`0/64` AIC overlap guaranteed). Expected to eliminate the `+26..+29 μs` dead gap directly → **`~805–810 μs` (`F=1`)** and **`~775–785 μs` (`F=0`)**.
     - **Stage 15J-B (True Streaming Overlap)**: Pre-clear `inactive_bank` + load plans right after `W_end`, allow `C_Reduce` to begin streaming immediately (or after a configurable threshold) so `C_Reduce` truly overlaps with late `GMM2`/`GMM1` tiles, and use `chrome_trace` to measure the exact net trade-off between `overlap_c_reduce` single-tile latency and `C_end` wall time.
   - **Secondary observation (Tail Skew)**: `cm` runs `c_reduce_workers = 24` (`S1..S7` stay out of Reduce, vs `dev`'s `31`), and `C_data_done → C_reduce_done` is `35.6 μs` (`F=1`) / `26.3 μs` (`F=0`). On the slowest rank (`rank=22` in `F=0`, `c_data_done=772.6 → c_reduce_done=819.9 = 47.3 μs`), enabling `S1..S7` to assist Reduce *only after `C_data_done`* (or dynamically work-stealing remaining tokens) may further compress `slowest_p50` tail skew (`33.7 / 42.2 μs`).

---

## 5. Build Artifacts & Verification Integrity

- Both revisions built cleanly from exact pinned commits with all binary SHA256 digests recorded in `summary.json`.
- All 64 ranks passed 2-epoch numerical verification (`335,544,320` elements/epoch, `global_max_rel = 0.003891`) on both `--shared 1` and `--shared 0`.
- `s1_prof`, `s0_cold`, `s0_prof`, and `s1_cold (cm)` completed with zero external NPU interference; `s1_cold` was additionally replicated across two disjoint 8-node cross-chassis sets (`Set A` and `Set B`) agreeing within `1.5–2.1 μs`.
