# Full5 EP64 Cross-Cabinet Stage 15T (`--split32 1`, Unified 0-Probe 31-Core Equal Split) A/B Report

- **Date**: 2026-12-24
- **Topology**: 8 nodes × 8 NPUs = **EP64** (`4 + 4` cross-cabinet, `--split32 1`, `--intra-node auto`, `--qp-ports auto`: `six_port_qps=24, two_port_qps=8, d_split=24:8, c_split=16:0`)
- **Shape**: `T=1024, E=384 (L=6), P=6, H=5120, I=2304`, `--gmm-opt 737`, `--cold-l2 1`, `cores=(32G+16W+32D+16S+0C)`, `route=balanced`, `fp32=0, rms=0`
- **Baseline (`dev`)**: `origin/codex/megamoe-pooled-dev` @ `a19867b6422d3e3e974901774017b2ff28113fb4`
- **Candidate (`15T-16S`)**: `origin/combine-merge` @ `3c9bcc68437df73d81e6ce20846170d8c6e70306` (default macro `16S+16R -> 31R`, `PRE_GEND=1`; net -43 LOC vs `5b6859f`, **zero** `head_start` magic numbers, **zero** `F==0` vs `F>=1` special branches)
- **Execution Hygiene**: Same clean 8-node `4 + 4` cross-cabinet set, zero external NPU processes (`blocked_by_other=false`), back-to-back A/B within each run, 2-epoch 64/64 numerical verification (`335,544,320` elements/epoch) before timed runs.

---

## 1. Executive Summary (Mean & Tail Latency Side-by-Side)

Stage 15T (`3c9bcc6`) unifies `--shared 0` and `--shared 1` (as well as arbitrary `F` / `BS`) onto a single parameter-free path: all 31 reducers (`15S = 495`, `16R = 529` Latin-square rotated, `33 tok/core`) wait on their local `p.data_done + s_peer` signal and launch a **0-probe continuous 3-stage pipeline** with zero serial `asc_load_dev` fallback.

Both mean latency and slowest-rank tail latency beat `dev` decisively on both modes, with **zero 64-rank distribution overlap** between `15T-16S` and `dev`:

| Mode | Metric | `dev` (`a19867b`) | `15S-16S` (`5b6859f`) | `15T-16S` (`3c9bcc6`) | Delta (`15T - dev`) |
| --- | --- | ---: | ---: | ---: | ---: |
| **`--shared 0` (`F=0, B=68`)** | **Cold L2 `all_ranks_mean` (20r)** | 751.42 μs | 733.38 μs | **731.41 μs** | **-20.01 μs** |
| | **Profile Ep10 64-Rank `Cluster Mean`** | 762.91 μs | 735.77 μs | **735.83 μs** | **-27.08 μs** |
| | **Profile Ep10 64-Rank `p50`** | 762.54 μs | 736.80 μs | **735.49 μs** | **-27.05 μs** |
| | **Cold L2 `slowest_p50` (20r)** | 755.48 μs | 746.46 μs | **743.80 μs** | **-11.68 μs** |
| | Cold L2 `slowest_mean` / `min` / `p95` | 755.53 / 752.07 / 763.17 | 746.90 / 743.32 / 751.47 | **744.25 / 739.48 / 752.78** | **-11.28 / -12.59 / -10.39 μs** |
| | Profile 8r `slowest_p50` / `all_ranks_mean` | 763.82 / 759.61 μs | 745.02 / 731.86 μs | **744.73 / 732.56 μs** | **-19.09 / -27.05 μs** |
| | Profile Ep10 64-Rank `c_end` `[min..p95..max]` | `[760.01..765.89..766.97]` | `[723.1..744.0..747.0]` | **`[725.74..743.40..752.59]`** | **-14.38 μs max** (0 overlap) |
| **`--shared 1` (`F=1, B=76`)** | **Cold L2 `all_ranks_mean` (20r)** | 797.32 μs | 783.53 μs | **784.20 μs** | **-13.12 μs** |
| | **Profile Ep10 64-Rank `Cluster Mean`** | 805.86 μs | 785.00 μs | **784.06 μs** | **-21.80 μs** |
| | **Profile Ep10 64-Rank `p50`** | 805.34 μs | 784.60 μs | **784.19 μs** | **-21.15 μs** |
| | **Cold L2 `slowest_p50` (20r)** | 807.69 μs | 795.19 μs | **796.63 μs** | **-11.06 μs** |
| | Cold L2 `slowest_mean` / `min` / `p95` | 806.59 / 798.43 / 814.62 | 795.79 / 792.94 / 801.49 | **796.56 / 792.10 / 803.14** | **-10.03 / -6.33 / -11.48 μs** |
| | Profile 8r `slowest_p50` / `all_ranks_mean` | 810.41 / 800.59 μs | 793.27 / 783.11 μs | **794.94 / 782.23 μs** | **-15.47 / -18.36 μs** |
| | Profile Ep10 64-Rank `c_end` `[min..p95..max]` | `[801.60..810.07..812.71]` | `[776.8..792.6..797.9]` | **`[775.74..793.34..797.34]`** | **-15.37 μs max** (0 overlap) |

- **Correctness**: 64/64 ranks passed 2-epoch numerical verification on both `--shared 0` and `--shared 1` (`global_max_rel = 0.003891`, identical to `dev`).
- **`S` vs `R` Balance on `--shared 0`**: Removing `head_start = 20` collapsed the `17.6 μs` `S/R` imbalance observed in Stage 15S down to **`0.2 μs`** on both Rank 0 (`726.5` vs `726.3 μs`) and Slowest Rank 23 (`745.0` vs `744.8 μs`). Across all 64 ranks, `rd - dd` sits in a razor-tight **`29.06–32.18 μs`** band (`p50 = 30.81 μs` vs `dev` `59.68 μs`, max `-35.68 μs` vs `dev`).

---

## 2. Per-Worker `S` vs `R` Alignment Audit (`chrome_trace`)

| Mode & Trace | `S` `notify→red` Gap (`min/p50/max`) | `S` Span & Dur (`min–max`, `p50 μs/tok`) | `R` Span & Dur (`min–max`, `p50 μs/tok`) | `|S_end - R_end|` |
| --- | --- | --- | --- | ---: |
| **`--shared 0` `15T` Rank 0** | **`1.2 / 1.3 / 2.2 μs`** | `[690.1, 726.5]`, `26.3–30.3 μs` (`0.894`) | `[689.0, 726.3]`, `28.3–31.2 μs` (`0.882`) | **0.2 μs** |
| **`--shared 0` `15T` Slowest Rank 23** | **`1.2 / 1.5 / 2.2 μs`** | `[713.9, 745.0]`, `27.0–30.5 μs` (`0.903`) | `[707.7, 744.8]`, `27.9–30.8 μs` (`0.891`) | **0.2 μs** |
| `--shared 0` `dev` Rank 0 | `13.0 / 13.8 / 14.8 μs` | `[725.0, 755.0]`, `26.0–29.4 μs` (`0.900`) | `[725.0, 758.5]`, `29.9–33.3 μs` (`0.889`) | 3.5 μs |
| `--shared 0` `dev` Slowest Rank 61 | `18.8 / 20.2 / 21.2 μs` | `[728.9, 758.7]`, `25.2–29.5 μs` (`0.900`) | `[728.9, 761.8]`, `30.3–32.6 μs` (`0.900`) | 3.1 μs |
| **`--shared 1` `15T` Rank 0** | **`1.2 / 1.3 / 12.6 μs`** | `[741.3, 779.8]`, `28.9–32.5 μs` (`0.964`) | `[731.2, 782.0]`, `31.0–33.8 μs` (`0.967`) | **2.2 μs** |
| **`--shared 1` `15T` Slowest Rank 10** | **`1.4 / 1.4 / 12.8 μs`** | `[754.4, 792.4]`, `30.1–33.5 μs` (`0.994`) | `[746.5, 789.5]`, `31.2–33.2 μs` (`0.973`) | **2.9 μs** |
| `--shared 1` `dev` Rank 0 | `5.7 / 6.9 / 8.0 μs` | `[760.8, 798.5]`, `30.8–37.6 μs` (`1.065`) | `[760.8, 800.5]`, `35.2–39.4 μs` (`1.066`) | 2.0 μs |
| `--shared 1` `dev` Slowest Rank 40 | `2.9 / 3.9 / 5.4 μs` | `[758.9, 801.3]`, `30.4–41.4 μs` (`1.081`) | `[758.9, 808.1]`, `35.4–48.2 μs` (`1.074`) | 6.8 μs |

---

## 3. Audit of `C_Reduce` & `W_end` Pre-Clear Impact on `GMM1` / `GMM2` / `SharedGMM2`

### 3.1 64-Rank `G_end` & `W_end` Distribution (Profile Ep10)

| Mode | Metric | `dev` (`min / p50 / mean / p95 / max`) | `15T-16S` (`min / p50 / mean / p95 / max`) | Delta (`mean` / `p50`) |
| --- | --- | --- | --- | ---: |
| `--shared 0` | **`G_end`** | `648.77 / 663.07 / 662.93 / 671.76 / 675.15` | `650.10 / 663.53 / 664.29 / 676.92 / 686.99` | **`+1.36 μs (+0.21%)` / `+0.46 μs (+0.07%)`** |
| `--shared 0` | `W_end` | `378.50 / 389.51 / 389.05 / 394.45 / 397.44` | `383.10 / 390.17 / 390.02 / 396.77 / 397.85` | `+0.97 μs` / `+0.66 μs` |
| `--shared 0` | `rd - dd` | `47.77 / 59.68 / 59.58 / 66.06 / 67.86` | **`29.06 / 30.81 / 30.68 / 31.87 / 32.18`** | **`-28.90 μs` / `-28.87 μs`** |
| `--shared 1` | **`G_end`** | `701.85 / 708.82 / 709.13 / 717.93 / 722.63` | `703.96 / 711.04 / 711.47 / 719.51 / 727.90` | **`+2.34 μs (+0.33%)` / `+2.22 μs (+0.31%)`** |
| `--shared 1` | `W_end` | `382.21 / 395.15 / 395.37 / 401.49 / 405.92` | `384.92 / 393.82 / 393.39 / 398.53 / 404.89` | `-1.98 μs` / `-1.33 μs` |
| `--shared 1` | `rd - dd` | `50.21 / 67.43 / 67.40 / 74.56 / 79.10` | **`32.14 / 34.65 / 35.01 / 38.03 / 39.15`** | **`-32.39 μs` / `-32.78 μs`** |

### 3.2 Single-Tile `GMM1` / `GMM2` / `SharedGMM2` Timing (`All Tiles` vs `[W_end, W_end+50 μs]` Pre-Clear Window vs `C_Reduce` Overlap)

| Mode & Trace | Op | All Tiles (`p50 / mean`, `n`) | `[W_end, W_end+50 μs]` (`p50 / mean`, `n`) | Outside `W` Window (`p50 / mean`) | `C_Reduce` Overlap (`n_ov`) |
| --- | --- | --- | --- | --- | ---: |
| **`--shared 0` `15T` Rank 0** (`W=388.6`) | `GMM1` | `26.38 / 27.87` (`432`) | `25.99 / 26.13` (`69`) | `26.61 / 28.20` | **0** |
| `--shared 0` `dev` Rank 0 (`W=382.0`) | `GMM1` | `26.24 / 27.51` (`432`) | `25.43 / 26.02` (`40`) | `26.32 / 27.66` | 0 |
| **`--shared 0` `15T` Rank 0** | `GMM2` | `11.71 / 12.50` (`480`) | `11.93 / 12.66` (`42`) | `11.67 / 12.48` | **0** |
| `--shared 0` `dev` Rank 0 | `GMM2` | `11.81 / 12.59` (`480`) | `11.61 / 11.77` (`90`) | `11.91 / 12.78` | 0 |
| **`--shared 0` `15T` Slowest Rank 23** (`W=392.3`) | `GMM1` | `26.51 / 27.84` (`432`) | `26.52 / 26.86` (`55`) | `26.50 / 27.98` | **0** |
| `--shared 0` `dev` Slowest Rank 61 (`W=386.8`) | `GMM1` | `25.94 / 27.56` (`432`) | `25.40 / 25.86` (`54`) | `26.09 / 27.80` | 0 |
| **`--shared 0` `15T` Slowest Rank 23** | `GMM2` | `11.86 / 12.60` (`480`) | `11.96 / 13.03` (`67`) | `11.81 / 12.53` | **0** |
| `--shared 0` `dev` Slowest Rank 61 | `GMM2` | `11.80 / 12.76` (`480`) | `11.62 / 11.68` (`66`) | `11.85 / 12.93` | 0 |
| **`--shared 1` `15T` Rank 0** (`W=392.0`) | `GMM1` | `26.01 / 27.44` (`432`) | `25.68 / 25.77` (`63`) | `26.21 / 27.73` | **0** |
| `--shared 1` `dev` Rank 0 (`W=394.4`) | `GMM1` | `26.39 / 27.85` (`432`) | `25.64 / 25.95` (`58`) | `26.54 / 28.14` | 0 |
| **`--shared 1` `15T` Rank 0** | `GMM2` | `11.82 / 12.51` (`480`) | `11.85 / 12.23` (`78`) | `11.82 / 12.57` | **0** |
| `--shared 1` `dev` Rank 0 | `GMM2` | `11.79 / 12.42` (`480`) | `11.97 / 12.36` (`58`) | `11.77 / 12.43` | 0 |
| **`--shared 1` `15T` Rank 0** | `SharedGMM2` | `11.29 / 11.43` (`80`) | `—` (`n=0`) | `11.29 / 11.43` | **0** |
| `--shared 1` `dev` Rank 0 | `SharedGMM2` | `11.47 / 11.50` (`80`) | `—` (`n=0`) | `11.47 / 11.50` | 0 |
| **`--shared 1` `15T` Slowest Rank 10** (`W=389.4`) | `GMM1` | `26.05 / 27.85` (`432`) | `25.73 / 26.70` (`48`) | `26.08 / 28.00` | **0** |
| `--shared 1` `dev` Slowest Rank 40 (`W=395.6`) | `GMM1` | `25.94 / 27.33` (`432`) | `25.60 / 25.71` (`71`) | `26.02 / 27.65` | 0 |
| **`--shared 1` `15T` Slowest Rank 10** | `GMM2` | `11.92 / 13.11` (`480`) | `12.62 / 14.15` (`55`) | `11.89 / 12.98` | **0** |
| `--shared 1` `dev` Slowest Rank 40 | `GMM2` | `11.75 / 12.95` (`480`) | `11.55 / 11.74` (`40`) | `11.80 / 13.06` | 0 |
| **`--shared 1` `15T` Slowest Rank 10** | `SharedGMM2` | `11.56 / 11.75` (`80`) | `—` (`n=0`) | `11.56 / 11.75` | **0** |
| `--shared 1` `dev` Slowest Rank 40 | `SharedGMM2` | `11.35 / 11.45` (`80`) | `—` (`n=0`) | `11.35 / 11.45` | 0 |

### 3.3 Verdict on `C_Reduce` and `W_end` Pre-Clear Impact

1. **`C_Reduce` impact on `GMM1/GMM2/SharedGMM2` = strictly ZERO**: across all four `15T` traces (`--shared 0` & `--shared 1`, Rank 0 & Slowest Rank), **`n_ov = 0`** because unified 0-probe `R` workers wait until their paired local `p.data_done` signal (after `G_end`) before touching `return_buf` / `shared_out`.
2. **`W_end` pre-clear impact = tiny localized HBM-write ripple (`+0.2–0.3%` on `G_end`), dwarfed 15× by Combine savings**:
   - Across all 432/480/80 tiles, full-run `GMM1` / `GMM2` / `SharedGMM2` P50 and Mean stay within **`±0.5 μs`** of `dev` (and on several traces `15T` is slightly faster).
   - Inside the ~50 μs post-`W_end` pre-clear window (`~42–78` tiles, ~10–15% of tiles), `GMM2` shows a minor localized mean lift on slowest ranks (`+1.35 μs` on `--shared 0` rank 23, `+2.41 μs` on `--shared 1` rank 10; `-0.13 μs` on `--shared 1` rank 0), which translates to only **`+1.36 μs (+0.21%)`** (`--shared 0`) and **`+2.34 μs (+0.33%)`** (`--shared 1`) on 64-rank mean `G_end`.
   - Meanwhile, Stage 15T saves **`-28.90 μs`** (`--shared 0`) and **`-32.39 μs`** (`--shared 1`) on 64-rank mean `rd - dd`, delivering a massive net speedup of **`-21.8 to -27.1 μs` on 64-rank mean** and **`-11.1 to -11.7 μs` on Cold L2 slowest `p50`**.
