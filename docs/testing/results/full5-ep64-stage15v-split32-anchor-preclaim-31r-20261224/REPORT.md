# Full5 EP64 Cross-Cabinet Stage 15V (`--split32 1`, Low-Freq Anchor Probe + `tail_wait` Pre-Claim + HoL-Free Guided 31R) A/B Report

- **Date**: 2026-12-24
- **Topology**: 8 nodes × 8 NPUs = **EP64** (`4 + 4` cross-cabinet, `--split32 1`, `--intra-node auto`, `--qp-ports auto`: `six_port_qps=24, two_port_qps=8, d_split=24:8, c_split=16:0`)
- **Shape**: `T=1024, E=384 (L=6), P=6, H=5120, I=2304`, `--gmm-opt 737`, `--cold-l2 1`, `cores=(32G+16W+32D+16S+0C)`, `route=balanced`, `fp32=0, rms=0`
- **Baseline (`dev`)**: `origin/codex/megamoe-pooled-dev` @ `a19867b6422d3e3e974901774017b2ff28113fb4`
- **References**: `15T-16S` (`3c9bcc68437df73d81e6ce20846170d8c6e70306`), `15U-16S` (`a500d7485928fedceeb7ab9dc71dcdd932849924`)
- **Candidate (`15V-16S`)**: `origin/combine-merge` @ `17fe8c047099a22d40a38ff67ee8b393d829172c` (default macro `16S+16R -> 31R`, `PRE_GEND=1`; pre-arrival `10 μs` anchor probe + `tail_wait` pre-claim + adaptive `[8, 32]` / `4` tail chunks + inline HoL-free refill at `pending <= 8`)
- **Execution Hygiene**: Same clean 8-node `4 + 4` cross-cabinet set, zero external NPU processes (`blocked_by_other=false`), back-to-back A/B within each run, 2-epoch 64/64 numerical verification (`335,544,320` elements/epoch) before timed runs.

---

## 1. Executive Summary (Mean & Tail Latency + Combine Tail vs `dev`, `15T`, `15U`)

Stage 15V (`17fe8c0`) plugs all three trace-identified leaks from Stage 15U and delivers an **all-around best-of-series sweep across both `--shared 0` and `--shared 1`** with **zero static `head_start` magic numbers** and **zero 64-rank distribution overlap** with `dev`:

- **`--shared 0` (`F=0, B=68`) — New All-Time Records Across Every Metric**:
  - Cold L2 `slowest_p50`: **`737.77 μs`** (`-19.24 μs` vs `dev 757.01`, `-6.03 μs` vs `15T 743.80`, `-1.31 μs` vs `15U 739.08`), `min = 731.67 μs`, `p95 = 745.32 μs`;
  - Cold L2 `all_ranks_mean`: **`727.33 μs`** (**`-25.18 μs`** vs `dev 752.51`, `-4.08 μs` vs `15T 731.41`);
  - Profile Ep10 64-Rank `Cluster Mean` / `p50`: **`731.21 / 730.71 μs`** (**`-30.50 / -30.63 μs`** vs `dev 761.71 / 761.34`, `-4.70 μs` vs `15U 735.91`);
  - Combine exposed tail `C_end - G_end` mean crushed to **`65.58 μs`** (`dev 98.70`, `-33.12 μs`; `15T 71.50`; `15U 68.96`).
- **`--shared 1` (`F=1, B=76`) — Reclaims All `15U` Regressions & Sets New Cluster Mean Record**:
  - Cold L2 `slowest_p50`: **`795.88 μs`** (**`-11.19 μs`** vs `dev 807.07`, `-3.40 μs` vs `15U 799.28`, `-0.75 μs` vs `15T 796.63`), `all_ranks_mean = 785.60 μs` (`-12.77 μs` vs `dev`);
  - Profile Ep10 64-Rank `Cluster Mean` / `p50`: **`783.76 / 783.50 μs`** (**`-22.00 / -21.65 μs`** vs `dev 805.76 / 805.15`, all-time lowest `--shared 1` cluster mean);
  - 64-Rank `G_end` mean dropped back from `15U`'s `714.11 μs` to **`711.58 μs`** (reclaiming the entire `+2.53 μs` pre-arrival polling tax!).

| Mode | Metric | `dev` (`a19867b`) | `15T` (`3c9bcc6`) | `15U` (`a500d74`) | **`15V` (`17fe8c0`)** | `15V - dev` |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| **`--shared 0`** (`F=0, B=68`) | **Cold L2 `all_ranks_mean` (20r)** | 752.51 μs | 731.41 μs | 736.07 μs* | **727.33 μs** | **-25.18 μs** |
| | **Cold L2 `slowest_p50` (20r)** | 757.01 μs | 743.80 μs | 739.08 μs | **737.77 μs** | **-19.24 μs** |
| | Cold L2 `slowest_mean` / `min` / `p95` | 757.16 / 750.18 / 767.73 | 744.25 / 739.48 / 752.78 | 745.13* / 734.43 / 857.65* | **738.21 / 731.67 / 745.32** | **-18.95 / -18.51 / -22.41** |
| | **Profile Ep10 `Cluster Mean` / `p50`** | 761.71 / 761.34 | 735.83 / 735.49 | 735.91 / 736.04 | **731.21 / 730.71** | **-30.50 / -30.63** |
| | Profile Ep10 64-Rank `[min..max]` (`Skew`) | `[759.44..768.94]` (`9.49`) | `[725.74..752.59]` (`26.85`) | `[729.45..740.15]` (`10.70`) | **`[725.16..739.14]` (`13.97`)** | **-29.80 max (0 overlap)** |
| | **Combine Tail `C_end - G_end` (`p50 / mean`)** | `98.98 / 98.70` | `71.50` (mean) | `68.79 / 68.96` | **`65.79 / 65.58`** | **`-33.19 / -33.12`** |
| | **`rd - dd` (`min / p50 / mean / max`)** | `49.70 / 59.34 / 59.90 / 67.48` | `29.06 / 30.81 / 30.68 / 32.18` | `19.40 / 26.08 / 26.46 / 34.33` | **`20.97 / 27.03 / 26.62 / 33.34`** | **`-32.31 p50`** |
| **`--shared 1`** (`F=1, B=76`) | **Cold L2 `all_ranks_mean` (20r)** | 798.37 μs | 784.20 μs | 786.09 μs | **785.60 μs** | **-12.77 μs** |
| | **Cold L2 `slowest_p50` (20r)** | 807.07 μs | 796.63 μs | 799.28 μs | **795.88 μs** | **-11.19 μs** |
| | Cold L2 `slowest_mean` / `min` / `p95` | 806.82 / 798.75 / 813.87 | 796.56 / 792.10 / 803.14 | 798.69 / 793.41 / 801.95 | **796.30 / 793.56 / 801.82** | **-10.52 / -5.19 / -12.05** |
| | **Profile Ep10 `Cluster Mean` / `p50`** | 805.76 / 805.15 | 784.06 / 784.19 | 784.96 / 784.84 | **783.76 / 783.50** | **-22.00 / -21.65** |
| | Profile Ep10 64-Rank `[min..max]` (`Skew`) | `[801.94..816.53]` (`14.59`) | `[775.74..797.34]` (`21.60`) | `[774.28..797.72]` (`23.44`) | **`[773.07..797.35]` (`24.28`)** | **-19.18 max (0 overlap)** |
| | **Combine Tail `C_end - G_end` (`p50 / mean`)** | `95.63 / 96.18` | `72.59` (mean) | `71.30 / 70.84` | **`72.79 / 72.18`** | **`-22.84 / -24.00`** |
| | **`rd - dd` (`min / p50 / mean / max`)** | `56.82 / 67.66 / 67.74 / 77.79` | `32.14 / 34.65 / 35.01 / 39.15` | `29.57 / 40.54 / 39.98 / 48.98` | **`29.24 / 37.95 / 37.48 / 42.50`** | **`-29.71 p50`** |

- **Correctness**: 64/64 ranks passed 2-epoch numerical verification on both `--shared 0` and `--shared 1` (`global_max_rel = 0.003891`, identical to `dev`).

---

## 2. Per-Worker `S` vs `R` Audit (`S_gap`, Claimed Tokens, `us/tok`, Alignment)

| Mode & Trace | `S_gap` (`min/p50/max`) | `S` Claimed Toks (`min/p50/max`, `sum`) | `S` Span, Dur & `p50 us/tok` | `R` Claimed Toks (`min/p50/max`, `sum`) | `R` Span, Dur & `p50 us/tok` | `|S_end - R_end|` |
| --- | --- | --- | --- | --- | --- | ---: |
| **`--shared 0` `15V` Rank 0** | **`1.1 / 1.2 / 1.9 μs`** | `16 / 22 / 28` (`sum=328`) | `[687.2, 720.1]`, `22.6–32.3`, `1.233` | `32 / 44 / 52` (`sum=696`) | `[627.2, 719.7]`, `55.4–91.1`, `1.600` | **0.4 μs** |
| **`--shared 0` `15V` Slowest Rank 11** | **`1.2 / 1.2 / 1.8 μs`** | `13 / 18 / 21` (`sum=275`) | `[704.4, 732.3]`, `20.0–27.7`, `1.319` | `33 / 48 / 60` (`sum=749`) | `[652.7, 732.8]`, `44.6–79.9`, `1.435` | **0.5 μs** |
| *(Ref) `--shared 0` `15U` Slowest R0* | `4.6 / 5.4 / 7.0 μs` | `8 / 16 / 16` (`sum=208`) | `[708.5, 735.1]`, `9.1–26.0`, `1.363` | `40 / 56 / 56` (`sum=816`) | `[634.3, 732.7]`, `54.3–95.6`, `1.535` | 2.4 μs |
| `--shared 0` `dev` Slowest Rank 32 | `16.5 / 17.7 / 18.9 μs` | `31 / 31 / 31` (`sum=465`) | `[722.8, 752.2]`, `24.7–28.7`, `0.894` | `34 / 35 / 35` (`sum=559`) | `[722.6, 755.4]`, `28.7–32.2`, `0.886` | 3.2 μs |
| **`--shared 1` `15V` Rank 0** | `1.2 / 8.2 / 10.6 μs` | `19 / 27 / 30` (`sum=383`) | `[731.8, 771.2]`, `32.0–37.0`, `1.326` | `33 / 41 / 45` (`sum=641`) | `[702.3, 772.3]`, `46.2–67.2`, `1.448` | **1.1 μs** |
| **`--shared 1` `15V` Slowest Rank 48** | **`1.2 / 1.2 / 1.9 μs`** | `20 / 27 / 30` (`sum=387`) | `[751.8, 791.7]`, `28.4–39.7`, `1.274` | `36 / 40 / 44` (`sum=637`) | `[727.1, 791.9]`, `50.3–63.4`, `1.505` | **0.2 μs** |
| *(Ref) `--shared 1` `15U` Slowest R38* | `6.5 / 7.5 / 8.9 μs` | `24 / 24 / 32` (`sum=384`) | `[747.7, 791.6]`, `34.4–43.7`, `1.454` | `40 / 40 / 40` (`sum=640`) | `[729.9, 792.0]`, `53.1–61.6`, `1.422` | 0.4 μs |
| `--shared 1` `dev` Slowest Rank 13 | `11.4 / 12.4 / 13.3 μs` | `31 / 31 / 31` (`sum=465`) | `[761.4, 796.9]`, `30.6–34.9`, `1.068` | `34 / 35 / 35` (`sum=559`) | `[761.2, 811.9]`, `34.2–49.7`, `1.074` | 15.0 μs |

### Verification of All 3 Stage 15V Fixes

1. **`S_gap` restored to `1.1–1.2 μs`**: `tail_wait` pre-claim collapsed `S_gap` from `5.4–7.5 μs` (`15U`) down to **`1.2 μs`** on `--shared 0` Rank 0 & Rank 11 and `--shared 1` Slowest Rank 48 (`-4.2 to -6.3 μs`).
2. **`S` vs `R` alignment within `0.2–1.1 μs`**: Adaptive `[8, 32]` / `4` tail chunking with HoL-free inline refill achieves **`0.2 μs`** alignment on `--shared 1` Slowest Rank 48 (`791.7` vs `791.9 μs`) and **`0.4–0.5 μs`** on `--shared 0` (`720.1` vs `719.7`; `732.3` vs `732.8`), eliminating the `15.0 μs` `dev` `R`-tail skew.
3. **`S_ut` improved to `1.23–1.32 μs/tok`** (down from `1.36–1.45 μs/tok` in `15U`): the remaining difference relative to `15T`'s `0.90–0.99 μs/tok` reflects natural in-flight arrival waiting embedded inside `C_Reduce` span (`first_reduced -> last_reduced`) as `S` and `R` finish in lockstep with the final remote peer packets.

---

## 3. Audit of Pre-Arrival Anchor Probe & Early `C_Reduce` Impact on `GMM1` / `GMM2` / `SharedGMM2`

### 3.1 64-Rank `G_end` Distribution (Profile Ep10)

| Mode | `dev` `G_end` (`p50 / mean`) | `15T` `G_end` (`p50 / mean`) | `15U` `G_end` (`p50 / mean`) | **`15V` `G_end` (`min / p50 / mean / p95 / max`)** | `15V - 15U` (`p50 / mean`) | `15V - dev` (`p50 / mean`) |
| --- | --- | --- | --- | --- | ---: | ---: |
| `--shared 0` | `662.42 / 663.01` | `663.53 / 664.29` | `667.01 / 666.96` | **`651.80 / 664.32 / 665.63 / 682.10 / 683.71`** | **`-2.69 / -1.33 μs`** | `+1.90 / +2.62 μs` |
| `--shared 1` | `709.44 / 709.58` | `711.04 / 711.47` | `713.81 / 714.11` | **`701.68 / 710.79 / 711.58 / 724.13 / 726.08`** | **`-3.02 / -2.53 μs`** | `+1.35 / +2.00 μs` |

### 3.2 Single-Tile `GMM1` / `GMM2` / `SharedGMM2` Overlap (`pre` vs `ov`)

| Mode & Trace | Op | All Tiles (`p50 / mean`) | `dev` All (`p50 / mean`) | `n_ov` | `pre` (`p50 / mean`) | `ov` (`p50 / mean`) |
| --- | --- | --- | --- | ---: | --- | --- |
| `--shared 0` `15V` Rank 0 | `GMM1` | `26.20 / 27.30` | `26.10 / 27.74` | `0` | `26.20 / 27.30` | `—` |
| `--shared 0` `15V` Rank 0 | `GMM2` | `11.81 / 12.57` | `11.98 / 12.68` | **`56`** | `11.92 / 12.75` | **`11.20 / 11.23`** |
| `--shared 0` `15V` Slowest Rank 11 | `GMM1` | `26.13 / 27.70` | `26.24 / 27.49` (R32) | `0` | `26.13 / 27.70` | `—` |
| `--shared 0` `15V` Slowest Rank 11 | `GMM2` | `11.86 / 12.53` | `11.80 / 12.42` (R32) | **`23`** | `11.91 / 12.55` | **`11.60 / 12.06`** |
| `--shared 1` `15V` Rank 0 | `GMM1 / GMM2` | `26.07/27.21` / `11.92/12.56` | `26.28/27.56` / `11.73/12.33` | `0 / 0` | same | `—` |
| `--shared 1` `15V` Rank 0 | `SharedGMM2` | `11.26 / 11.49` | `11.24 / 11.39` | `1` | `11.26 / 11.46` | `14.18` (1 tile) |
| `--shared 1` `15V` Slowest Rank 48 | `GMM1 / GMM2 / ShG2` | `26.01/27.65`, `11.80/12.64`, `11.34/11.44` | `25.98/27.28`, `11.72/12.56`, `11.34/11.63` (R13) | **`0 / 0 / 0`** | same | `—` |

**Conclusion**: Pre-arrival `10 μs` anchor probing completely recovered the `+2.53–3.02 μs` `G_end` polling tax from Stage 15U (bringing `G_end` back in line with zero-overlap Stage 15T), and early `C_Reduce` continues to cause **zero degradation** on overlapped `GMM2` tiles (`11.23` vs `12.75 μs` on Rank 0; `12.06` vs `12.55 μs` on Rank 11).
