# Full 5-Pool EP64 Stage 15Q (`--split32 1`, UB Sentinel Cache + Zero-Probe Fast-Start + Continuous 3-Stage Pipeline) Report

## 1. Scope & Commits
- **Topology**: 8-node (4+4 cross-cabinet, two contiguous 4-server blocks on the same SuperPod) EP64 (`world=64`), `--split32 1 --gmm-opt 737 --cold-l2 1` (`T=1024, L=6, P=6, H=5120, I=2304`, `32G+16W+32D+16S+0C`, `intra_node=auto`, `qp_ports=auto`, `C_send=16` default `16S+16R -> 31R`).
- **Commits**:
  - **Baseline (`dev`)**: `origin/codex/megamoe-pooled-dev` @ `a19867b6422d3e3e974901774017b2ff28113fb4` (`16S+16R`, `RankReady` barrier -> `31R`).
  - **Candidate (`15Q-16S`)**: `origin/combine-merge` @ `2a5777ec60e4c80da4d0166d0a722947a4234587` (pure sentinel: `SentinelItem` moved from AIV GM stack into UB `kPlanCacheOffset`, 64-bit register `batch_mask`, `S1..S15` `tail_wait` UB prebuild + speculative zero-probe fast-start on `[0, s_total)`, continuous non-flushing 3-stage pipeline).
- **Environment & cleanliness notes**:
  - `--shared 1` (`F=1, B=76`) 4-run A/B batch: 100% clean, zero external NPU processes before and after.
  - `--shared 0` (`F=0, B=68`) 4-run A/B batch: 0 external NPU processes at start; a post-batch check observed an external benchmark process starting on one node near the very end of the final `dev` profile run (Cold L2 `p50` and Profile Ep10 medians remain clean and consistent with prior clean runs).

## 2. Correctness (64/64 x 2-Epoch Verification)
Both `15Q-16S` (`2a5777e`) and `dev` (`a19867b`) passed 64/64 rank 2-epoch verification on both `--shared 1` and `--shared 0` (`335,544,320` checked elements per epoch, `global_max_rel = 0.003891`, bit-exact parity).

## 3. Cold L2 & Cluster Profile Results (Back-to-Back A/B)

### 3.1 Priority #1 — `--shared 1` (`F=1, B=76`)

| Metric | `dev` (`a19867b`) | `15Q-16S` (`2a5777e`) | Delta (`15Q - dev`) | Delta vs `15P-16S` (`813.45`) |
|---|---:|---:|---:|---:|
| **Cold L2 `slowest_p50` (20r)** | 807.15 us | **804.91 us** | **-2.24 us** | **-8.54 us** |
| **Cold L2 `mean` / `min` / `p95`** | 806.79 / 800.51 / 815.39 | **805.30 / 798.72 / 812.52** | **-1.49 / -1.79 / -2.87** | **-8.46 / -9.82 / -5.78** |
| **Cold L2 `all_ranks_mean`** | 797.16 us | **786.27 us** | **-10.89 us** | **-15.32 us** |
| **Profile `slowest_p50` (8r)** | 811.90 us | **804.77 us** | **-7.13 us** | **-8.52 us** |
| **Ep10 Cluster Mean (64 ranks)** | 806.41 us | **785.03 us** | **-21.38 us** | **-18.43 us** |
| **Ep10 64-rank `C_end` (min/p50/p95/max)** | 802.4 / 806.0 / 809.9 / 819.2 | **772.7 / 782.8 / 799.1 / 805.9** | **-29.7 / -23.2 / -10.8 / -13.3** | **-19.7 / -19.8 / — / -11.3** |
| **Ep10 64-rank `red_done - data_done`** | 54.3 / 67.2 / 78.1 / 85.8 | **29.3 / 36.3 / 52.1 / 57.9** | **-25.0 / -30.9 / -26.0 / -27.9** | **-24.8 / -26.4 / — / -7.1** |

### 3.2 Priority #2 — `--shared 0` (`F=0, B=68`)

| Metric | `dev` (`a19867b`) | `15Q-16S` (`2a5777e`) | Delta (`15Q - dev`) |
|---|---:|---:|---:|
| **Cold L2 `slowest_p50` (20r)** | 755.53 us | **741.85 us** | **-13.68 us** |
| **Cold L2 `mean` / `min` / `p95`** | 756.70 / 751.83 / 774.57 | **743.60 / 734.31 / 761.57** | **-13.10 / -17.52 / -13.00** |
| **Cold L2 `all_ranks_mean`** | 751.60 us | **727.41 us** | **-24.19 us** |
| **Profile `slowest_p50` (8r)** | 763.80 us | **744.27 us** | **-19.53 us** |
| **Ep10 Cluster Mean (64 ranks)** | 763.98 us | **731.18 us** | **-32.80 us** |
| **Ep10 64-rank `C_end` (min/p50/p95/max)** | 760.9 / 763.7 / 767.0 / 767.8 | **722.4 / 731.9 / 737.3 / 742.4** | **-38.5 / -31.8 / -29.7 / -25.4** |
| **Ep10 64-rank `red_done - data_done`** | 49.8 / 59.6 / 68.8 / 71.3 | **18.6 / 25.7 / 31.8 / 41.0** | **-31.2 / -33.9 / -37.0 / -30.3** |

## 4. Per-Worker Chrome Trace & GMM Overlap Audit (Rank 0)

| Mode & Variant | `S` `Notify->Red` gap (min/p50/max, us) | `S` `us/tok` (min/p50/max) | `R` `us/tok` (min/p50/max) | `S` span (us) | `R` span (us) | `GMM` overlap (`n_ov`: `pre -> ov` us) |
|---|---|---|---|---|---|---|
| **`--shared 1` `15Q-16S`** | **1.3 / 1.4 / 11.5** (was 28.2–30.6 in 15P) | **0.924 / 1.000 / 1.029** | **0.997 / 1.035 / 1.072** | `[734.2, 770.3]` (26.8–29.8) | `[726.4, 770.5]` (36.9–39.3) | `n_ov=0` (`GMM1 27.53`, `GMM2 12.39`, `ShGMM2 11.57`) |
| `--shared 1` `dev` | 9.0 / 9.8 / 11.1 (barrier wait) | 0.987 / 1.061 / 1.206 | 1.014 / 1.066 / 1.140 | `[761.3, 799.5]` (30.6–37.4) | `[761.3, 801.3]` (35.5–39.9) | `n_ov=0` (`GMM1 27.46`, `GMM2 12.67`, `ShGMM2 11.47`) |
| **`--shared 0` `15Q-16S`** | **1.1 / 1.3 / 2.0** | **0.787 / 0.857 / 0.895** | 0.988 / 1.102 / 2.555 | `[687.1, 717.8]` (18.1–20.2) | `[594.5, 716.8]` (42.5–107.3) | `GMM1 n_ov=42 (27.93->25.62)`, `GMM2 n_ov=70 (12.62->11.60)` |
| `--shared 0` `dev` | 13.3 / 14.3 / 16.3 (barrier wait) | 0.826 / 0.916 / 0.942 | 0.857 / 0.883 / 0.931 | `[725.3, 754.8]` (25.6–29.2) | `[725.3, 758.0]` (29.4–32.6) | `n_ov=0` (`GMM1 27.78`, `GMM2 12.49`) |

## 5. Key Findings & Next Target (Closing the Last 1% Tail on `--shared 1`)
1. **Stage 15Q delivered a clean sweep on BOTH `--shared 1` and `--shared 0`**:
   - The mysterious `+28–30 us` `S` stall from Stage 15O/15P is **eliminated** (`1.4 us` p50 on `--shared 1`, `1.3 us` p50 on `--shared 0`).
   - Per-token Reduce throughput dropped from `1.19–1.22 us/tok` down to **`1.000 us/tok`** (`--shared 1`) and **`0.857 us/tok`** (`--shared 0`), **beating `dev` (`1.061` / `0.916 us/tok`) by `-6%`** while keeping zero GMM overlap degradation (`ov_mean <= pre_mean`).
   - `R` and `S` completion aligned to **`0.2 us`** on `--shared 1` (`770.3` vs `770.5 us`) and **`1.0 us`** on `--shared 0` (`717.8` vs `716.8 us`).
2. **Remaining opportunity to push `--shared 1` `slowest_p50` from `804.9 us` below `790 us`**:
   - On `--shared 1`, 64-rank median `C_end` is already **`782.8 us`** (and p95 is **`799.1 us`**), beating `dev` by **`-23.2 us`**!
   - The `~22 us` gap between median (`782.8 us`) and slowest rank (`805.9 us`, e.g., `rank 63`: `data_done=742.1 -> red_done=799.9`, `diff=57.9 us`; `rank 54`: `data_done=738.3 -> red_done=793.6`, `diff=55.3 us`) mirrors the single outlier `S` worker on Rank 0 (`gap = 11.5 us` vs `1.4 us` on the other 14 `S` workers).
   - Tightening speculative fallback / retry penalty when a single `S` worker hits an unlanded routed row on a straggler rank can pull the worst 1–3 ranks down toward the `~783–790 us` cluster median.
