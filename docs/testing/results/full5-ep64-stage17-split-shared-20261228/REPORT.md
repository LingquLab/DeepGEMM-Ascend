# Full5 EP64 Stage 17 (`cd7663b`, 6+1 Two-Phase Routed+Shared FP32 Pre-Reduction) vs Stage 16G (`4f8f273`) A/B Report (2026-12-28)

## Topology & Verdict

- **Topology**: Clean symmetric cross-cabinet `4 + 4` EP64 (2 physical chassis, 4 front-half hosts per chassis = 8 hosts / 64 NPUs, `8/8` idle before and after every run, `foreign_pids = 0`, `0` spikes > 1 ms across all runs).
- **Verdict**: **NO-GO (do not merge Stage 17 default; keep Stage 16G `4f8f273` baseline)**.
  - **`--shared 1` (`F=1, B=76`, primary target)**: Cold L2 20r regresses **`+2.67 us`** on `all_ranks_mean` (`789.76` vs `787.09 us`) and **`+9.35 us`** on `slowest_p50` (`808.55` vs `799.20 us`; `slowest_mean +10.27 us`, `p95 +10.03 us`).
  - **`--shared 0` (`F=0, B=68`, zero-regression gate)**: Cold L2 20r regresses **`+2.76 us`** on `all_ranks_mean` (`724.78` vs `722.02 us`) and **`+3.46 us`** on `slowest_p50` (`743.12` vs `739.66 us`; `p95 +6.14 us`), attributable to `+18.3 KB` `.o` expansion + default `L2_BYPASS=1`.
  - **Verification**: All Cold L2 runs pass `64/64 x 2` `--verify 1` with bit-identical **`global_max_rel = 0.003891`**.

### Root-Cause Diagnosis on `--shared 1` (Two Clear Bottlenecks)

1. **Phase 1 HBM/L2 Contention Crushes Overlapping `SharedGMM2` (+39%) & `GMM2` (+26%)**:
   - Stage 17 successfully starts Phase 1 (`RoutedToAcc`) **`32.57 us` earlier** (`C_first_reduce` mean `690.21` vs `722.78 us`; `60/64` ranks start before `G_end`, median `36.87 us` early).
   - However, writing 20 MB of FP32 `routed_acc` to HBM during `690..725 us` collides directly with `SharedGMM2` and tail `GMM2`:
     - On `rank0`: `SharedGMM2 ov_cfr` jumps from **`11.256 us` (`16G`) to `15.685 us` (`Stage 17`) (`+4.429 us / +39.3%` per block)**; `GMM2 ov_cfr` jumps from **`11.113 us` to `14.008 us` (`+2.895 us / +26.1%`)**.
     - On `slowest_rank5` (`Stage 17`): `SharedGMM2 ov_cfr = 15.654 us`, `GMM2 ov_cfr = 14.570 us`.
     - As a result, `G_end` regresses **`+4.92 us` mean** (`725.58` vs `720.66 us`), **`+19.83 us` p95** (`749.56` vs `729.73 us`), and **`+24.42 us` max** (`760.40` vs `735.98 us`)!
2. **Phase 2 FP32 Readback Inflates `rd - dd` by `+5.75 us` (`+6.62 us` p50)**:
   - Instead of shrinking the post-`C_data_done` reduce tail (`29.36 us` in `16G`), `rd - dd` **increases to `35.11 us` mean / `35.88 us` p50** (`+5.75 / +6.62 us`).
   - Reading back 20 MB FP32 `routed_acc` (2x BF16 bandwidth) + 10 MB BF16 `shared_out` + writing 10 MB BF16 `Y` (plus `routed_acc_epoch` checks) costs more HBM traffic than `16G`'s single-pass 31R reduction directly from L2-warm `return_buf` + `shared_out`. Consequently `C_end - G_end` shrinks by only `-2.31 us` (`66.24` vs `68.55 us`), failing to offset the `+4.92 us` mean / `+24.42 us` max `G_end` inflation.

---

## Artifact Sizes & Build Notes

| Artifact | Stage 16G (`4f8f273`) | Stage 17 (`cd7663b`) | Delta |
|---|---:|---:|---:|
| `full5_distributed.o` | `1,246,472 B` (`b4ffb21d...`) | `1,264,792 B` (`c8ad46cb...`) | **`+18,320 B` (+17.9 KB, +1.47%)** |
| `full5_distributed_profiled.o` | `1,666,128 B` (`847a6e84...`) | `1,689,088 B` (`3bedfd6e...`) | **`+22,960 B` (+22.4 KB, +1.38%)** |
| `full5_distributed_host` | `224,568 B` (`c98757cb...`) | `224,704 B` (`6d44cfa7...`) | `+136 B` |

- Common launch config: `--tokens 1024 --local-experts 6 --topk 6 --hidden 5120 --ng 32 --nw 16 --nd 32 --ns 16 --nc 0 --split32 1 --gmm-opt 737 --intra-node auto --combine-intra mesh --qp-ports auto --clock-align 1 --clock-align-mode each --cold-l2 1`.

---

## Results: `--shared 1` (`F=1, B=76`, Symmetric Cross-Cabinet 4+4)

### Cold L2 (20r formal, `--verify 1` 64/64x2 PASS, `global_max_rel = 0.003891`, 0 spikes)

| Variant | `all_ranks_mean` (us) | `slowest_p50` (us) | `slowest_mean` (us) | `slowest_min` (us) | `slowest_p95` (us) | `slowest_max` (us) |
|---|---:|---:|---:|---:|---:|---:|
| **Stage 16G (`4f8f273`)** | **787.09** | **799.20** | **799.02** | **795.55** | **804.42** | **804.42** |
| **Stage 17 (`cd7663b`)** | 789.76 (+2.67) | 808.55 (+9.35) | 809.29 (+10.27) | 804.03 (+8.48) | 814.45 (+10.03) | 814.45 (+10.03) |

### Profile (8r Cold L2) & Ep10 64-Rank Breakdown (`--shared 1`)

| Metric (us) | Stage 16G (`4f8f273`) | Stage 17 (`cd7663b`) | Delta (S17 - 16G) |
|---|---:|---:|---:|
| **8r Bench `all_ranks_mean / slowest_p50`** | 786.97 / 798.90 | 789.84 / 810.46 | **+2.87 / +11.56** |
| **Ep10 Cluster `mean / p50 / min / max`** | 789.21 / 788.71 / 777.52 / 802.13 | 791.82 / 789.79 / 773.47 / 819.70 | **+2.61 / +1.08 / -4.05 / +17.57** |
| **`D_end` (`p50 / mean`)** | 172.79 / 172.89 | 173.25 / 173.39 | +0.46 / +0.50 |
| **`W_end` (`p50 / mean`)** | 391.95 / 391.66 | 391.00 / 391.26 | -0.95 / -0.40 |
| **`G_end` (`p50 / mean / p95 / max`)** | 720.24 / 720.66 / 729.73 / 735.98 | 722.22 / 725.58 / 749.56 / 760.40 | **+1.98 / +4.92 / +19.83 / +24.42** |
| **`g_gmm2_mean` (`p50 / mean`)** | 187.68 / 187.73 | 188.32 / 188.23 | +0.64 / +0.50 |
| **`g_shared_mean` (`p50 / mean`)** | 109.56 / 109.53 | 105.61 / 105.97 | -3.95 / -3.56 |
| **`C_first_reduce` (`p50 / mean`)** | 724.09 / 722.78 (20/64 < G_end) | **693.07 / 690.21 (60/64 < G_end)** | **-31.02 / -32.57** |
| **`C_data_done - G_end` (`p50 / mean`)** | 35.07 / 34.87 | 28.38 / 26.75 | -6.69 / -8.12 |
| **`rd - dd` (`p50 / mean`)** | **29.26 / 29.36** | 35.88 / 35.11 | **+6.62 / +5.75** |
| **`C_end - G_end` (`p50 / mean`)** | 69.07 / 68.55 | 65.93 / 66.24 | -3.14 / -2.31 |
| **`c_end - rd` (`p50 / mean`)** | 4.28 / 4.31 | 4.32 / 4.38 | +0.04 / +0.07 |
| **rank0 `SharedGMM2` `ov_cfr / pre_cfr` mean** | 11.256 (n=13) / 11.595 (n=67) | **15.685 (n=40)** / 11.820 (n=40) | **+4.429 (+39.3%)** / +0.225 |
| **rank0 `GMM2` `ov_cfr / pre_cfr` mean** | 11.113 (n=4) / 12.512 (n=476) | **14.008 (n=25)** / 12.643 (n=455) | **+2.895 (+26.1%)** / +0.131 |
| **slowest rank `SharedGMM2` `ov_cfr / pre_cfr`** | 0 (n=0) / 11.484 (n=80) | **15.654 (n=12)** / 12.945 (n=68) | — |
| **slowest rank `GMM2` `ov_cfr / pre_cfr`** | 0 (n=0) / 12.810 (n=480) | **14.570 (n=10)** / 12.719 (n=470) | — |

---

## Results: `--shared 0` (`F=0, B=68`, Symmetric Cross-Cabinet 4+4)

### Cold L2 (20r formal, `--verify 1` 64/64x2 PASS, `global_max_rel = 0.003891`, 0 spikes)

| Variant | `all_ranks_mean` (us) | `slowest_p50` (us) | `slowest_mean` (us) | `slowest_min` (us) | `slowest_p95` (us) | `slowest_max` (us) |
|---|---:|---:|---:|---:|---:|---:|
| **Stage 16G (`4f8f273`)** | **722.02** | **739.66** | **739.46** | **733.53** | **745.62** | **745.62** |
| **Stage 17 (`cd7663b`)** | 724.78 (+2.76) | 743.12 (+3.46) | 742.94 (+3.48) | 736.32 (+2.79) | 751.76 (+6.14) | 751.76 (+6.14) |

### Profile (8r Cold L2) & Ep10 64-Rank Breakdown (`--shared 0`)

| Metric (us) | Stage 16G (`4f8f273`) | Stage 17 (`cd7663b`) | Delta (S17 - 16G) |
|---|---:|---:|---:|
| **8r Bench `all_ranks_mean / slowest_p50`** | 724.32 / 746.71 | 724.47 / 738.73 | +0.15 / -7.98 |
| **Ep10 Cluster `mean / p50 / min / max`** | 726.23 / 724.81 / 717.17 / 744.21 | 726.29 / 725.29 / 716.67 / 740.57 | +0.06 / +0.48 / -0.50 / -3.64 |
| **`D_end` (`p50 / mean`)** | 176.94 / 176.93 | 176.86 / 177.11 | -0.08 / +0.18 |
| **`G_end` (`p50 / mean`)** | 663.96 / 666.20 | 663.39 / 665.50 | -0.57 / -0.70 |
| **`g_gmm2_mean` (`p50 / mean`)** | 190.58 / 190.87 | 190.58 / 190.28 | 0.00 / -0.59 |
| **`C_first_reduce` (`p50 / mean`)** | 649.89 / 649.64 | 647.56 / 641.42 | -2.33 / -8.22 |
| **`C_data_done - G_end` (`p50 / mean`)** | 37.31 / 36.67 | 36.51 / 37.07 | -0.80 / +0.40 |
| **`rd - dd` (`p50 / mean`)** | 19.29 / 18.93 | 19.77 / 19.29 | +0.48 / +0.36 |
| **`C_end - G_end` (`p50 / mean`)** | 59.87 / 60.03 | 61.06 / 60.78 | +1.19 / +0.75 |
| **`c_end - rd` (`p50 / mean`)** | 4.40 / 4.43 | 4.41 / 4.43 | +0.01 / 0.00 |
| **rank0 `GMM2` `ov_cfr / pre_cfr` mean** | 13.123 (n=10) / 12.748 (n=470) | 11.628 (n=62) / 12.573 (n=418) | -1.495 / -0.175 |
