# EP64 `--shared 1` Plan A (`e89e2f8`) Ablation: Single-Pass Fused FullMesh VF & 32-Bucket Phase-Staggered CLOS WQE

- **Date (UTC)**: 2026-12-30
- **Candidate**: `origin/codex/megamoe-pooled-combine-tx-opt @ e89e2f89bf156eae91139b3d008f78c42cd56930`
- **Baseline**: `origin/codex/megamoe-pooled-dev @ 9e36e095eeee41c5e131d221502533962999d936` (PR #30 merged; same-topology clean baseline `686.59 / 693.49 us`)
- **Hygiene**: **100% full 16-node dual-chassis quiet** (`all16_quiet_pre=true`, `paired_busy_pre=false`, `paired_busy_post=false`, `post_clean=true`, **0/56 glitches**).
- **Verdict**: **NO-GO** for both Group 0 (`--combine-phase-sort 0`, `+0.49/+0.57 us` vs `dev`, `dd - g` `+1.42 us`) and Group 1 (`--combine-phase-sort 1`, `+1.30/+1.42 us` vs `dev`, `C_SendBatch` `+1.14~+1.43 us/call`, `dd - g` `+2.90 us`).

---

## 1. Build & Binary Size (`3-node parallel`, 62.05 s)

| Artifact | `dev (9e36e09)` | `e89e2f8` | Delta |
| --- | ---: | ---: | ---: |
| `full5_distributed.o` | 1,338,472 B | 1,342,344 B | `+3,872 B (+3.8 KB)` |
| `full5_distributed_profiled.o` | 1,699,832 B | 1,703,696 B | `+3,864 B (+3.8 KB)` |
| `full5_distributed_host` | 225,024 B | 225,024 B | `0 B` |

---

## 2. End-to-End Cold L2 20r & Profile 8r (`--shared 1`, 0 Glitches)

- **Accuracy (`--verify 1`, 64/64 x 2)**: Both Group 0 and Group 1 **PASS** (`335,544,320` elems, `ep1 max_abs=0.022949`, `ep2 max_abs=0.015259`).

| Group | `flags` | `all_ranks_mean` (us) | `slowest_p50` (us) | `slowest_mean` (us) | `slowest_p95` (us) | `iter_max` Range (us) | Delta vs `dev` |
| --- | --- | ---: | ---: | ---: | ---: | --- | --- |
| **`dev (9e36e09)`** (clean `front8`) | `0x25f9c4` | **686.59** | **693.49** | **693.60** | **697.26** | `690.61..697.26` | Baseline |
| **Group 0 (`phase_sort=0`, fused FM VF)** | `0x25f9c4` | 687.08 | 694.06 | 694.45 | 700.12 | `691.86..700.12` | `+0.49 / +0.57 / +0.85 / +2.86` |
| **Group 1 (`phase_sort=1`, +32-bucket sort)** | `0x425f9c4` | 687.89 | 694.91 | 694.80 | 702.08 | `692.59..702.08` | `+1.30 / +1.42 / +1.20 / +4.82` |
| Group 0 Profile 8r | `0x25f9c4` | 689.13 | 694.92 | 696.02 | 704.22 | `691.95..704.22` | — |
| Group 1 Profile 8r | `0x425f9c4` | 689.29 | 695.34 | 696.61 | 705.57 | `694.11..705.57` | `+0.16 / +0.42 / +0.59 / +1.35` vs G0 |

---

## 3. Ep10 64-Rank Breakdown (`--shared 1`)

| Metric (us) | `dev (9e36e09)` ref | Group 0 (`phase_sort=0`) min / p50 / mean / p95 / max | Group 1 (`phase_sort=1`) min / p50 / mean / p95 / max | `G1 - G0` (mean / p50) |
| --- | --- | --- | --- | --- |
| `total_wall` | `694.4` | `688.39 / 695.15 / 695.35 / 701.11 / 702.35` | `689.36 / 695.13 / 695.16 / 700.36 / 703.68` | `-0.19 / -0.02` |
| `d_end` | — | `167.71 / 170.06 / 170.23 / 172.56 / 173.90` | `166.69 / 169.28 / 169.42 / 172.09 / 172.48` | `-0.81 / -0.78` |
| `g_end` | `647.1` | `639.14 / 646.34 / 647.15 / 659.57 / 663.87` | `637.67 / 644.98 / 646.31 / 654.66 / 658.94` | `-0.84 / -1.36` |
| **`dd - g_end`** | **`29.69 / p50 29.99 / max 40.11`** | **`12.14 / 32.58 / 31.11 / 40.77 / 42.78`** | **`12.50 / 33.16 / 32.59 / 39.88 / 41.86`** | **`+1.48 / +0.58`** |
| `rd - dd` | `14.75` | `3.22 / 15.23 / 14.33 / 18.78 / 22.37` | `1.59 / 14.26 / 13.48 / 20.72 / 25.17` | `-0.85 / -0.97` |
| `c_end - rd` | `2.80` | `2.49 / 2.74 / 2.75 / 3.05 / 3.10` | `2.51 / 2.75 / 2.78 / 2.99 / 4.14` | `+0.03 / +0.01` |
| **`c_end - g_end`** | **`47.24`** | **`32.34 / 49.34 / 48.20 / 57.59 / 60.48`** | **`36.77 / 49.96 / 48.85 / 56.31 / 57.44`** | **`+0.65 / +0.62`** |

---

## 4. Fine-Grained `C_SendBatch` Audit (FM `w=8..14` vs Non-FM `w=0..7,15`)

- **Instrumentation health**: All 4 traces (`g0` rank0/rank62, `g1` rank0/rank13) have `c_tids=48`, **`ov_arg=0`**, **`neg=0`**, **`c_overlaps=0`**, `C_SendShared=0`.

| Trace & Core Slice | Group 0 (`phase_sort=0`) n / mean / p50 / p95 / max (us) | Group 1 (`phase_sort=1`) n / mean / p50 / p95 / max (us) | `G1 - G0` (mean / p50 / max) |
| --- | --- | --- | --- |
| `rank0` All Send (`w=0..15`) | `341 / 4.27 / 3.38 / 9.94 / 14.64` | `299 / 5.68 / 4.79 / 11.60 / 17.21` | **`+1.41 / +1.41 / +2.57`** |
| `rank0` FM (`w=8..14`) | `136 / 5.70 / 4.62 / 13.68 / 14.64` | `125 / 6.97 / 5.81 / 16.12 / 17.21` | **`+1.27 / +1.19 / +2.57`** |
| `rank0` Non-FM (`w=0..7,15`) | `205 / 3.32 / 2.78 / 7.10 / 10.59` | `174 / 4.75 / 4.31 / 8.09 / 11.71` | **`+1.43 / +1.53 / +1.12`** |
| `slowest` All Send (`w=0..15`) | `270 / 4.66 / 3.64 / 12.09 / 15.28` | `304 / 5.63 / 4.77 / 10.78 / 16.24` | **`+0.97 / +1.13 / +0.96`** |
| `slowest` FM (`w=8..14`) | `109 / 6.28 / 5.33 / 14.47 / 15.28` | `125 / 6.97 / 6.15 / 15.59 / 16.24` | **`+0.69 / +0.82 / +0.96`** |
| `slowest` Non-FM (`w=0..7,15`) | `161 / 3.56 / 3.02 / 9.52 / 10.15` | `179 / 4.70 / 4.24 / 7.44 / 12.66` | **`+1.14 / +1.22 / +2.51`** |

### Root-Cause Analysis
1. **32-bucket phase sort (`Group 1`) hurts by `+1.14 ~ +1.43 us` per `C_SendBatch` across all 16 Send cores** without reducing `dd - g_end` (`31.11 -> 32.59 us` mean, `32.58 -> 33.16 us` p50). The SIMT histogram/scatter sort overhead + single-CQE batch retirement outweighs any RX incast smoothing (confirming `dd - g_end` is not bottlenecked by cross-rank RX phase collision).
2. **Single-pass fused FullMesh VF (`Group 0`) is neutral-to-slightly-slower (`+0.49/+0.57 us` Cold L2, `dd - g` `+1.42 us`, `.o +3.8 KB`)**: FM cores (`w=8..14`) remain `+2.4~+2.7 us` heavier per batch than non-FM cores (`5.70-6.28 us` vs `3.32-3.56 us`) due to genuine dual-QP / FullMesh work rather than a second VF launch overhead, while fusing both loops inflates code/register footprint for all 16 Send workers.
3. **Trace Archive**: Saved to green-local `saved_traces_20261230_optA_e89e2f8` (`6` files, tar.gz `343,799 B`, sha256 prefix `2055364ec669875c`).
