# MegaMoE Pooled Full5 Combine `RO (0x01) + 0-SO / 0-CQE + Tail 0x2D NOP` + Prebuild (`b95dca8`) EP64 Report

## 1. Executive Verdict — LANDSLIDE STRONG GO (ALL-TIME RECORD `680.15 us`!)
- **Candidate**: `origin/codex/megamoe-pooled-combine-prebuild @ b95dca85d633a7b55d50bda899641d60ad574f7f` (base `dev @ 3f82a0d`, includes the 220 KiB / 76 KiB UB fix, single `harvest_done()` fix on S15, full-block `d_end` UB prebuild + `gd_only`, Opt 1, Opt 2, and `bit 25` Dispatch-style `RO 0x01 + 0-SO / 0-CQE + tail 0x2D fencing NOP CQE`).
- **Binary Sizes**: `full5_distributed.o = 1,368,600 B`, `full5_distributed_profiled.o = 1,742,264 B`.
- **Correctness**: `g1_pre_ro_noso_cold` (`3220953059`) **64/64 ranks x 2 epochs strict bit-exact PASS** (`335,544,320` elems x 2), all 6/6 stages (**96/96 iterations**) **0-glitch clean**.
- **Headline Gains (`g1_pre_ro_noso_cold`)**:
  - **`all_ranks_mean = 680.15 us`** (**`-4.85 us`** vs same-binary `g0_pre_orig_s15fix` `685.00 us`; **`-5.04 us`** vs prior record `685.19 us`; **`-7.34 us`** vs `g0_slim` `687.49 us`!).
  - **`slowest_p50 = 689.04 us`** & **`slowest_mean = 689.12 us`** (**first time ever sub-690 us** on both p50 and mean; `iter_max_rng = [686.11, 692.53]`!).
  - **`slowest_p95 = 692.53 us`** (**`-3.56 us`** vs `g0_pre_orig_s15fix` `696.09 us`!).
  - **Ep10 `dd - g_end`**: **`17.44 us` (p50 `17.86`, min `1.85`!)** — **slashed `-9.38 us`** vs `0x22 SO|CQE` (`26.82 us`)!
  - **Ep10 `c_end - g_end`**: **`39.40 us` (p50 `38.74`, min `27.35`!)** — **slashed `-4.56 us` mean / `-6.51 us` p50** vs `g0` (`43.96 / 45.25 us`), beating reference `private rank0000` (`46.46 / 47.75 us`) by `-7 us` and matching `private rank0007` (`38.09 / 39.68 us`) across all 64 ranks!
  - **Ep10 `g_end` recovered**: S15 single `harvest_done()` restored `g_end` from `651.93` back to **`647.43 - 648.58 us`** (`-4.5 us`).
  - **`alt_tail` (`bit 13`)**: **OFF is better** (`g2_pre_ro_tail` = `681.45 / 690.43 us`, `+1.30 us` slower than `g1_pre_ro_noso` once SO barriers are gone).

## 2. Test Configuration
- Topology: 8 nodes x 8 NPUs = 64 ranks (Ascend950DT V120, `world=64`), all 8 nodes idle pre/post.
- Fixed args: `--tokens 1024 --local-experts 6 --topk 6 --shared 1 --hidden 5120 --intermediate 2304 --split32 1 --w-rotate 8 --send-order flat --cold-l2 1 --combine-intra mesh --clock-align 1 --clock-align-mode each --clock-align-lead-us 200000` (`flags=0x25f9c4`, `B=76`, `32G+16W+32D+16S+0C`).

## 3. Clean 0-Glitch 2x2 Ablation — Cold L2 (20 Measured Iterations)
| Group | `--gmm-opt` | Prebuild + `gd_only` | `RO 0x01 / 0-SO` | `alt_tail` | Verify (64r x 2 ep) | `all_ranks_mean` (us) | `slowest_p50` (us) | `slowest_mean` (us) | `slowest_p95` (us) | `iter_max` Range (us) | Delta vs `g0` (`all / p50 / s_mean / p95`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| **`g1_pre_ro_noso_cold`** | `3220953059` | ON | **ON** | OFF | **PASS** | **680.15** | **689.04** | **689.12** | **692.53** | **`[686.11, 692.53]`** | **`-4.85 / -3.14 / -2.92 / -3.56`** |
| `g2_pre_ro_tail_cold` | `3220961251` | ON | ON | ON | — | 681.45 | 690.43 | 690.41 | 694.38 | `[687.67, 694.38]` | `-3.55 / -1.75 / -1.63 / -1.71` |
| `g0_pre_orig_s15fix_cold` | `3187398627` | ON | OFF (`0x22`) | OFF | — | 685.00 | 692.18 | 692.04 | 696.09 | `[688.93, 696.09]` | baseline |
| `g3_ro_noso_nopre_cold` | `3220952035` | OFF | ON | OFF | — | 685.39 | 694.46 | 694.36 | 697.88 | `[691.21, 697.88]` | `+0.39 / +2.28 / +2.32 / +1.79` |

**Super-Additive Synergy (`1 + 1 > 2`)**:
- Prebuild alone (no `RO/0-SO`): `687.49 -> 685.00` (**`-2.49 us`**)
- `RO/0-SO` alone (no Prebuild): `687.49 -> 685.39` (**`-2.10 us`**)
- **Prebuild + `RO/0-SO` together**: `687.49 -> 680.15` (**`-7.34 us`**, **`+2.75 us` super-additive synergy** from eliminating Send software stall and NIC SO barriers simultaneously!).

## 4. Clean 0-Glitch Profile 8r & Ep10 Trace Audit (0 Overflow, 0 Negative, 0 Overlaps)
| Metric (Ep10 64r mean / rank0 & slowest trace) | `g0_pre_orig_s15fix_prof` (`0x22 SO|CQE`) | **`g1_pre_ro_noso_prof` (`RO 0x01 / 0-SO / 0x2D NOP`)** | Delta (`g1 - g0`) |
|---|---:|---:|---:|
| Profile 8r `all_ranks_mean` (us) | 685.42 | **681.83** | **`-3.59`** |
| Profile 8r `slowest_p50 / mean / p95` (us) | `693.23 / 694.49 / 709.21` | **`689.63 / 690.67 / 697.44`** | **`-3.60 / -3.82 / -11.77`** |
| Ep10 `wall` mean / p50 / min (us) | `691.39 / 691.49 / 683.14` | **`687.98 / 687.46 / 680.88`** | **`-3.41 / -4.03 / -2.26`** |
| Ep10 `d_end / w_end` mean (us) | `169.52 / 483.11` | `170.01 / 481.49` | `+0.49 / -1.62` |
| Ep10 `g_end` mean / p50 (us) | `647.43 / 647.13` | `648.58 / 648.28` | `+1.15 / +1.15` |
| Ep10 `c_first` mean (us) | `612.97` | `612.60` | `-0.37` |
| Ep10 **`dd - g_end` mean / p50 / min** (us) | `26.82 / 27.29 / 10.48` | **`17.44 / 17.86 / 1.85`** | **`-9.38 / -9.43 / -8.63`** |
| Ep10 `rd - dd` mean (us) | `14.33` | `19.06` | `+4.73` *(rd still `-4.65 us` earlier!)* |
| Ep10 `c_end - rd` mean (us) | `2.80` | `2.90` | `+0.10` |
| Ep10 **`c_end - g_end` mean / p50 / min** (us) | `43.96 / 45.25 / 29.97` | **`39.40 / 38.74 / 27.35`** | **`-4.56 / -6.51 / -2.62`** |
| `C_SendBatch` p50 (rank0 / slowest, us) | `1.62 / 1.64` | `1.64 / 1.31` | `-0.33` on slowest |
| `C_SendBatch_FM` p50 (rank0 / slowest, us) | `1.60 / 1.63` | `1.74 / 1.51` | `-0.12` on slowest |
| `last_send - GMM2_end` (rank0 / slowest, us) | `17.12 / 19.89` | **`12.19 / 16.17`** | **`-4.93 / -3.72`** |
| `C_TailWait` p50 / max (slowest rank, us) | `1.87 / 36.57` | **`1.04 / 17.64`** | **`-0.83 / -18.93`!** |

## 5. Recommended Default Configuration for Landing
- Enable by default: **Prebuild + `gd_only` (`bit 10`) + Opt 1 (`bit 9`) + Opt 2 + S15 single `harvest_done()` + `RO 0x01 / 0-SO / tail 0x2D fencing NOP CQE` (`bit 25`)**, with **`alt_tail` (`bit 13`) OFF**.
## 6. EP64 `--shared 0` Validation (`B=68`, `flags=0x2599c4`, 68/68 Iterations 0-Glitch)
| Group | `--gmm-opt` | Verify (64r x 2 ep) | `all_ranks_mean` (us) | `slowest_p50` (us) | `slowest_mean` (us) | `slowest_p95` (us) | `iter_max` Range (us) | Delta vs `sh0_base` (`all / p50 / s_mean / p95`) |
|---|---|---:|---:|---:|---:|---:|---|---|
| **`sh0_g1_pre_ro_noso_cold`** | `3220953059` | **PASS** (`max_rel=0.003891`, `max_abs=0.007812`) | **669.94** | **678.53** | **678.39** | **682.17** | **`[675.50, 682.17]`** | **`-4.64 / -4.45 / -4.74 / -5.10`** |
| `sh0_g0_pre_orig_cold` | `3187398627` | — | 674.20 | 683.22 | 682.98 | 688.14 | `[679.45, 688.14]` | `-0.38 / +0.24 / -0.15 / +0.87` |
| `sh0_base_orig_cold` | `3187397091` | — | 674.58 | 682.98 | 683.13 | 687.27 | `[680.91, 687.27]` | baseline |
| `sh0_g1_pre_ro_noso_prof` (8r) | `3220953059` | — | **670.93** | **679.75** | **679.72** | 686.97 | `[677.13, 686.97]` | Ep10 `wall=676.26`, `g_end=600.62`, `dd-g=56.82`, `c-g=75.64`, `last_sb-g2=13.61/13.74`, 0 ovf/overlap |

## 7. 64P Standalone Combine Single-Op PR Gate (`pooled_combine`)
- **Build**: `run_combine_distributed.sh build` PASSED (`44.32 s`, `combine.o = 258,056 B`, `combine_distributed_host = 150,008 B`).
- **64P Gate Cases** (`nnodes=8`, `tokens=1024`, `topk=6`, `hidden=5120`, `local-experts=6`, `aivs=32`, `intra-urma=mesh`, `warmup=2`, `iterations=12`, `clock-align=1`):
  - `c64_sh0_aiv32_mesh` (`--shared 0`): **64/64 `POOLED_COMBINE_PASS`** (`fail_cnt=0`, 12/12 rounds PASS).
  - `c64_sh1_aiv32_mesh` (`--shared 1`): **64/64 `POOLED_COMBINE_PASS`** (`fail_cnt=0`, 12/12 rounds PASS).
