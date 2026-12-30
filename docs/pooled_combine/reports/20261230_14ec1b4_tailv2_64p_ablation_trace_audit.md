# Combine Tail v2 (`14ec1b4`) 64P Ablation & 14-Event Trace Audit

- **Branch / Commit**: `origin/codex/megamoe-pooled-combine-tail-v2 @ 14ec1b4f121a5148462bd24ec30fcc4b6443cc83`
- **Changes vs `b0a0c59`**: 3 headers only (`+12/-67`, zero ABI/Layout change, reused `b0a0c59` Host & `clock.rel.o`): (1) Opt B reverted `is_final_batch` `defer_mte=false` back to 100% RO + trailing `0x2D` NOP CQE; (2) Opt A reverted `multi_probe` (3-point probe) & `pre_empty_spins` while keeping 28 KiB UB preload (`S1..S15` fixed) + `12/4/2` dynamic chunks + post-`dd` safe stream; (3) Opt C unchanged.
- **Cluster Topology**: 8-node x 8-NPU (`world=64`), 4-node SuperPod affinity groups (`nnodes=8 x 8`, dual-SuperPod cross-fabric URMA)
- **Workload**: `full5_distributed` (`T=1024, E=384, L=6, P=6, F=1, H=5120, I=2304, cold_l2=1, cores=32G+16W+32D+16S+0C, combine_intra=mesh`)
- **Glitch Status**: **100% 0-Glitch** across all 6 stages (`post_clean=true`)

## 1. 64P Cold-L2 5-Way Ablation Summary (0-Glitch)

| Stage | Flags (Opt A/B/C) | Verify | Measured | `all_ranks_mean` (us) | `slowest_p50` (us) | `slowest_mean` (us) | `slowest_p95` (us) | `iter_max` Range (us) | Delta vs `g_base` (p50 / mean / all) |
|---|---|---|---:|---:|---:|---:|---:|---|---|
| `g_base_cold` | `0x1c25f9c4` (0/0/0) | - | 20 | 882.14 | 894.22 | 894.17 | 903.51 | [887.45, 903.51] | 0.00 / 0.00 / 0.00 |
| `g_b_cold` | `0x5c25f9c4` (0/1/0) | - | 20 | 881.15 | 893.69 | 893.74 | 900.36 | [887.05, 900.36] | -0.53 / -0.43 / -0.99 |
| `g_ac_cold` | `0xbc25f9c4` (1/0/1) | - | 20 | 880.77 | 888.53 | 888.89 | 895.17 | [884.79, 895.17] | -5.69 / -5.28 / -1.37 |
| `g_bc_cold` | `0xdc25f9c4` (0/1/1) | - | 20 | 879.56 | 887.54 | 887.11 | 893.78 | [882.54, 893.78] | -6.68 / -7.06 / -2.58 |
| `g_all_cold` | `0xfc25f9c4` (1/1/1) | 2x64 PASS | 20 | 879.26 | 886.52 | 887.31 | 895.25 | [880.95, 895.25] | -7.70 / -6.86 / -2.88 |
| `g_all_prof` | `0xfc25f9c4` (1/1/1 (prof)) | - | 8 | 879.94 | 888.35 | 888.77 | 895.18 | [884.22, 895.18] | - |

## 2. Ep10 Cluster Macro Breakdown (`14ec1b4 g_all_prof` vs `b0a0c59`)

| Profile | `wall` p50/max | `g_end` p50 | `c_first` p50 | `dd - g_end` p50/mean | `rd - dd` p50/mean | `c_end - rd` p50/mean | `c_end - g_end` p50/mean |
|---|---|---|---|---|---|---|---|
| **`14ec1b4 g_all_prof` (A+B+C)** | **880.78 / 885.98** | 646.54 | **616.44** | **210.45 / 214.47** | 18.57 / 14.62 | 2.68 / 3.49 | **233.43 / 232.58** |
| `b0a0c59 g_all_prof` (ref) | 886.92 / 898.24 | 646.75 | 624.51 | 217.95 / 221.30 | 15.70 / 15.49 | 2.57 / 3.74 | 240.52 / 240.53 |
| `b0a0c59 g_bc_prof` (ref) | 887.38 / 896.29 | 646.60 | 618.12 | 219.89 / 223.27 | 15.97 / 13.63 | 2.59 / 4.04 | 240.98 / 240.94 |

## 3. Verification of All 3 Target Hypotheses & Key Next Findings

1. **Opt A (`C_ReduceHit` & `C_ClaimMeta`)**: **100% VERIFIED!**
   - `C_ReduceHit p95` dropped **`-5.06 / -5.08 us`** back to **`7.28 / 7.17 us`** (`sum = 2609.1 / 2869.0 us`, vs `b0a0c59` `12.34/12.25 us`, `3767/3681 us`).
   - `C_ClaimMeta` stayed **100% zero-stall**: `n=47, n_tids=47, max_per_tid=1, gt1_tids=0, n_post_dd=0`, `pct_cm = 0.0%` on both `rank0` and `slowest rank61`.
   - `c_first p50` moved **`-8.07 us` earlier** (`624.51 -> 616.44 us`), and `reduce_gaps_post_dd` is **0.00 us** on both `rank0` and `rank61` (`n=0` on `rank61` — all 1024 tokens reduced before `dd`!).
   - One minor anomaly on `rank0`: `C_ReduceHit max = 45.54 us` (single outlier event; `p95` is only `7.28 us`).
2. **Opt B (`dd - g_end` recovery & synergy with Opt C)**: **100% VERIFIED!**
   - Reverting `is_final_batch` `ORDERED_COMPLETION (0x22)` back to 100% RO + trailing `0x2D` NOP CQE recovered **`-7.50 to -9.44 us` on `dd - g_end p50`** (`217.95..219.89 -> 210.45 us`, mean `214.47 us`) and **`-7.1 to -8.4 us` on `c_end - g_end p50`** (`240.52..240.98 -> 233.43 us`)!
   - `g_b_cold` alone recovered `-3.16 us` vs `b0a0c59 g_b_cold` (`896.90 -> 893.74 us`, `-0.53 / -0.43 / -0.99 us` vs `g_base_cold`), while combining B+C (`g_bc_cold`) or A+B+C (`g_all_cold`) exhibits strong positive synergy because Opt C unblocks `S0` finish/tail wait so B's earlier sends & lower `dd - g_end` translate directly to end-to-end wall time.
3. **End-to-End Breakthrough (`< 888 us` achieved!)**:
   - **`g_all_cold` (A+B+C, 64/64 x 2 verify PASS)**: **`slowest_p50 = 886.52 us` (`-7.70 us`), `slowest_mean = 887.31 us` (`-6.86 us`), `all_ranks_mean = 879.26 us` (`-2.88 us`)** — NEW CHAMPION!
   - **`g_bc_cold` (B+C)**: **`slowest_p50 = 887.54 us` (`-6.68 us`), `slowest_mean = 887.11 us` (`-7.06 us`), `slowest_p95 = 893.78 us` (`-9.73 us`), `all_ranks_mean = 879.56 us` (`-2.58 us`)** — virtually tied with `g_all_cold` (`+1.02` p50, `-0.20` mean).
   - **`g_ac_cold` (A+C)**: **`slowest_p50 = 888.53 us` (`-5.69 us`), `slowest_mean = 888.89 us` (`-5.28 us`)** — confirms Opt A + Opt C also stacks cleanly (`+1.6..+2.0 us` slower than adding Opt B).
4. **New Bottleneck Spotted on `slowest rank61` (`dd` now finishes AFTER `rd`!)**:
   - On `slowest rank61`, ALL 1024 Reduce tokens finished at `rd = 878.37 us` (`last_C_ReduceHit = 877.21 us`), **3.0 us BEFORE `dd = 881.35 us` and 3.5 us BEFORE the slowest Send worker's `C_NotifyReady = 881.84 us`**, holding `S0 C_CEndWait.end` to `884.60 us` and `c_end` to `885.98 us` (`c_end - rd = +7.61 us`)!
   - That means on the slowest rank of `14ec1b4`, **Reduce is completely hidden behind Send/URMA completion (`rd < dd`)**, and the remaining `+7.6 us` tail is purely `S0`/`S1..15` `C_TailWait -> C_NotifyReady -> dd -> C_CEndWait`!

## 4. Full 14-Event Panoramic Tables (`14ec1b4 g_all_prof` vs `b0a0c59 g_all_prof` & `cfd70f3 g_base_prof`)

#### 14ec1b4 g_all_prof (A+B+C, 0xfc25f9c4)

| Event | rank0 n | [min_ts, max_end] | p50 / p95 / max | sum (us) | slowest(rank61) n | [min_ts, max_end] | p50 / p95 / max | sum (us) |
|---|---:|---|---|---:|---:|---|---|---:|
| `C_Init` | 48 | [262.93, 607.42] | 0.67 / 110.22 / 110.59 | 1773.07 | 48 | [262.17, 592.19] | 0.80 / 110.78 / 112.02 | 1774.01 |
| `C_SendBatch` | 273 | [466.55, 628.58] | 0.90 / 4.86 / 5.65 | 372.28 | 275 | [461.49, 619.44] | 0.90 / 4.73 / 5.50 | 378.83 |
| `C_SendShared` | 0 | - | - | 0.00 | 0 | - | - | 0.00 |
| `C_SendScalar` | 0 | - | - | 0.00 | 0 | - | - | 0.00 |
| `C_DrainMte` | 15 | [487.57, 626.48] | 2.21 / 2.79 / 3.30 | 31.63 | 18 | [485.16, 608.04] | 1.92 / 2.65 / 2.94 | 33.16 |
| `C_TailWait` | 16 | [630.26, 853.07] | 123.29 / 150.38 / 222.81 | 1704.21 | 16 | [621.66, 875.09] | 101.31 / 136.43 / 253.43 | 1214.10 |
| `C_NotifyReady` | 16 | [731.04, 855.95] | 0.57 / 0.97 / 1.11 | 9.83 | 16 | [784.38, 881.84] | 0.58 / 0.74 / 1.03 | 9.67 |
| `C_ResetBank` | 16 | [529.49, 553.11] | 21.73 / 23.28 / 23.33 | 343.10 | 16 | [516.46, 540.23] | 22.34 / 23.48 / 23.64 | 351.99 |
| `C_ClaimMeta` | 47 | [549.64, 633.76] | 0.86 / 1.34 / 1.62 | 43.19 | 47 | [536.96, 625.21] | 0.84 / 1.09 / 1.16 | 38.87 |
| `C_PreArrivalWait` | 16 | [562.55, 660.42] | 84.77 / 97.50 / 97.65 | 1225.60 | 16 | [549.16, 654.99] | 93.91 / 105.28 / 105.69 | 1545.32 |
| `C_SentinelWait` | 125 | [278.86, 849.67] | 45.30 / 248.09 / 248.77 | 8790.16 | 189 | [278.32, 869.68] | 10.88 / 234.18 / 235.75 | 9140.95 |
| `C_ReduceHit` | 1024 | [616.11, 862.30] | 1.11 / 7.28 / 45.54 | 2609.13 | 1024 | [623.39, 877.21] | 1.51 / 7.17 / 13.20 | 2869.03 |
| `C_ReduceMiss` | 477 | [731.45, 855.34] | 1.43 / 6.78 / 12.92 | 1274.89 | 445 | [720.46, 871.57] | 1.64 / 6.32 / 9.70 | 1064.87 |
| `C_CEndWait` | 1 | [855.56, 864.61] | 9.05 / 9.05 / 9.05 | 9.05 | 1 | [880.36, 884.60] | 4.23 / 4.23 / 4.23 | 4.23 |

#### b0a0c59 g_all_prof (A+B+C, ref)

| Event | rank0 n | [min_ts, max_end] | p50 / p95 / max | sum (us) | slowest(rank30) n | [min_ts, max_end] | p50 / p95 / max | sum (us) |
|---|---:|---|---|---:|---:|---|---|---:|
| `C_Init` | 48 | [260.81, 589.46] | 0.41 / 110.20 / 110.28 | 1767.15 | 48 | [258.29, 601.99] | 0.47 / 111.13 / 111.32 | 1786.46 |
| `C_SendBatch` | 280 | [465.31, 620.46] | 0.80 / 5.44 / 7.22 | 374.01 | 293 | [456.63, 619.94] | 0.69 / 4.68 / 5.86 | 354.23 |
| `C_SendShared` | 0 | - | - | 0.00 | 0 | - | - | 0.00 |
| `C_SendScalar` | 0 | - | - | 0.00 | 0 | - | - | 0.00 |
| `C_DrainMte` | 15 | [484.42, 602.91] | 1.98 / 6.95 / 7.54 | 45.31 | 16 | [474.52, 599.46] | 2.04 / 2.54 / 2.84 | 30.13 |
| `C_TailWait` | 16 | [623.73, 853.25] | 118.32 / 162.74 / 229.51 | 1631.14 | 16 | [623.90, 851.38] | 96.32 / 167.90 / 227.48 | 1260.66 |
| `C_NotifyReady` | 16 | [780.08, 862.72] | 0.60 / 0.77 / 1.23 | 9.88 | 16 | [812.88, 856.63] | 0.60 / 0.75 / 1.38 | 9.99 |
| `C_ResetBank` | 16 | [481.75, 512.20] | 23.74 / 24.83 / 25.46 | 373.00 | 16 | [511.41, 536.11] | 21.99 / 23.45 / 23.77 | 346.73 |
| `C_ClaimMeta` | 47 | [502.46, 627.95] | 0.83 / 1.49 / 1.93 | 43.21 | 47 | [531.18, 629.19] | 1.09 / 1.88 / 1.96 | 54.37 |
| `C_PreArrivalWait` | 16 | [517.81, 659.20] | 136.85 / 140.32 / 140.34 | 1891.60 | 16 | [544.35, 657.70] | 109.93 / 112.22 / 113.24 | 1480.07 |
| `C_SentinelWait` | 109 | [276.59, 859.80] | 85.26 / 201.63 / 202.96 | 8471.06 | 106 | [274.55, 877.78] | 89.99 / 234.17 / 234.54 | 9282.24 |
| `C_ReduceHit` | 1024 | [614.83, 874.56] | 1.11 / 12.34 / 20.01 | 3767.32 | 1024 | [613.91, 894.58] | 1.08 / 12.25 / 26.80 | 3681.23 |
| `C_ReduceMiss` | 14 | [820.65, 860.58] | 0.97 / 5.31 / 6.58 | 26.70 | 39 | [826.34, 878.85] | 1.02 / 5.63 / 6.56 | 62.41 |
| `C_CEndWait` | 1 | [856.22, 876.82] | 20.60 / 20.60 / 20.60 | 20.60 | 1 | [854.48, 896.86] | 42.38 / 42.38 / 42.38 | 42.38 |

#### cfd70f3 g_base_prof (0/0/0, ref)

| Event | rank0 n | [min_ts, max_end] | p50 / p95 / max | sum (us) | slowest(rank29) n | [min_ts, max_end] | p50 / p95 / max | sum (us) |
|---|---:|---|---|---:|---:|---|---|---:|
| `C_Init` | 48 | [261.13, 597.09] | 0.76 / 112.76 / 112.89 | 1815.49 | 48 | [259.61, 597.48] | 0.35 / 109.70 / 110.25 | 1761.52 |
| `C_SendBatch` | 200 | [467.47, 623.63] | 1.73 / 5.85 / 8.21 | 447.50 | 205 | [461.76, 622.48] | 1.72 / 5.51 / 6.49 | 454.14 |
| `C_SendShared` | 0 | - | - | 0.00 | 0 | - | - | 0.00 |
| `C_SendScalar` | 0 | - | - | 0.00 | 0 | - | - | 0.00 |
| `C_DrainMte` | 13 | [490.94, 614.52] | 2.41 / 2.64 / 2.69 | 30.45 | 18 | [484.79, 622.86] | 1.83 / 2.83 / 3.13 | 33.32 |
| `C_TailWait` | 29 | [624.60, 851.84] | 1.79 / 128.05 / 225.83 | 1390.35 | 31 | [623.30, 885.38] | 6.16 / 143.53 / 260.63 | 1273.17 |
| `C_NotifyReady` | 16 | [737.05, 863.00] | 0.55 / 1.07 / 1.25 | 10.17 | 16 | [808.86, 892.73] | 0.56 / 1.12 / 1.18 | 10.63 |
| `C_ResetBank` | 16 | [496.28, 521.96] | 21.23 / 25.16 / 25.30 | 343.00 | 16 | [499.75, 526.55] | 23.56 / 26.21 / 26.42 | 378.65 |
| `C_ClaimMeta` | 105 | [517.28, 821.09] | 0.50 / 0.96 / 1.17 | 58.06 | 107 | [523.81, 845.22] | 0.46 / 1.11 / 1.47 | 58.62 |
| `C_PreArrivalWait` | 27 | [529.50, 650.80] | 73.14 / 110.83 / 121.25 | 1716.61 | 28 | [533.84, 651.76] | 56.66 / 116.78 / 117.09 | 1673.57 |
| `C_SentinelWait` | 144 | [278.38, 875.22] | 6.81 / 213.91 / 215.06 | 8365.68 | 148 | [275.89, 884.11] | 18.06 / 219.74 / 221.25 | 9388.42 |
| `C_ReduceHit` | 1024 | [613.42, 884.92] | 1.10 / 9.37 / 13.59 | 2757.79 | 1024 | [599.77, 891.01] | 1.08 / 9.28 / 14.84 | 2541.25 |
| `C_ReduceMiss` | 613 | [731.79, 879.63] | 1.05 / 8.85 / 15.82 | 1500.91 | 392 | [719.17, 885.32] | 1.17 / 8.79 / 12.71 | 1062.81 |
| `C_CEndWait` | 1 | [859.26, 887.22] | 27.96 / 27.96 / 27.96 | 27.96 | 1 | [892.73, 902.36] | 9.63 / 9.63 / 9.63 | 9.63 |

## 5. Three-Stage Uninstrumented Gap Breakdown & Finish-5 Timestamps (`14ec1b4 g_all_prof`)

#### 14ec1b4 g_all_prof (A+B+C, 0xfc25f9c4)

**rank0**

- Send tail batch gaps & `tw0_gap`:
| Role | tail_gap n | p50 / p95 / max (us) | sum (us) | gap_pct_p50 | tw0_gap p50 / max (us) |
|---|---:|---|---:|---:|---|
| `S0` | 4 | 3.66 / 11.68 / 11.68 | 20.13 | 81.1% | 3.67 / 3.67 |
| `NonFM_S` | 32 | 3.88 / 11.61 / 11.64 | 160.36 | 81.3% | 12.04 / 14.07 |
| `FM_S` | 25 | 2.15 / 11.76 / 11.86 | 108.24 | 80.3% | 12.15 / 14.37 |

- Reduce inter-hit gaps (`pre-dd` vs `post-dd`):
| Phase | Role | n | p50 / p95 / max (us) | sum_gap (us) | ClaimMeta% | ReduceMiss% | SentinelWait% | Other% | Uninst% |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|
| pre-dd | `NonFM_S` | 141 | 0.00 / 17.03 / 94.06 | 413.93 | 0.0% | 29.9% | 33.7% | 0.9% | 35.4% |
| pre-dd | `FM_S` | 118 | 0.00 / 16.62 / 75.01 | 347.77 | 0.0% | 42.6% | 21.8% | 0.8% | 34.8% |
| pre-dd | `R0_15` | 312 | 0.00 / 13.21 / 110.08 | 1230.63 | 0.0% | 34.5% | 36.6% | 0.0% | 28.9% |
| pre-dd | `W0_15` | 396 | 0.00 / 12.95 / 113.57 | 1280.60 | 0.0% | 37.4% | 42.5% | 0.0% | 20.1% |
| post-dd | `NonFM_S` | 3 | 0.00 / 0.00 / 0.00 | 0.00 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| post-dd | `FM_S` | 1 | 0.00 / 0.00 / 0.00 | 0.00 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| post-dd | `R0_15` | 2 | 0.00 / 0.00 / 0.00 | 0.00 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| post-dd | `W0_15` | 4 | 0.00 / 0.00 / 0.00 | 0.00 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |

- Finish-5 timestamps: `g2_end=617.06`, `g_end=650.57`, `last_C_TailWait=853.07` (`tid=0` S0), `dd=855.38`, `last_WaitOrMiss=855.34` (`tid=20` R0_15 `C_ReduceMiss`), `last_C_ReduceHit=862.30` (`tid=14` FM_S), `rd=863.40`, `S0_C_CEndWait.end=864.61` (`+2.31 us` after last ReduceHit), `c_end=866.01` (`c_end - rd = +2.61 us`).

**slowest(rank61)**

- Send tail batch gaps & `tw0_gap`:
| Role | tail_gap n | p50 / p95 / max (us) | sum (us) | gap_pct_p50 | tw0_gap p50 / max (us) |
|---|---:|---|---:|---:|---|
| `S0` | 8 | 2.11 / 3.27 / 3.27 | 17.15 | 69.8% | 2.67 / 2.67 |
| `NonFM_S` | 64 | 1.89 / 3.75 / 3.92 | 138.03 | 71.1% | 12.07 / 12.93 |
| `FM_S` | 53 | 1.85 / 3.51 / 5.69 | 115.24 | 68.2% | 10.49 / 11.26 |

- Reduce inter-hit gaps (`pre-dd` vs `post-dd`):
| Phase | Role | n | p50 / p95 / max (us) | sum_gap (us) | ClaimMeta% | ReduceMiss% | SentinelWait% | Other% | Uninst% |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|
| pre-dd | `NonFM_S` | 148 | 0.00 / 37.02 / 96.32 | 811.95 | 0.0% | 13.9% | 52.8% | 0.3% | 32.9% |
| pre-dd | `FM_S` | 125 | 0.00 / 26.88 / 109.95 | 760.91 | 0.0% | 22.1% | 44.6% | 0.6% | 32.7% |
| pre-dd | `R0_15` | 312 | 0.00 / 21.67 / 83.38 | 1340.89 | 0.0% | 25.4% | 47.2% | 0.0% | 27.4% |
| pre-dd | `W0_15` | 392 | 0.00 / 18.67 / 112.38 | 1794.75 | 0.0% | 22.4% | 53.0% | 0.0% | 24.6% |
| post-dd | `NonFM_S` | 0 | - | 0.00 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| post-dd | `FM_S` | 0 | - | 0.00 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| post-dd | `R0_15` | 0 | - | 0.00 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| post-dd | `W0_15` | 0 | - | 0.00 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |

- Finish-5 timestamps: `g2_end=607.91`, `g_end=645.75`, `last_C_TailWait=875.09` (`tid=0` S0), `dd=881.35`, `last_WaitOrMiss=871.57` (`tid=39` W0_15 `C_ReduceMiss`), `last_C_ReduceHit=877.21` (`tid=45` W0_15), `rd=878.37`, `S0_C_CEndWait.end=884.60` (`+7.39 us` after last ReduceHit), `c_end=885.98` (`c_end - rd = +7.61 us`).

## 6. Top-3 Slowest Send & Reduce Core Tail-25 us Event Replay (`14ec1b4 g_all_prof`)

#### 14ec1b4 g_all_prof (A+B+C, 0xfc25f9c4)

**rank0**

- Top-3 Slowest Send Cores (last 25 us window):
  - `tid=13` (`FM_S`, `last_sb_end=628.58`): C_SendBatch[614.33,615.15](0.82, a0=39,a1=7) -> (gap 2.03) C_SendBatch[617.18,618.95](1.77, a0=11,a1=36) -> (gap 1.99) C_SendBatch[620.94,621.91](0.96, a0=45,a1=19) -> (gap 2.12) C_DrainMte[624.03,626.48](2.45, a0=1,a1=0) -> (gap 1.26) C_SendBatch[627.74,628.58](0.84, a0=54,a1=7) -> (gap 4.66) C_ClaimMeta[633.24,633.76](0.52, a0=0,a1=1024) -> (gap 6.97) C_TailWait[640.73,766.78](126.06, a0=34,a1=0)
  - `tid=12` (`FM_S`, `last_sb_end=628.42`): C_SendBatch[614.25,615.05](0.80, a0=39,a1=7) -> (gap 1.92) C_SendBatch[616.98,618.92](1.95, a0=11,a1=37) -> (gap 1.93) C_SendBatch[620.86,621.98](1.12, a0=45,a1=19) -> (gap 2.02) C_DrainMte[624.00,626.22](2.21, a0=1,a1=0) -> (gap 1.31) C_SendBatch[627.53,628.42](0.89, a0=54,a1=6) -> (gap 4.37) C_ClaimMeta[632.79,633.36](0.57, a0=0,a1=1024) -> (gap 6.75) C_TailWait[640.11,752.08](111.97, a0=31,a1=0)
  - `tid=14` (`FM_S`, `last_sb_end=627.59`): C_SendBatch[614.20,615.01](0.82, a0=39,a1=7) -> (gap 2.03) C_SendBatch[617.05,618.69](1.64, a0=11,a1=31) -> (gap 2.13) C_SendBatch[620.82,621.92](1.10, a0=45,a1=21) -> (gap 2.06) C_DrainMte[623.98,625.16](1.18, a0=1,a1=0) -> (gap 1.50) C_SendBatch[626.65,627.59](0.93, a0=54,a1=7) -> (gap 4.81) C_ClaimMeta[632.39,633.17](0.77, a0=0,a1=1024) -> (gap 6.07) C_TailWait[639.24,763.66](124.41, a0=34,a1=0)
- Top-3 Slowest Reduce Cores (last 25 us window):
  - `tid=14` (`FM_S`, `last_rh_end=862.30`): C_ReduceMiss[836.80,843.17](6.37, a0=873,a1=6) -> (gap 0.00) C_ReduceMiss[843.16,843.60](0.43, a0=745,a1=6) -> (gap 0.00) C_ReduceHit[843.60,854.87](11.28, a0=873,a1=6) -> (gap 0.00) C_ReduceHit[854.87,862.30](7.43, a0=745,a1=6)
  - `tid=3` (`NonFM_S`, `last_rh_end=861.73`): C_ReduceHit[831.69,838.27](6.59, a0=982,a1=6) -> (gap 0.00) C_ReduceMiss[838.27,839.52](1.24, a0=866,a1=6) -> (gap 0.00) C_ReduceHit[839.52,840.54](1.02, a0=936,a1=6) -> (gap 0.00) C_ReduceHit[840.54,852.46](11.91, a0=981,a1=6) -> (gap 2.92) C_NotifyReady[855.38,855.95](0.57, a0=0,a1=0) -> (gap 0.00) C_ReduceHit[855.95,856.41](0.47, a0=866,a1=6) -> (gap 0.00) C_ReduceHit[856.41,861.73](5.31, a0=937,a1=6)
  - `tid=32` (`W0_15`, `last_rh_end=861.50`): C_ReduceMiss[834.59,840.13](5.54, a0=297,a1=6) -> (gap 0.00) C_ReduceMiss[840.13,849.09](8.96, a0=300,a1=6) -> (gap 0.00) C_ReduceHit[849.09,850.15](1.06, a0=472,a1=6) -> (gap 0.00) C_ReduceHit[850.15,850.55](0.40, a0=297,a1=6) -> (gap 0.00) C_ReduceHit[850.55,856.01](5.46, a0=300,a1=6) -> (gap 0.00) C_ReduceHit[856.01,856.54](0.53, a0=473,a1=6) -> (gap 0.00) C_ReduceHit[856.54,861.50](4.96, a0=298,a1=6)

**slowest(rank61)**

- Top-3 Slowest Send Cores (last 25 us window):
  - `tid=13` (`FM_S`, `last_sb_end=619.44`): C_SendBatch[594.57,595.25](0.68, a0=47,a1=7) -> (gap 1.96) C_SendBatch[597.21,598.14](0.94, a0=43,a1=7) -> (gap 1.61) C_SendBatch[599.76,601.49](1.73, a0=12,a1=30) -> (gap 1.63) C_SendBatch[603.12,603.70](0.58, a0=49,a1=6) -> (gap 1.66) C_DrainMte[605.37,607.88](2.51, a0=1,a1=0) -> (gap 1.41) C_SendBatch[609.29,610.51](1.23, a0=36,a1=20) -> (gap 2.07) C_SendBatch[612.59,613.63](1.04, a0=48,a1=13) -> (gap 2.23) C_SendBatch[615.86,616.73](0.87, a0=54,a1=7) -> (gap 1.87) C_SendBatch[618.59,619.44](0.85, a0=55,a1=6) -> (gap 4.44) C_ClaimMeta[623.88,624.39](0.51, a0=0,a1=1024) -> (gap 3.65) C_TailWait[628.04,629.84](1.80, a0=1,a1=0)
  - `tid=12` (`FM_S`, `last_sb_end=619.08`): C_SendBatch[594.61,595.35](0.74, a0=47,a1=6) -> (gap 2.03) C_SendBatch[597.38,598.10](0.72, a0=43,a1=7) -> (gap 1.79) C_SendBatch[599.90,601.15](1.25, a0=12,a1=23) -> (gap 1.60) C_SendBatch[602.75,603.49](0.74, a0=49,a1=7) -> (gap 3.37) C_SendBatch[606.86,607.83](0.97, a0=36,a1=7) -> (gap 1.98) C_SendBatch[609.81,610.90](1.09, a0=42,a1=20) -> (gap 1.75) C_SendBatch[612.65,613.24](0.59, a0=50,a1=7) -> (gap 2.73) C_SendBatch[615.97,616.75](0.78, a0=54,a1=6) -> (gap 1.71) C_SendBatch[618.45,619.08](0.62, a0=55,a1=6) -> (gap 5.01) C_ClaimMeta[624.09,624.72](0.63, a0=0,a1=1024) -> (gap 4.85) C_TailWait[629.57,736.72](107.15, a0=31,a1=0)
  - `tid=8` (`FM_S`, `last_sb_end=619.07`): C_SendBatch[594.75,595.59](0.84, a0=47,a1=7) -> (gap 1.69) C_SendBatch[597.28,597.87](0.59, a0=43,a1=6) -> (gap 1.98) C_SendBatch[599.85,601.34](1.49, a0=12,a1=24) -> (gap 1.63) C_SendBatch[602.97,603.67](0.70, a0=49,a1=7) -> (gap 1.55) C_DrainMte[605.22,606.36](1.14, a0=1,a1=0) -> (gap 1.22) C_SendBatch[607.58,608.54](0.95, a0=36,a1=6) -> (gap 2.21) C_SendBatch[610.74,612.20](1.45, a0=42,a1=21) -> (gap 1.71) C_SendBatch[613.91,614.54](0.63, a0=50,a1=6) -> (gap 1.64) C_SendBatch[616.18,616.85](0.67, a0=54,a1=7) -> (gap 1.56) C_SendBatch[618.41,619.07](0.66, a0=55,a1=7) -> (gap 4.93) C_ClaimMeta[624.01,624.64](0.64, a0=0,a1=1024) -> (gap 4.34) C_TailWait[628.99,752.59](123.60, a0=40,a1=0)
- Top-3 Slowest Reduce Cores (last 25 us window):
  - `tid=45` (`W0_15`, `last_rh_end=877.21`): C_ReduceHit[851.69,852.54](0.85, a0=976,a1=6) -> (gap 0.00) C_ReduceHit[852.54,853.03](0.49, a0=978,a1=6) -> (gap 0.00) C_ReduceMiss[853.03,858.59](5.56, a0=997,a1=6) -> (gap 0.00) C_ReduceMiss[858.59,859.38](0.79, a0=998,a1=6) -> (gap 0.00) C_ReduceHit[859.38,860.01](0.64, a0=313,a1=6) -> (gap 0.00) C_ReduceHit[860.01,871.28](11.27, a0=997,a1=6) -> (gap 0.00) C_ReduceHit[871.28,877.21](5.92, a0=998,a1=6)
  - `tid=39` (`W0_15`, `last_rh_end=876.34`): C_ReduceHit[850.85,855.42](4.57, a0=410,a1=6) -> (gap 1.45) C_SentinelWait[856.87,857.88](1.01, a0=1,a1=0) -> (gap 3.76) C_ReduceMiss[861.64,863.69](2.05, a0=311,a1=6) -> (gap 0.00) C_ReduceMiss[863.69,864.35](0.66, a0=405,a1=6) -> (gap 0.00) C_ReduceHit[864.35,864.96](0.61, a0=409,a1=6) -> (gap 0.00) C_ReduceHit[864.96,869.50](4.54, a0=405,a1=6) -> (gap 0.00) C_ReduceMiss[869.50,871.57](2.07, a0=311,a1=6) -> (gap 0.00) C_ReduceHit[871.57,876.34](4.78, a0=311,a1=6)
  - `tid=40` (`W0_15`, `last_rh_end=875.87`): C_ReduceHit[846.80,851.63](4.84, a0=605,a1=6) -> (gap 1.49) C_SentinelWait[853.12,854.13](1.01, a0=1,a1=0) -> (gap 3.79) C_ReduceMiss[857.92,859.70](1.79, a0=597,a1=6) -> (gap 0.00) C_ReduceMiss[859.70,860.14](0.44, a0=601,a1=6) -> (gap 0.00) C_ReduceMiss[860.14,865.34](5.19, a0=601,a1=6) -> (gap 0.00) C_ReduceMiss[865.34,870.31](4.98, a0=597,a1=6) -> (gap 0.00) C_ReduceHit[870.31,871.16](0.85, a0=601,a1=6) -> (gap 0.00) C_ReduceHit[871.16,875.87](4.71, a0=597,a1=6)

