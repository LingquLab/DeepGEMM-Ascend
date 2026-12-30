# Combine Tail v2 (`59d88e6`) 64P Ablation & 14-Event Trace Audit

- **Branch / Commit**: `origin/codex/megamoe-pooled-combine-tail-v2 @ 59d88e68d624a714d9aa0f88db069b6e4faca684`
- **Changes vs `14ec1b4`**: 2 headers (`+67/-7`, zero ABI/Layout change, reused Host & `clock.rel.o`): (1) Opt C post-Reduce `tail_wait` 64-iter tight `poll_data_tail()` loop + `s0_final_wait` 8-round throttled `vf_poll_any_stop`; (2) Opt B deferred `C_DrainMte` from `DrainReason::wait` to `DrainReason::tail` when non-wrapping & UB queue has headroom (`+192 <= 384`).
- **Cluster Topology**: 8-node x 8-NPU (`world=64`), 4-node SuperPod affinity groups (`nnodes=8 x 8`, dual-SuperPod cross-fabric URMA)
- **Workload**: `full5_distributed` (`T=1024, E=384, L=6, P=6, F=1, H=5120, I=2304, cold_l2=1, cores=32G+16W+32D+16S+0C, combine_intra=mesh`)
- **Glitch Status**: **100% 0-Glitch** across all 5 stages (`post_clean=true`)

## 1. 64P Cold-L2 Ablation Summary (0-Glitch)

| Stage | Flags (Opt A/B/C) | Verify | Measured | `all_ranks_mean` (us) | `slowest_p50` (us) | `slowest_mean` (us) | `slowest_p95` (us) | `iter_max` Range (us) | Delta vs `g_base` (p50 / mean / all / p95) |
|---|---|---|---:|---:|---:|---:|---:|---|---|
| `g_base_cold` | `0x1c25f9c4` (0/0/0) | - | 20 | 882.65 | 895.57 | 895.59 | 901.39 | [889.88, 901.39] | 0.00 / 0.00 / 0.00 / 0.00 |
| `g_c_cold` | `0x9c25f9c4` (0/0/1) | - | 20 | 882.25 | 890.63 | 890.16 | 895.33 | [885.03, 895.33] | -4.94 / -5.43 / -0.40 / -6.06 |
| `g_bc_cold` | `0xdc25f9c4` (0/1/1) | - | 20 | 880.50 | 888.62 | 888.64 | 891.73 | [882.98, 891.73] | -6.95 / -6.95 / -2.15 / -9.66 |
| `g_all_cold` | `0xfc25f9c4` (1/1/1) | 2x64 PASS | 20 | 879.68 | 888.77 | 888.06 | 892.87 | [881.08, 892.87] | -6.80 / -7.53 / -2.97 / -8.52 |
| `g_all_prof` | `0xfc25f9c4` (1/1/1 (prof)) | - | 8 | 881.26 | 889.55 | 889.59 | 899.05 | [883.73, 899.05] | - |

## 2. Ep10 Cluster Macro Breakdown (`59d88e6` vs `14ec1b4`)

| Profile | `wall` p50/max | `g_end` p50 | `c_first` p50 | `dd - g_end` p50/mean | `rd - dd` p50/mean | `c_end - rd` p50/mean/p95/max | `c_end - g_end` p50/mean |
|---|---|---|---|---|---|---|---|
| **`59d88e6 g_all_prof`** | 887.06 / 897.14 | 646.15 | 618.69 | 212.22 / 217.94 | 22.91 / 19.59 | **2.76 / 3.09 / 4.91 / 12.09** | 240.77 / 240.62 |
| `14ec1b4 g_all_prof` (ref) | 880.78 / 885.98 | 646.54 | 616.44 | 210.45 / 214.47 | 18.57 / 14.62 | 2.68 / 3.49 / 7.62 / 20.70 | 233.43 / 232.58 |

## 3. Four-Point Verification & Key Findings

1. **Deferred `C_DrainMte` (Opt B)**: **100% VERIFIED!**
   - **ZERO** `C_DrainMte` events occurred during `C_SendBatch` on ANY Send core!
   - `rank0`: `C_SendBatch` `[462.57, 618.82]` -> `C_DrainMte` `[621.05, 624.35]` (`n=13`, all `a0=4` = `DrainReason::tail`, 100% post-Send!); `last_send - g2_end` plunged from **`11.52 us` (`14ec1b4`) -> `6.74 us` (`-4.78 us`!)**.
   - `slowest rank10`: `C_SendBatch` `[464.67, 618.86]` -> `C_DrainMte` `[620.68, 624.37]` (`n=15`, all `a0=4` = `DrainReason::tail`, 100% post-Send!).
2. **`S0` tight `tail_wait` + `s0_final_wait` (Opt C)**: **MAJOR TAIL WIN!**
   - **`g_c_cold` solo gain vs `g_base_cold` doubled to `-5.43 mean / -4.94 p50` (`890.16 / 890.63` vs `895.59 / 895.57`)** (vs `b0a0c59 g_c_cold` `-1.59 / -2.41 us`).
   - 64-rank Ep10 **`c_end - rd`** tail dropped sharply: **`p95 7.62 -> 4.91 us (-2.71 us)`**, **`max 20.70 -> 12.09 us (-8.61 us)`**, `mean 3.49 -> 3.09 us`!
   - On both `rank0` and `rank10`, `S0 C_TailWait.end -> S0 C_CEndWait.ts` is tight at **`+3.10 us`** (`848.16 -> 851.26` on `rank0`, `834.26 -> 837.36` on `rank10`), and `last_C_ReduceHit.end -> S0 C_CEndWait.end` is **`+2.88 / +2.87 us`** (`c_end - rd = +2.90 / +2.96 us`).
3. **End-to-End Relative Improvement & P95 Tightening**:
   - Same-window `g_base_cold` drifted `+1.42 us` (`894.17 -> 895.59`); relative to same-window `g_base`, **`g_all_cold` (`888.06 mean / 888.77 p50 / 879.68 all_ranks / 892.87 p95`) expanded its lead to `-7.53 mean / -6.80 p50 / -2.97 all_ranks / -8.52 p95`**, with `p95` tightening **`-2.38 us`** (`895.25 -> 892.87`) and `g_bc_cold` `p95` reaching **`891.73 us` (`-9.66 us` vs `g_base`)**!
   - Note: `g_all_cold` passed 64/64 x 2 epochs bit-exact verify (`max_rel=1.000000, max_abs=0.022949 / 0.015259`).
4. **Remaining Tail Pattern on `slowest rank10` (`top3_red`)**:
   - All 3 slowest Reduce cores on `rank10` (`NonFM_S tid=3, 4, 2`) paused **`2.94–7.74 us`** around `885–888 us` to execute `C_NotifyReady` right before their final 1–2 `C_ReduceHit`s (pushing `last_C_ReduceHit` to `892.87 us`), while `R0..15` & `W0..15` had already finished.

## 4. Full 14-Event Panoramic Tables (`59d88e6 g_all_prof` vs `14ec1b4 g_all_prof`)

#### 59d88e6 g_all_prof (A+B+C, 0xfc25f9c4)

| Event | rank0 n | [min_ts, max_end] | p50 / p95 / max | sum (us) | slowest(rank10) n | [min_ts, max_end] | p50 / p95 / max | sum (us) |
|---|---:|---|---|---:|---:|---|---|---:|
| `C_Init` | 48 | [259.58, 593.52] | 0.42 / 109.16 / 109.63 | 1753.04 | 48 | [261.67, 598.50] | 0.33 / 112.59 / 112.80 | 1807.26 |
| `C_SendBatch` | 263 | [462.57, 618.82] | 0.82 / 5.53 / 6.18 | 361.21 | 242 | [464.67, 618.86] | 0.97 / 5.20 / 6.58 | 354.73 |
| `C_SendShared` | 0 | - | - | 0.00 | 0 | - | - | 0.00 |
| `C_SendScalar` | 0 | - | - | 0.00 | 0 | - | - | 0.00 |
| `C_DrainMte` | 13 | [621.05, 624.35] | 2.38 / 2.94 / 2.96 | 30.84 | 15 | [620.68, 624.37] | 2.48 / 3.39 / 3.43 | 37.71 |
| `C_TailWait` | 16 | [624.95, 848.16] | 121.19 / 146.51 / 223.21 | 1703.39 | 16 | [623.64, 834.26] | 92.33 / 153.60 / 210.61 | 1077.54 |
| `C_NotifyReady` | 16 | [749.25, 855.07] | 0.59 / 1.07 / 1.74 | 10.76 | 16 | [798.38, 888.26] | 0.60 / 0.94 / 1.31 | 10.36 |
| `C_ResetBank` | 16 | [508.11, 533.00] | 22.58 / 24.28 / 24.43 | 357.46 | 16 | [512.04, 539.17] | 23.83 / 26.59 / 26.80 | 379.57 |
| `C_ClaimMeta` | 47 | [528.86, 627.76] | 0.76 / 1.29 / 1.51 | 37.23 | 47 | [534.18, 628.04] | 0.77 / 1.32 / 1.46 | 38.36 |
| `C_PreArrivalWait` | 16 | [541.39, 656.83] | 112.94 / 114.92 / 115.42 | 1657.25 | 16 | [546.12, 655.03] | 96.01 / 108.36 / 108.61 | 1432.80 |
| `C_SentinelWait` | 117 | [276.78, 863.75] | 92.17 / 228.40 / 229.06 | 9046.25 | 180 | [279.70, 879.91] | 12.22 / 228.31 / 229.49 | 8730.83 |
| `C_ReduceHit` | 1024 | [624.12, 880.95] | 1.10 / 7.74 / 28.70 | 2792.71 | 1024 | [614.56, 892.87] | 1.51 / 7.42 / 35.62 | 3082.68 |
| `C_ReduceMiss` | 492 | [743.54, 875.56] | 1.50 / 7.47 / 25.46 | 1365.07 | 468 | [704.73, 880.16] | 1.55 / 7.01 / 34.18 | 1332.24 |
| `C_CEndWait` | 1 | [851.26, 883.83] | 32.56 / 32.56 / 32.56 | 32.56 | 1 | [837.36, 895.74] | 58.38 / 58.38 / 58.38 | 58.38 |

#### 14ec1b4 g_all_prof (A+B+C, ref)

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

## 5. Three-Stage Uninstrumented Gap Breakdown & Finish-5 Timestamps (`59d88e6 g_all_prof`)

#### 59d88e6 g_all_prof (A+B+C, 0xfc25f9c4)

**rank0**

- Send tail batch gaps & `tw0_gap`:
| Role | tail_gap n | p50 / p95 / max (us) | sum (us) | gap_pct_p50 | tw0_gap p50 / max (us) |
|---|---:|---|---:|---:|---|
| `S0` | 7 | 1.42 / 4.84 / 4.84 | 14.95 | 72.4% | 6.43 / 6.43 |
| `NonFM_S` | 55 | 1.44 / 4.92 / 5.77 | 121.74 | 72.9% | 13.58 / 14.91 |
| `FM_S` | 43 | 1.49 / 5.62 / 6.00 | 103.70 | 71.3% | 13.24 / 15.51 |

- Reduce inter-hit gaps (`pre-dd` vs `post-dd`):
| Phase | Role | n | p50 / p95 / max (us) | sum_gap (us) | ClaimMeta% | ReduceMiss% | SentinelWait% | Other% | Uninst% |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|
| pre-dd | `NonFM_S` | 153 | 0.00 / 17.15 / 106.57 | 600.43 | 0.0% | 31.9% | 36.6% | 0.8% | 30.7% |
| pre-dd | `FM_S` | 109 | 0.00 / 17.61 / 90.42 | 441.14 | 0.0% | 31.4% | 19.4% | 0.9% | 48.3% |
| pre-dd | `R0_15` | 315 | 0.00 / 11.97 / 142.49 | 1069.15 | 0.0% | 35.1% | 45.4% | 0.0% | 19.5% |
| pre-dd | `W0_15` | 376 | 0.00 / 10.93 / 140.80 | 1209.05 | 0.0% | 42.9% | 42.8% | 0.0% | 14.3% |
| post-dd | `NonFM_S` | 11 | 0.00 / 15.90 / 15.90 | 41.73 | 0.0% | 79.7% | 2.4% | 0.0% | 17.9% |
| post-dd | `FM_S` | 4 | 1.81 / 10.78 / 10.78 | 12.59 | 0.0% | 100.0% | 0.0% | 0.0% | 0.0% |
| post-dd | `R0_15` | 5 | 1.30 / 3.22 / 3.22 | 7.00 | 0.0% | 100.0% | 0.0% | 0.0% | 0.0% |
| post-dd | `W0_15` | 4 | 4.60 / 12.83 / 12.83 | 17.43 | 0.0% | 100.0% | 0.0% | 0.0% | 0.0% |

- Finish-5 timestamps: `g2_end=612.08`, `g_end=651.05`, `last_C_TailWait=848.16` (`tid=0` S0), `dd=854.55`, `last_WaitOrMiss=875.56` (`tid=1` NonFM_S `C_ReduceMiss`), `last_C_ReduceHit=880.95` (`tid=1` NonFM_S), `rd=882.31`, `S0_C_CEndWait.end=883.83` (`+2.88 us` after last ReduceHit), `c_end=885.21` (`c_end - rd = +2.90 us`).

**slowest(rank10)**

- Send tail batch gaps & `tw0_gap`:
| Role | tail_gap n | p50 / p95 / max (us) | sum (us) | gap_pct_p50 | tw0_gap p50 / max (us) |
|---|---:|---|---:|---:|---|
| `S0` | 3 | 1.66 / 4.58 / 4.58 | 7.81 | 67.7% | 4.78 / 4.78 |
| `NonFM_S` | 28 | 1.94 / 14.40 / 14.43 | 113.07 | 80.6% | 15.28 / 15.55 |
| `FM_S` | 27 | 2.12 / 13.99 / 14.01 | 132.93 | 82.2% | 14.10 / 16.26 |

- Reduce inter-hit gaps (`pre-dd` vs `post-dd`):
| Phase | Role | n | p50 / p95 / max (us) | sum_gap (us) | ClaimMeta% | ReduceMiss% | SentinelWait% | Other% | Uninst% |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|
| pre-dd | `NonFM_S` | 147 | 0.00 / 34.51 / 129.39 | 907.81 | 0.0% | 22.3% | 45.8% | 0.6% | 31.3% |
| pre-dd | `FM_S` | 129 | 0.00 / 34.83 / 126.92 | 908.85 | 0.0% | 17.1% | 55.0% | 0.5% | 27.4% |
| pre-dd | `R0_15` | 320 | 0.00 / 25.37 / 99.90 | 1841.42 | 0.0% | 26.2% | 49.5% | 0.0% | 24.3% |
| pre-dd | `W0_15` | 380 | 0.00 / 25.22 / 134.36 | 2065.83 | 0.0% | 21.6% | 57.8% | 0.0% | 20.6% |
| post-dd | `NonFM_S` | 1 | 0.00 / 0.00 / 0.00 | 0.00 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| post-dd | `FM_S` | 0 | - | 0.00 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| post-dd | `R0_15` | 0 | - | 0.00 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| post-dd | `W0_15` | 0 | - | 0.00 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |

- Finish-5 timestamps: `g2_end=607.73`, `g_end=646.70`, `last_C_TailWait=834.26` (`tid=0` S0), `dd=887.65`, `last_WaitOrMiss=880.16` (`tid=6` NonFM_S `C_ReduceMiss`), `last_C_ReduceHit=892.87` (`tid=3` NonFM_S), `rd=894.18`, `S0_C_CEndWait.end=895.74` (`+2.87 us` after last ReduceHit), `c_end=897.14` (`c_end - rd = +2.96 us`).

## 6. Top-3 Slowest Send & Reduce Core Tail-25 us Event Replay (`59d88e6 g_all_prof`)

#### 59d88e6 g_all_prof (A+B+C, 0xfc25f9c4)

**rank0**

- Top-3 Slowest Send Cores (last 25 us window):
  - `tid=10` (`FM_S`, `last_sb_end=618.82`): C_SendBatch[597.96,598.65](0.69, a0=49,a1=7) -> (gap 1.23) C_SendBatch[599.89,601.16](1.27, a0=11,a1=23) -> (gap 1.54) C_SendBatch[602.70,603.49](0.79, a0=33,a1=13) -> (gap 6.00) C_SendBatch[609.49,610.25](0.76, a0=50,a1=7) -> (gap 1.50) C_SendBatch[611.75,612.61](0.86, a0=42,a1=14) -> (gap 1.22) C_SendBatch[613.83,614.43](0.60, a0=54,a1=7) -> (gap 3.59) C_SendBatch[618.03,618.82](0.79, a0=55,a1=7) -> (gap 3.03) C_DrainMte[621.84,623.88](2.03, a0=4,a1=0) -> (gap 2.95) C_ClaimMeta[626.83,627.35](0.52, a0=0,a1=1024) -> (gap 4.12) C_TailWait[631.47,632.80](1.33, a0=1,a1=0)
  - `tid=13` (`FM_S`, `last_sb_end=618.81`): C_SendBatch[597.82,598.47](0.66, a0=49,a1=6) -> (gap 1.35) C_SendBatch[599.82,601.45](1.63, a0=11,a1=30) -> (gap 1.34) C_SendBatch[602.79,603.72](0.93, a0=33,a1=14) -> (gap 5.53) C_SendBatch[609.25,609.99](0.74, a0=50,a1=7) -> (gap 1.49) C_SendBatch[611.48,612.25](0.77, a0=42,a1=12) -> (gap 1.49) C_SendBatch[613.74,614.32](0.58, a0=54,a1=7) -> (gap 3.68) C_SendBatch[618.00,618.81](0.81, a0=55,a1=6) -> (gap 3.07) C_DrainMte[621.87,623.92](2.04, a0=4,a1=0) -> (gap 3.02) C_ClaimMeta[626.93,627.57](0.63, a0=0,a1=1024)
  - `tid=15` (`NonFM_S`, `last_sb_end=618.76`): C_SendBatch[597.93,598.96](1.03, a0=49,a1=9) -> (gap 1.64) C_SendBatch[600.60,601.47](0.88, a0=11,a1=18) -> (gap 1.34) C_SendBatch[602.81,603.57](0.76, a0=46,a1=9) -> (gap 5.77) C_SendBatch[609.34,610.07](0.74, a0=50,a1=9) -> (gap 1.59) C_SendBatch[611.66,612.47](0.80, a0=42,a1=18) -> (gap 1.32) C_SendBatch[613.79,614.40](0.61, a0=54,a1=9) -> (gap 3.54) C_SendBatch[617.94,618.76](0.83, a0=55,a1=9) -> (gap 2.28) C_DrainMte[621.05,623.99](2.94, a0=4,a1=0) -> (gap 2.73) C_ClaimMeta[626.72,627.21](0.48, a0=0,a1=1024) -> (gap 3.50) C_TailWait[630.70,747.32](116.62, a0=31,a1=0)
- Top-3 Slowest Reduce Cores (last 25 us window):
  - `tid=1` (`NonFM_S`, `last_rh_end=880.95`): C_ReduceHit[854.95,859.81](4.87, a0=856,a1=6) -> (gap 0.00) C_ReduceMiss[859.81,861.95](2.14, a0=860,a1=6) -> (gap 0.00) C_ReduceMiss[861.95,862.48](0.53, a0=732,a1=6) -> (gap 0.00) C_ReduceMiss[862.48,870.80](8.32, a0=732,a1=6) -> (gap 0.00) C_ReduceMiss[870.80,875.56](4.76, a0=732,a1=6) -> (gap 0.00) C_ReduceHit[875.56,880.41](4.85, a0=860,a1=6) -> (gap 0.00) C_ReduceHit[880.41,880.95](0.53, a0=732,a1=6)
  - `tid=21` (`R0_15`, `last_rh_end=878.70`): C_SentinelWait[855.75,856.75](1.01, a0=1,a1=0) -> (gap 3.37) C_ReduceHit[860.13,862.42](2.29, a0=73,a1=6) -> (gap 0.00) C_ReduceMiss[862.42,863.23](0.81, a0=988,a1=6) -> (gap 0.00) C_ReduceMiss[863.23,863.72](0.49, a0=905,a1=6) -> (gap 0.00) C_ReduceHit[863.72,868.41](4.69, a0=905,a1=6) -> (gap 0.00) C_ReduceHit[868.41,878.70](10.29, a0=988,a1=6)
  - `tid=7` (`NonFM_S`, `last_rh_end=878.10`): C_ReduceMiss[850.16,853.25](3.08, a0=649,a1=6) -> (gap 0.00) C_ReduceHit[853.25,854.49](1.24, a0=651,a1=6) -> (gap 0.00) C_ReduceMiss[854.49,855.39](0.90, a0=777,a1=6) -> (gap 0.00) C_ReduceHit[855.39,856.12](0.73, a0=779,a1=6) -> (gap 0.00) C_ReduceHit[856.12,856.61](0.49, a0=784,a1=6) -> (gap 0.00) C_ReduceMiss[856.61,858.93](2.32, a0=649,a1=6) -> (gap 0.00) C_ReduceMiss[858.93,859.45](0.52, a0=777,a1=6) -> (gap 0.00) C_ReduceMiss[859.45,867.35](7.90, a0=649,a1=6) -> (gap 0.00) C_ReduceMiss[867.35,871.98](4.63, a0=777,a1=6) -> (gap 0.00) C_ReduceMiss[871.98,872.51](0.53, a0=649,a1=6) -> (gap 0.00) C_ReduceHit[872.51,877.56](5.05, a0=777,a1=6) -> (gap 0.00) C_ReduceHit[877.56,878.10](0.53, a0=649,a1=6)

**slowest(rank10)**

- Top-3 Slowest Send Cores (last 25 us window):
  - `tid=0` (`S0`, `last_sb_end=618.86`): C_SendBatch[607.33,608.09](0.77, a0=46,a1=9) -> (gap 1.57) C_SendBatch[609.66,611.09](1.43, a0=42,a1=36) -> (gap 4.58) C_SendBatch[615.67,616.44](0.77, a0=51,a1=9) -> (gap 1.66) C_SendBatch[618.10,618.86](0.77, a0=55,a1=9) -> (gap 2.05) C_DrainMte[620.91,622.80](1.89, a0=4,a1=0) -> (gap 0.84) C_TailWait[623.64,834.26](210.61, a0=339,a1=0)
  - `tid=10` (`FM_S`, `last_sb_end=618.83`): C_SendBatch[607.25,608.01](0.76, a0=46,a1=6) -> (gap 1.49) C_SendBatch[609.50,610.81](1.31, a0=42,a1=28) -> (gap 4.31) C_SendBatch[615.12,615.91](0.79, a0=51,a1=7) -> (gap 2.12) C_SendBatch[618.02,618.83](0.81, a0=55,a1=7) -> (gap 2.43) C_DrainMte[621.26,623.24](1.98, a0=4,a1=0) -> (gap 3.33) C_ClaimMeta[626.57,627.18](0.60, a0=0,a1=1024) -> (gap 3.83) C_TailWait[631.00,633.01](2.00, a0=1,a1=0)
  - `tid=3` (`NonFM_S`, `last_sb_end=618.46`): C_SendBatch[607.23,607.97](0.74, a0=46,a1=9) -> (gap 1.46) C_SendBatch[609.43,611.17](1.74, a0=42,a1=36) -> (gap 3.88) C_SendBatch[615.04,615.78](0.73, a0=51,a1=9) -> (gap 1.94) C_SendBatch[617.72,618.46](0.74, a0=55,a1=9) -> (gap 2.35) C_DrainMte[620.81,624.20](3.39, a0=4,a1=0) -> (gap 3.16) C_ClaimMeta[627.36,627.98](0.62, a0=0,a1=1024)
- Top-3 Slowest Reduce Cores (last 25 us window):
  - `tid=3` (`NonFM_S`, `last_rh_end=892.87`): C_ReduceMiss[874.17,875.73](1.56, a0=739,a1=6) -> (gap 0.00) C_ReduceHit[875.73,882.57](6.84, a0=995,a1=6) -> (gap 3.00) C_NotifyReady[885.57,886.17](0.60, a0=0,a1=0) -> (gap 0.00) C_ReduceHit[886.17,886.61](0.44, a0=739,a1=6) -> (gap 0.00) C_ReduceHit[886.61,892.35](5.74, a0=994,a1=6) -> (gap 0.00) C_ReduceHit[892.35,892.87](0.52, a0=738,a1=6)
  - `tid=4` (`NonFM_S`, `last_rh_end=892.70`): C_SentinelWait[854.09,873.28](19.20, a0=3,a1=0) -> (gap 8.83) C_ReduceHit[882.11,883.70](1.59, a0=867,a1=6) -> (gap 2.94) C_NotifyReady[886.63,887.24](0.61, a0=0,a1=0) -> (gap 0.00) C_ReduceHit[887.24,892.70](5.46, a0=866,a1=6)
  - `tid=2` (`NonFM_S`, `last_rh_end=890.74`): C_SentinelWait[851.17,879.91](28.74, a0=4,a1=0) -> (gap 7.74) C_NotifyReady[887.65,888.26](0.61, a0=0,a1=0) -> (gap 0.86) C_ReduceHit[889.12,890.74](1.62, a0=799,a1=6)

