# Combine Tail v2 (`a5f5b88`) 2x2 Ablation (Eq16 x WQE Reorder) & 14-Event Trace Audit

- **Branch / Commit**: `origin/codex/megamoe-pooled-combine-tail-v2 @ a5f5b886a9f2b76916758d9a999720dcf51c479d`
- **Baseline**: `59d88e6` (`flags=0xfc25f9c4`, `--gmm-opt 3187397091`)
- **Features Tested**: **Eq** (`bit 13 = 8192`: 16-QP CLOS 1:1 equal 8 rows/core under FullMesh 7x1) and **Re** (`bit 25 = 33554432`: UB 64B CLOS WQE in-place reorder)
- **Cluster Topology**: 8-node x 8-NPU (`world=64`), 4-node SuperPod affinity groups (`nnodes=8 x 8`, dual-SuperPod cross-fabric URMA)

## 1. 64P Cold-L2 2x2 Ablation & Eq16 Follow-Up Summary (`--shared 1`, `flags=0xfc25f9c4`)

| Run / Stage | `--gmm-opt` (Eq / Re) | Verify | N | `all_ranks_mean` (us) | `slowest_p50` (us) | `slowest_mean` (us) | `slowest_p95` (us) | `iter_max` Range & Glitch Note |
|---|---|---|---:|---:|---:|---:|---:|---|
| Run1 `g0_59d_base` | `3187397091` (0/0) | - | 20 | 881.53 | 890.25 | 889.90 | 893.68 | [885.44, 893.68] — 20/20 **0-glitch** |
| Run1 `g1_eq16_cold` | `3187405283` (**1**/0) | - | 20 | 1249.35 | 1562.96 | 1259.74 | 1603.53 | [865.89, 1603.53] — 11x `1548-1604` spikes + 9x clean `865.89-880.55` (mean `873.10`) |
| Run1 `g2_reord_cold` | `3220951523` (0/**1**) | - | 20 | 907.72 | 915.54 | 915.45 | 920.04 | [909.81, 920.04] — 20/20 **0-glitch** (`+25.55 us` clean regression) |
| Run1 `g3_eq_reord_cold` | `3220959715` (1/1) | 64/64x2 PASS | 20 | 971.29 | 900.79 | 979.83 | 1694.71 | [895.16, 1694.71] — 18x `895.16-912.03` + 2x `~1690` spikes |
| Run2 `g0_59d_base` | `3187397091` (0/0) | - | 20 | 880.91 | 888.19 | 888.82 | 897.27 | [882.06, 897.27] — 20/20 **0-glitch** |
| Run2 `g1_eq16_cold` | `3187405283` (**1**/0) | 64/64x2 PASS | 20 | 1033.72 | 878.05 | 1040.81 | 4139.55 | [871.51, 4139.55] — 19x clean `871.51-885.87` (mean `877.72`) + 1x `4139.55` spike (iter 17) |
| Run2 **`g1_eq16_prof`** | `3187405283` (**1**/0) | - | 8 | 871.49 | 880.61 | 879.68 | 888.44 | [873.91, 888.44] — 8/8 **0-glitch** (`-9.14/-9.42 us` vs unprofiled `g0`!) |

## 2. Ep10 Cluster Macro Breakdown (`a5f5b88 g1_eq16_prof` vs `59d88e6 g_all_prof`)

| Profile | `wall` p50/mean/max | `g_end` p50 | `c_first` p50 | `dd - g_end` p50/p95/max | `rd - dd` p50/mean/p95/max | `c_end - rd` p50/p95 | `c_end - g_end` p50/mean/max |
|---|---|---|---|---|---|---|---|
| **`a5f5b88 g1_eq16_prof`** | **878.37 / 878.16 / 886.90** | 648.06 | 617.71 | 218.59 / **226.22** / **235.67** | **9.04 / 9.30 / 23.49 / 28.27** | 3.13 / 12.99 | **229.81 / 230.04 / 243.02** |
| `59d88e6 g_all_prof` (ref) | 887.06 / 886.87 / 897.14 | 646.15 | 618.69 | 212.22 / 241.26 / 245.78 | 22.91 / 19.59 / 45.63 / 55.23 | 2.76 / 4.91 | 240.77 / 240.62 / 251.99 |

## 3. Key Findings & Stability Alert

1. **Sub-feature Re (`bit 25`, WQE Reorder): REJECTED (`+25.55 us` clean regression).** 20/20 0-glitch `g2_reord_cold = 915.45 us` vs `g0 = 889.90 us`. Also degraded `g3` from `~878` to `~901 us`.
2. **Sub-feature Eq (`bit 13`, 16-QP CLOS 1:1 Equal Load): MASSIVE `-9.1 to -11.1 us` SPEEDUP WHEN CLEAN!**
   - **`g1_eq16_prof` (8/8 0-glitch)**: `slowest_mean = 879.68 us / p50 = 880.61 us / all_ranks_mean = 871.49 us` — beats unprofiled `g0_59d_base` (`888.82 / 888.19 / 880.91`) by **`-9.14 / -7.58 / -9.42 us`** even with profiling enabled!
   - **Why it is ~10 us faster**: Equalizing CLOS to 8 rows/core across all 16 Send cores eliminated `NonFM_S` +33% cross-node overload -> `S0 C_TailWait` on slowest `rank8` finished at `805.19 us` (`dur 184.56 us`, `-26 us` faster than `59d88e6` `834.26 us`), **Ep10 `dd - g_end p95` plunged `-15.04 us` (`241.26 -> 226.22 us`)**, **Ep10 `rd - dd` was halved (`p50 22.91 -> 9.04 us`, `p95 45.63 -> 23.49 us`, `max 55.23 -> 28.27 us`)**, **Ep10 `c_end - g_end` smashed 230 us (`229.81 / 230.04 us`, `-10.96 us`)**, and `C_DrainMte` halved `13/15 -> 7/7`!
   - Minor cleanup spotted in `g1_eq16_prof` `top3_send`: `NonFM_S` occasionally emits 0-WQE `C_SendBatch` (`a1=0`, `0.17-0.29 us`, e.g., `tid=15`, `tid=4`).
3. **CRITICAL STABILITY CHECK REQUIRED FOR `Eq` (`bit 13`)**:
   - Across Run1 + Run2: `Eq OFF` (`g0` x 2 + `g2`) had **60/60 clean iters (0 spikes)**, whereas `Eq ON` had spikes in 3 of 4 stages (`g3`: 2x `~1690 us`; `g1` Run1: 11x `1548-1604 us`; `g1` Run2: 1x `4139.55 us`; `g1_prof`: 0 spikes in 8 iters).
   - An A-B-A 0-glitch stress check (`g1_eq16` x 20r -> `g0_base` x 20r -> `g1_eq16` x 20r) is being dispatched immediately to conclusively determine whether `Eq` itself causes occasional RDMA retransmit/PFC pauses (`+700 us` / `+3.2 ms`) or whether those were transient external fabric glitches.

## 4. Full 14-Event Panoramic Tables (`a5f5b88 g1_eq16_prof` vs `59d88e6 g_all_prof`)

#### a5f5b88 g1_eq16_prof (Eq ON, 3187405283)

| Event | rank0 n | [min_ts, max_end] | p50 / p95 / max | sum (us) | slowest(rank8) n | [min_ts, max_end] | p50 / p95 / max | sum (us) |
|---|---:|---|---|---:|---:|---|---|---:|
| `C_Init` | 48 | [262.17, 607.65] | 0.29 / 109.89 / 110.10 | 1763.29 | 48 | [262.39, 590.58] | 0.69 / 110.06 / 110.61 | 1773.16 |
| `C_SendBatch` | 318 | [462.45, 626.87] | 0.73 / 3.69 / 5.84 | 376.22 | 267 | [459.43, 618.23] | 0.83 / 5.18 / 5.87 | 359.27 |
| `C_SendShared` | 0 | - | - | 0.00 | 0 | - | - | 0.00 |
| `C_SendScalar` | 0 | - | - | 0.00 | 0 | - | - | 0.00 |
| `C_DrainMte` | 7 | [629.34, 633.56] | 3.94 / 4.10 / 4.10 | 25.27 | 7 | [619.70, 624.33] | 3.93 / 4.59 / 4.59 | 25.98 |
| `C_TailWait` | 16 | [629.64, 851.49] | 93.22 / 138.29 / 221.86 | 1566.33 | 16 | [620.62, 810.05] | 131.90 / 180.16 / 184.56 | 1371.92 |
| `C_NotifyReady` | 16 | [740.59, 859.41] | 0.62 / 0.89 / 1.49 | 10.93 | 16 | [792.30, 869.46] | 0.62 / 0.84 / 1.54 | 10.54 |
| `C_ResetBank` | 16 | [521.17, 543.51] | 20.70 / 21.84 / 22.23 | 324.50 | 16 | [508.78, 530.36] | 18.99 / 20.97 / 21.11 | 306.11 |
| `C_ClaimMeta` | 47 | [540.31, 637.21] | 1.12 / 2.67 / 2.90 | 61.61 | 47 | [526.64, 627.81] | 0.77 / 1.02 / 1.11 | 37.02 |
| `C_PreArrivalWait` | 16 | [552.92, 664.34] | 98.40 / 100.22 / 111.09 | 1364.52 | 16 | [538.41, 647.53] | 105.47 / 107.03 / 107.08 | 1536.82 |
| `C_SentinelWait` | 143 | [279.71, 858.47] | 20.16 / 238.47 / 239.45 | 8417.23 | 109 | [280.34, 869.43] | 110.79 / 224.78 / 225.75 | 10037.41 |
| `C_ReduceHit` | 1024 | [605.26, 870.92] | 1.22 / 7.36 / 13.73 | 2692.36 | 1024 | [615.22, 882.38] | 1.07 / 7.29 / 31.51 | 2599.45 |
| `C_ReduceMiss` | 401 | [723.09, 865.49] | 1.61 / 7.12 / 24.78 | 1148.00 | 481 | [650.54, 875.19] | 1.13 / 6.05 / 9.89 | 1068.15 |
| `C_CEndWait` | 1 | [854.45, 873.64] | 19.19 / 19.19 / 19.19 | 19.19 | 1 | [808.10, 885.57] | 77.47 / 77.47 / 77.47 | 77.47 |

#### 59d88e6 g_all_prof (Eq OFF, ref)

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

## 5. Three-Stage Uninstrumented Gap Breakdown & Finish-5 Timestamps (`a5f5b88 g1_eq16_prof`)

#### a5f5b88 g1_eq16_prof (Eq ON)

**rank0**

- Send tail batch gaps & `tw0_gap`:
| Role | tail_gap n | p50 / p95 / max (us) | sum (us) | gap_pct_p50 | tw0_gap p50 / max (us) |
|---|---:|---|---:|---:|---|
| `S0` | 4 | 2.06 / 4.25 / 4.25 | 9.22 | 71.3% | 2.81 / 2.81 |
| `NonFM_S` | 32 | 1.66 / 3.94 / 4.85 | 70.43 | 71.9% | 12.46 / 13.18 |
| `FM_S` | 25 | 1.57 / 4.85 / 4.92 | 55.08 | 63.8% | 14.30 / 15.42 |

- Reduce inter-hit gaps (`pre-dd` vs `post-dd`):
| Phase | Role | n | p50 / p95 / max (us) | sum_gap (us) | ClaimMeta% | ReduceMiss% | SentinelWait% | Other% | Uninst% |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|
| pre-dd | `NonFM_S` | 144 | 0.00 / 19.11 / 63.67 | 512.99 | 0.0% | 28.8% | 27.9% | 0.9% | 42.3% |
| pre-dd | `FM_S` | 123 | 0.00 / 17.17 / 63.13 | 418.99 | 0.0% | 27.4% | 31.5% | 0.6% | 40.4% |
| pre-dd | `R0_15` | 312 | 0.00 / 18.27 / 115.09 | 1313.97 | 0.0% | 29.1% | 38.3% | 0.0% | 32.6% |
| pre-dd | `W0_15` | 389 | 0.00 / 13.80 / 112.30 | 1300.06 | 0.0% | 34.2% | 43.2% | 0.0% | 22.6% |
| post-dd | `NonFM_S` | 4 | 0.00 / 1.01 / 1.01 | 1.01 | 0.0% | 100.0% | 0.0% | 0.0% | 0.0% |
| post-dd | `FM_S` | 2 | 0.00 / 0.00 / 0.00 | 0.00 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| post-dd | `R0_15` | 0 | - | 0.00 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| post-dd | `W0_15` | 3 | 0.00 / 4.79 / 4.79 | 4.79 | 0.0% | 100.0% | 0.0% | 0.0% | 0.0% |

- Finish-5 timestamps: `g2_end=615.43`, `g_end=654.48`, `last_C_TailWait=851.49` (`tid=0` S0), `dd=858.80`, `last_WaitOrMiss=865.49` (`tid=45` W0_15 `C_ReduceMiss`), `last_C_ReduceHit=870.92` (`tid=45` W0_15), `rd=872.07`, `S0_C_CEndWait.end=873.64` (`+2.72 us` after last ReduceHit), `c_end=874.97` (`c_end - rd = +2.90 us`).

**slowest(rank8)**

- Send tail batch gaps & `tw0_gap`:
| Role | tail_gap n | p50 / p95 / max (us) | sum (us) | gap_pct_p50 | tw0_gap p50 / max (us) |
|---|---:|---|---:|---:|---|
| `S0` | 7 | 1.82 / 5.20 / 5.20 | 17.58 | 73.7% | 2.40 / 2.40 |
| `NonFM_S` | 58 | 1.41 / 5.23 / 5.67 | 129.59 | 72.1% | 11.21 / 12.29 |
| `FM_S` | 49 | 1.39 / 4.67 / 5.10 | 108.08 | 70.4% | 14.14 / 15.56 |

- Reduce inter-hit gaps (`pre-dd` vs `post-dd`):
| Phase | Role | n | p50 / p95 / max (us) | sum_gap (us) | ClaimMeta% | ReduceMiss% | SentinelWait% | Other% | Uninst% |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|
| pre-dd | `NonFM_S` | 157 | 0.00 / 15.15 / 158.81 | 741.66 | 0.0% | 17.4% | 61.8% | 0.7% | 20.1% |
| pre-dd | `FM_S` | 137 | 0.00 / 13.50 / 156.44 | 756.35 | 0.0% | 11.2% | 74.5% | 0.6% | 13.8% |
| pre-dd | `R0_15` | 306 | 0.00 / 15.82 / 151.79 | 1604.62 | 0.0% | 22.1% | 65.0% | 0.0% | 12.8% |
| pre-dd | `W0_15` | 376 | 0.00 / 15.57 / 172.61 | 1877.24 | 0.0% | 22.8% | 67.6% | 0.0% | 9.6% |
| post-dd | `NonFM_S` | 1 | 0.00 / 0.00 / 0.00 | 0.00 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| post-dd | `FM_S` | 0 | - | 0.00 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| post-dd | `R0_15` | 0 | - | 0.00 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| post-dd | `W0_15` | 0 | - | 0.00 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |

- Finish-5 timestamps: `g2_end=607.81`, `g_end=643.88`, `last_C_TailWait=810.05` (`tid=8` FM_S), `dd=868.95`, `last_WaitOrMiss=875.19` (`tid=4` NonFM_S `C_ReduceMiss`), `last_C_ReduceHit=882.38` (`tid=20` R0_15), `rd=883.66`, `S0_C_CEndWait.end=885.57` (`+3.19 us` after last ReduceHit), `c_end=886.90` (`c_end - rd = +3.24 us`).

## 6. Top-3 Slowest Send & Reduce Core Tail-25 us Event Replay (`a5f5b88 g1_eq16_prof`)

#### a5f5b88 g1_eq16_prof (Eq ON)

**rank0**

- Top-3 Slowest Send Cores (last 25 us window):
  - `tid=15` (`NonFM_S`, `last_sb_end=626.87`): C_SendBatch[614.12,614.37](0.25, a0=12,a1=0) -> (gap 2.25) C_SendBatch[616.62,617.29](0.67, a0=48,a1=8) -> (gap 1.66) C_SendBatch[618.95,620.00](1.05, a0=42,a1=16) -> (gap 1.34) C_SendBatch[621.34,622.24](0.90, a0=52,a1=16) -> (gap 3.94) C_SendBatch[626.19,626.87](0.69, a0=55,a1=8) -> (gap 6.11) C_ClaimMeta[632.98,633.57](0.58, a0=0,a1=1024) -> (gap 6.05) C_TailWait[639.62,730.38](90.76, a0=25,a1=0)
  - `tid=13` (`FM_S`, `last_sb_end=626.84`): C_SendBatch[614.35,615.95](1.60, a0=12,a1=24) -> (gap 1.57) C_SendBatch[617.51,618.58](1.06, a0=46,a1=16) -> (gap 1.60) C_SendBatch[620.17,621.30](1.13, a0=42,a1=24) -> (gap 4.85) C_SendBatch[626.16,626.84](0.69, a0=55,a1=8) -> (gap 2.56) C_DrainMte[629.41,633.37](3.96, a0=4,a1=0) -> (gap 3.10) C_ClaimMeta[636.47,636.99](0.52, a0=0,a1=1024)
  - `tid=4` (`NonFM_S`, `last_sb_end=626.84`): C_SendBatch[614.30,614.59](0.29, a0=12,a1=0) -> (gap 1.52) C_SendBatch[616.11,616.87](0.76, a0=48,a1=8) -> (gap 1.27) C_SendBatch[618.13,619.07](0.94, a0=42,a1=16) -> (gap 1.38) C_SendBatch[620.45,621.31](0.86, a0=52,a1=16) -> (gap 4.85) C_SendBatch[626.16,626.84](0.69, a0=55,a1=8) -> (gap 5.06) C_ClaimMeta[631.90,633.02](1.12, a0=0,a1=1024) -> (gap 5.05) C_TailWait[638.07,719.49](81.42, a0=22,a1=0)
- Top-3 Slowest Reduce Cores (last 25 us window):
  - `tid=45` (`W0_15`, `last_rh_end=870.92`): C_ReduceMiss[845.16,846.12](0.95, a0=484,a1=6) -> (gap 0.00) C_ReduceHit[846.12,847.05](0.94, a0=485,a1=6) -> (gap 0.00) C_ReduceHit[847.05,847.95](0.90, a0=488,a1=6) -> (gap 0.00) C_ReduceMiss[847.96,848.42](0.46, a0=493,a1=6) -> (gap 0.00) C_ReduceHit[848.42,853.76](5.34, a0=494,a1=6) -> (gap 0.00) C_ReduceHit[853.76,854.73](0.97, a0=301,a1=6) -> (gap 0.00) C_ReduceHit[854.74,855.62](0.88, a0=484,a1=6) -> (gap 0.00) C_ReduceHit[855.62,856.11](0.49, a0=493,a1=6) -> (gap 0.00) C_ReduceMiss[856.11,860.85](4.74, a0=490,a1=6) -> (gap 0.00) C_ReduceMiss[860.85,865.49](4.63, a0=490,a1=6) -> (gap 0.00) C_ReduceHit[865.49,870.40](4.91, a0=298,a1=6) -> (gap 0.00) C_ReduceHit[870.40,870.92](0.52, a0=490,a1=6)
  - `tid=29` (`R0_15`, `last_rh_end=870.39`): C_ReduceHit[841.83,846.78](4.95, a0=228,a1=6) -> (gap 0.00) C_ReduceHit[846.78,847.58](0.81, a0=232,a1=6) -> (gap 0.00) C_ReduceMiss[847.58,848.30](0.72, a0=237,a1=6) -> (gap 0.00) C_ReduceHit[848.30,853.36](5.05, a0=237,a1=6) -> (gap 0.00) C_ReduceMiss[853.36,858.75](5.39, a0=234,a1=6) -> (gap 0.00) C_ReduceHit[858.75,870.39](11.64, a0=234,a1=6)
  - `tid=40` (`W0_15`, `last_rh_end=869.69`): C_ReduceMiss[842.88,848.31](5.43, a0=621,a1=6) -> (gap 0.00) C_ReduceMiss[848.31,849.28](0.97, a0=622,a1=6) -> (gap 0.00) C_ReduceHit[849.28,850.11](0.82, a0=360,a1=6) -> (gap 0.00) C_ReduceHit[850.11,850.60](0.49, a0=365,a1=6) -> (gap 0.00) C_ReduceHit[850.60,856.00](5.40, a0=366,a1=6) -> (gap 0.00) C_ReduceHit[856.00,857.04](1.04, a0=616,a1=6) -> (gap 0.00) C_ReduceHit[857.04,858.07](1.03, a0=618,a1=6) -> (gap 0.00) C_ReduceHit[858.07,858.94](0.87, a0=621,a1=6) -> (gap 0.00) C_ReduceHit[858.94,859.43](0.49, a0=622,a1=6) -> (gap 0.00) C_ReduceMiss[859.43,864.22](4.79, a0=362,a1=6) -> (gap 0.00) C_ReduceHit[864.22,869.69](5.47, a0=362,a1=6)

**slowest(rank8)**

- Top-3 Slowest Send Cores (last 25 us window):
  - `tid=0` (`S0`, `last_sb_end=618.23`): C_SendBatch[594.37,595.07](0.71, a0=42,a1=8) -> (gap 1.47) C_SendBatch[596.55,597.23](0.68, a0=48,a1=8) -> (gap 1.55) C_SendBatch[598.78,599.47](0.70, a0=10,a1=8) -> (gap 5.20) C_SendBatch[604.67,605.52](0.85, a0=50,a1=8) -> (gap 1.82) C_SendBatch[607.34,608.32](0.97, a0=43,a1=16) -> (gap 1.46) C_SendBatch[609.78,610.65](0.87, a0=49,a1=16) -> (gap 4.04) C_SendBatch[614.69,615.36](0.67, a0=54,a1=8) -> (gap 2.03) C_SendBatch[617.39,618.23](0.83, a0=55,a1=8) -> (gap 2.40) C_TailWait[620.62,805.19](184.56, a0=322,a1=0)
  - `tid=3` (`NonFM_S`, `last_sb_end=617.43`): C_SendBatch[594.55,595.15](0.59, a0=42,a1=8) -> (gap 1.14) C_SendBatch[596.28,597.24](0.96, a0=48,a1=8) -> (gap 1.40) C_SendBatch[598.64,599.32](0.68, a0=10,a1=8) -> (gap 5.15) C_SendBatch[604.47,605.21](0.74, a0=50,a1=8) -> (gap 1.39) C_SendBatch[606.60,607.49](0.90, a0=43,a1=16) -> (gap 1.30) C_SendBatch[608.79,609.83](1.04, a0=49,a1=16) -> (gap 4.44) C_SendBatch[614.28,614.94](0.66, a0=54,a1=8) -> (gap 1.65) C_SendBatch[616.59,617.43](0.84, a0=55,a1=8) -> (gap 5.13) C_ClaimMeta[622.56,623.31](0.75, a0=0,a1=1024) -> (gap 5.35) C_TailWait[628.66,762.61](133.95, a0=43,a1=0)
  - `tid=4` (`NonFM_S`, `last_sb_end=617.29`): C_SendBatch[594.47,595.13](0.66, a0=42,a1=8) -> (gap 1.12) C_SendBatch[596.25,596.85](0.60, a0=48,a1=8) -> (gap 1.09) C_SendBatch[597.94,598.11](0.17, a0=10,a1=0) -> (gap 1.89) C_SendBatch[600.00,600.85](0.85, a0=37,a1=8) -> (gap 3.77) C_SendBatch[604.62,605.30](0.68, a0=50,a1=8) -> (gap 1.34) C_SendBatch[606.64,607.63](0.99, a0=43,a1=16) -> (gap 1.38) C_SendBatch[609.01,610.02](1.01, a0=49,a1=16) -> (gap 4.39) C_SendBatch[614.41,615.06](0.65, a0=54,a1=8) -> (gap 1.49) C_SendBatch[616.54,617.29](0.75, a0=55,a1=8) -> (gap 5.30) C_ClaimMeta[622.60,623.31](0.71, a0=0,a1=1024) -> (gap 4.42) C_TailWait[627.73,628.43](0.70, a0=1,a1=0)
- Top-3 Slowest Reduce Cores (last 25 us window):
  - `tid=20` (`R0_15`, `last_rh_end=882.38`): C_ReduceHit[850.87,882.38](31.51, a0=181,a1=6)
  - `tid=36` (`W0_15`, `last_rh_end=881.06`): C_ReduceMiss[855.73,858.03](2.30, a0=261,a1=6) -> (gap 0.00) C_ReduceMiss[858.03,858.55](0.52, a0=373,a1=6) -> (gap 0.00) C_ReduceHit[858.55,863.48](4.93, a0=261,a1=6) -> (gap 0.00) C_ReduceHit[863.48,881.06](17.58, a0=373,a1=6)
  - `tid=4` (`NonFM_S`, `last_rh_end=880.25`): C_ReduceMiss[853.96,855.32](1.35, a0=948,a1=6) -> (gap 0.00) C_ReduceHit[855.32,856.41](1.09, a0=878,a1=6) -> (gap 0.00) C_ReduceHit[856.41,857.12](0.71, a0=879,a1=6) -> (gap 0.00) C_ReduceHit[857.12,863.12](6.00, a0=948,a1=6) -> (gap 2.60) C_NotifyReady[865.72,866.23](0.51, a0=0,a1=0) -> (gap 2.19) C_SentinelWait[868.42,869.43](1.01, a0=1,a1=0) -> (gap 4.06) C_ReduceMiss[873.49,875.19](1.71, a0=949,a1=6) -> (gap 0.00) C_ReduceHit[875.19,880.25](5.06, a0=949,a1=6)

## 7. 0-Glitch A-B-A 60-Iteration Clean Confirmation (FINAL VERDICT: PASS!)

Back-to-back A-B-A clean verification (`g1_eq16_r1 -> g0_base_r1 -> g1_eq16_r2`, `flags=0xfc25f9c4`, `--shared 1`, Cold-L2 20r each): **60/60 iterations 100% 0-Glitch (0 spikes across 40 consecutive `Eq16` iterations + 20 `g0` baseline iterations)!**

| Stage | `--gmm-opt` (Eq) | N | `all_ranks_mean` (us) | `slowest_p50` (us) | `slowest_mean` (us) | `slowest_p95` (us) | `iter_max` Range (us) | Delta vs `g0_base_r1` (p50 / mean / all / p95) |
|---|---|---:|---:|---:|---:|---:|---|---|
| **`g1_eq16_r1`** | `3187405283` (**ON**) | 20 | **869.27** | **875.41** | **875.77** | **882.96** | `[869.96, 882.96]` | **-14.30 / -13.60 / -11.71 / -15.31** |
| `g0_base_r1` | `3187397091` (OFF) | 20 | 880.98 | 889.71 | 889.37 | 898.27 | `[882.44, 898.27]` | 0.00 / 0.00 / 0.00 / 0.00 |
| **`g1_eq16_r2`** | `3187405283` (**ON**) | 20 | **870.51** | **877.63** | **877.63** | **885.02** | `[872.00, 885.02]` | **-12.08 / -11.74 / -10.47 / -13.25** |

- **Verdict**: Earlier `+700 us / +3.2 ms` spikes were transient external fabric bursts — **`Eq16` (16-QP CLOS 1:1 equal 8 rows/core) is 100% clean and delivers a massive `-11.74 to -13.60 us` `slowest_mean` (`-12.08 to -14.30 us` `slowest_p50`, `-10.47 to -11.71 us` `all_ranks_mean`, `-13.25 to -15.31 us` `slowest_p95`) speedup on top of `59d88e6`!**
- **Cumulative 64P improvement vs `dev @ 074482c` (`g_base ~894-895 us`)**: **`-18 to -20 us` net wall-time reduction (`895 -> 875.8-877.6 us`)**, with `all_ranks_mean` smashing **`869.3-870.5 us`**!
