# Combine Tail v2 (`b0a0c59`) 64P Ablation & 14-Event Trace Audit

- **Branch / Commit**: `origin/codex/megamoe-pooled-combine-tail-v2 @ b0a0c59b47f60e1ed6972b65bc05cca3b75db8a0`
- **Cluster Topology**: 8-node x 8-NPU (`world=64`), 4-node SuperPod affinity groups (`nnodes=8 x 8`, dual-SuperPod cross-fabric URMA)
- **Workload**: `full5_distributed` (`T=1024, E=384, L=6, P=6, H=5120, I=2304, cold_l2=1, cores=32G+16W+32D+16S+0C, combine_intra=mesh`)
- **Glitch Status**: **100% 0-Glitch** across all 9 runs (7 main ablation/verify stages + 2 extra profile stages `g_bc_prof` & `g_c_prof`)

## 1. 64P Cold-L2 Ablation & Regression Summary (0-Glitch)

| Stage | Shared | Flags (Opt A/B/C) | Verify | Measured | `all_ranks_mean` (us) | `slowest_p50` (us) | `slowest_mean` (us) | `slowest_p95` (us) | `iter_max` Range (us) | Delta vs `g_base` (p50 / mean) |
|---|---:|---|---|---:|---:|---:|---:|---:|---|---|
| `g_base_cold` | 1 | `0x1c25f9c4` (0/0/0) | - | 20 | 881.67 | 894.03 | 893.42 | 899.33 | [886.24, 899.33] | 0.00 / 0.00 |
| `g_b_cold` | 1 | `0x5c25f9c4` (0/1/0) | - | 20 | 882.73 | 896.45 | 896.90 | 907.25 | [891.97, 907.25] | +2.42 / +3.48 |
| `g_c_cold` | 1 | `0x9c25f9c4` (0/0/1) | - | 20 | 882.98 | 891.62 | 891.83 | 900.57 | [886.42, 900.57] | -2.41 / -1.59 |
| `g_bc_cold` | 1 | `0xdc25f9c4` (0/1/1) | - | 20 | 881.88 | 892.51 | 891.50 | 900.63 | [883.18, 900.63] | -1.52 / -1.92 |
| `g_all_cold` | 1 | `0xfc25f9c4` (1/1/1) | 2x64 PASS | 20 | 884.52 | 895.15 | 895.71 | 903.24 | [891.81, 903.24] | +1.12 / +2.29 |
| `g_all_prof` | 1 | `0xfc25f9c4` (1/1/1 (prof)) | - | 8 | 885.10 | 898.53 | 896.32 | 903.05 | [889.86, 903.05] | - |
| `g_bc_prof` | 1 | `0xdc25f9c4` (0/1/1 (prof)) | - | 8 | 883.10 | 892.43 | 892.56 | 898.54 | [888.27, 898.54] | - |
| `g_c_prof` | 1 | `0x9c25f9c4` (0/0/1 (prof)) | - | 8 | 881.29 | 890.55 | 890.28 | 899.67 | [881.27, 899.67] | - |
| `sh0_b_cold` | 0 | `0x5c2599c4` (0/1/0 (sh0)) | 2x64 PASS | 20 | 877.00 | 890.06 | 890.49 | 897.51 | [886.61, 897.51] | - |

> **sh0_b_cold (`--shared 0`, Opt B `0x5c2599c4`)**: 64/64 x 2 epochs bit-exact verify PASS (`max_rel=0.003891`, `max_abs=0.007812`) + 20/20 0-glitch PASS (`890.49 / 890.06 / 877.00 us`). Confirms `GmmPoolHeader::g_done_bitmap` + `g_end` fallback 100% resolved the `cfd70f3` Epoch-4 `code=5` timeout.

## 2. Ep10 Cluster Macro Breakdown (Profiled 64 Ranks)

| Profile | Flags | `wall` p50/max | `g_end` p50 | `c_first` p50 | `dd - g_end` p50/mean | `rd - dd` p50/mean | `c_end - rd` p50/mean | `c_end - g_end` p50/mean |
|---|---|---|---|---|---|---|---|---|
| `b0a0c59 g_all_prof` (A+B+C) | `0xfc25f9c4` | 886.92 / 898.24 | 646.75 | 624.51 | 217.95 / 222.18 | 15.70 / 14.02 | 2.57 / 3.60 | 240.52 / 239.80 |
| `b0a0c59 g_bc_prof` (B+C) | `0xdc25f9c4` | 887.38 / 896.29 | 646.60 | 618.12 | 219.89 / 223.27 | 15.97 / 13.63 | 2.59 / 4.04 | 240.98 / 240.94 |
| `b0a0c59 g_c_prof` (C only) | `0x9c25f9c4` | 890.10 / 898.11 | 646.29 | 619.15 | 215.28 / 219.99 | 20.90 / 18.18 | 2.58 / 3.54 | 243.51 / 241.70 |

## 3. Six-Item Checklist & Root-Cause Verdicts

1. **`C_ClaimMeta` (`S1..S15` early-preload fix)**: **100% FIXED under Opt A (`g_all_prof`)** — both `rank0` and `rank30` show `n=47, n_tids=47, max_per_tid=1, gt1_tids=0, n_post_dd=0` (`a0=0, a1=1024`), `pct_cm=0.0%` across all 4 roles. Without Opt A (`g_bc_prof` / `g_c_prof`), `C_ClaimMeta` stays at `n=112..116, gt1_tids=38..41`.
2. **`C_ReduceMiss` reduction under Opt A**: **-90% to -97.7% verified** — `rank0` dropped `593 (g_bc) / 607 (g_c) -> 14 (g_all)` (`sum 1430 / 1278 -> 26.7 us`, `post_dd=0`); `slowest` dropped `329 (g_bc) / 474 (g_c) -> 39 (g_all)` (`sum 1013 / 1191 -> 62.4 us`).
3. **Root cause of Opt A (`g_all`) regressing `+2.64 / +4.21 us` vs `g_bc` (`895.71` vs `891.50 us`)**: **Smoking gun isolated in `C_ReduceHit`!**
   - With Opt A OFF (`g_bc_prof` & `g_c_prof`): `C_ReduceHit` `mean = 2.50..2.75 us`, `p50 = 1.06..1.08 us`, `p95 = 9.93..10.27 us`, `sum = 2556..2817 us`, `c_first p50 = 618.1..619.2 us`.
   - With Opt A ON (`g_all_prof`): **`C_ReduceHit` `mean = 3.59..3.68 us` (`+1.0 us/hit`), `p95 = 12.25..12.34 us`, `sum = 3681..3767 us` (`+1,000..+1,125 us` total across 1024 hits!)**, and `c_first p50` delayed `+6.4 us` (`618.1 -> 624.5 us`).
   - Top-3 Reduce replay confirms: `g_all` has repeated `9.2..10.4 us` `C_ReduceHit` calls (e.g., `rank0 W3`: `9.74, 9.23, 8.38`; `rank30 S2`: `10.35, 9.68, 9.15`), whereas `g_bc` / `g_c` tail hits are `1.6..1.9 us` (single token) or `5.6..6.8 us` (full DMA). The Opt A 3-point sentinel probe / `zero_probe_stream` fallback + tighter dynamic chunk forces repeated full HBM reloads / extra MTE2 stall inside every `C_ReduceHit`, outweighing the `C_ReduceMiss` savings.
4. **Opt C (`P0-1 / P0-2 / P0-3` + `P2-3`)**: **CLEAN WIN (`-2.41 / -1.59 us` solo `g_c`, `-1.52 / -1.92 us` with B `g_bc`; `g_c_prof` 8r `890.28 / 890.55 us`)**.
   - `S0 tw0_gap` cut from `6.25..6.97 us` (`cfd70f3 g_base`) down to **`2.18..3.97 us`** (`g_c` / `g_bc`) and **`3.66..4.50 us`** (`g_all`).
   - Finish tail `last_C_ReduceHit.end -> S0_C_CEndWait.end` crushed to **`+1.00..+2.63 us`** across all three Opt-C profiles (`ep10 c_end - rd p50 = 2.57..2.59 us`).
   - On `g_bc` & `g_c`, `NonFM/FM tw0_gap` is `11.0..14.3 us` only because `S1..S15` run `C_ClaimMeta` ~9–11 us after last `C_SendBatch` and ~2.7–3.0 us before `C_TailWait`.
5. **Opt B (`--combine-fast-send`) behavior & `g_b` vs `g_bc` vs `g_c` nuance**:
   - `sh0_b_cold` 64/64 x 2 verify PASS + 20/20 0-glitch PASS confirms the `GmmPoolHeader::g_done_bitmap` fix.
   - `C_SendBatch p50` drops `-56%` (`1.85/1.78 us` in `g_c` -> `0.79/0.78 us` in `g_bc`), `sum` drops `-61..-123 us`, `last_send - g2_end` on slowest drops `16.06 -> 12.73 us`, and `rd - dd p50` drops `-4.93 us` (`20.90 -> 15.97 us`).
   - However, Opt B issues ~40% more smaller batches (`n=291..298` vs `201..223`), which on the dual-SuperPod fabric slightly raises `dd - g_end p50/mean` by `+3.3..+4.6 us` (`215.28/219.99 -> 219.89/223.27 us`). As a result, `g_b` alone was `+1.06/+2.42/+3.48 us` vs `g_base`, while `g_bc` (`891.50 us`) and `g_c` (`891.83 us`) tie as the fastest 20r configs (and `g_c_prof` hit `890.28 / 890.55 us` in 8r).
6. **Next high-leverage opportunity spotted in `g_bc` / `g_c` Top-3 Reduce replay**:
   - On slowest tail cores (`g_bc rank0 tid=17`, `rank30 tid=16`; `g_c rank0 tid=23,24`), each late-arriving token loops `C_SentinelWait(1.10 us) -> uninst gap 3.0..3.6 us -> C_ReduceMiss(1.5..1.7 us) -> 0.28 us -> repeat` (burning ~6.2 us per retry!). Keeping Opt A's **full 28 KiB `preload_full_sentinel_meta` (zero `C_ClaimMeta`)** decoupled from the slow 3-point `C_ReduceHit` regression, and trimming the `3.0..3.6 us` uninstrumented retry overhead, is the clearest path to cutting another `3–6 us` off `rd - dd`.

## 4. Full 14-Event Panoramic Tables (All Profiles)

#### b0a0c59 g_all_prof (A+B+C, 0xfc25f9c4)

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

#### b0a0c59 g_bc_prof (B+C, 0xdc25f9c4)

| Event | rank0 n | [min_ts, max_end] | p50 / p95 / max | sum (us) | slowest(rank30) n | [min_ts, max_end] | p50 / p95 / max | sum (us) |
|---|---:|---|---|---:|---:|---|---|---:|
| `C_Init` | 48 | [262.23, 597.56] | 0.48 / 110.40 / 110.75 | 1772.45 | 48 | [259.31, 607.94] | 0.57 / 108.83 / 108.89 | 1750.82 |
| `C_SendBatch` | 291 | [464.01, 619.73] | 0.79 / 5.12 / 6.42 | 375.60 | 298 | [461.02, 626.45] | 0.78 / 5.24 / 6.26 | 366.93 |
| `C_SendShared` | 0 | - | - | 0.00 | 0 | - | - | 0.00 |
| `C_SendScalar` | 0 | - | - | 0.00 | 0 | - | - | 0.00 |
| `C_DrainMte` | 15 | [481.66, 614.40] | 1.85 / 2.70 / 2.86 | 29.71 | 16 | [480.27, 601.68] | 1.92 / 2.63 / 3.31 | 30.45 |
| `C_TailWait` | 27 | [622.33, 835.96] | 1.66 / 136.41 / 213.64 | 1550.90 | 24 | [628.80, 866.25] | 1.59 / 131.02 / 237.45 | 1002.79 |
| `C_NotifyReady` | 16 | [768.48, 859.87] | 0.53 / 0.73 / 1.08 | 9.23 | 16 | [819.00, 871.02] | 0.54 / 0.84 / 0.96 | 9.30 |
| `C_ResetBank` | 16 | [533.47, 556.24] | 20.52 / 21.87 / 22.35 | 323.28 | 16 | [524.63, 547.46] | 20.99 / 22.44 / 22.64 | 333.25 |
| `C_ClaimMeta` | 112 | [554.67, 821.35] | 0.47 / 0.85 / 1.23 | 56.40 | 116 | [546.34, 835.73] | 0.48 / 0.92 / 1.19 | 59.78 |
| `C_PreArrivalWait` | 16 | [565.80, 652.95] | 85.12 / 86.35 / 86.51 | 1130.88 | 16 | [556.32, 659.53] | 99.24 / 102.00 / 102.68 | 1437.82 |
| `C_SentinelWait` | 137 | [279.04, 878.74] | 1.12 / 250.70 / 251.70 | 9386.48 | 157 | [277.10, 887.85] | 14.86 / 244.07 / 244.69 | 8981.61 |
| `C_ReduceHit` | 1024 | [606.06, 883.44] | 1.06 / 10.19 / 13.70 | 2768.65 | 1024 | [626.62, 892.54] | 1.06 / 9.99 / 13.68 | 2556.50 |
| `C_ReduceMiss` | 593 | [736.84, 877.35] | 1.03 / 9.56 / 13.71 | 1430.07 | 329 | [687.13, 886.45] | 1.26 / 10.35 / 13.21 | 1012.74 |
| `C_CEndWait` | 1 | [841.22, 886.06] | 44.84 / 44.84 / 44.84 | 44.84 | 1 | [871.02, 894.91] | 23.90 / 23.90 / 23.90 | 23.90 |

#### b0a0c59 g_c_prof (C only, 0x9c25f9c4)

| Event | rank0 n | [min_ts, max_end] | p50 / p95 / max | sum (us) | slowest(rank31) n | [min_ts, max_end] | p50 / p95 / max | sum (us) |
|---|---:|---|---|---:|---:|---|---|---:|
| `C_Init` | 48 | [261.05, 592.13] | 0.41 / 109.75 / 109.91 | 1761.09 | 48 | [258.43, 593.56] | 0.40 / 110.33 / 110.41 | 1767.88 |
| `C_SendBatch` | 201 | [464.59, 623.25] | 1.85 / 5.52 / 6.39 | 437.15 | 223 | [460.43, 625.91] | 1.78 / 5.91 / 6.60 | 489.84 |
| `C_SendShared` | 0 | - | - | 0.00 | 0 | - | - | 0.00 |
| `C_SendScalar` | 0 | - | - | 0.00 | 0 | - | - | 0.00 |
| `C_DrainMte` | 15 | [487.65, 609.30] | 3.20 / 5.15 / 6.16 | 47.58 | 14 | [484.03, 622.74] | 1.96 / 2.35 / 2.63 | 27.23 |
| `C_TailWait` | 28 | [622.43, 853.61] | 2.04 / 132.55 / 231.18 | 1506.14 | 25 | [624.73, 851.00] | 1.86 / 162.22 / 226.28 | 1383.03 |
| `C_NotifyReady` | 16 | [733.43, 858.12] | 0.61 / 0.98 / 1.70 | 10.96 | 16 | [821.29, 854.10] | 0.60 / 1.08 / 1.34 | 11.00 |
| `C_ResetBank` | 16 | [514.66, 539.47] | 22.60 / 24.13 / 24.81 | 356.94 | 16 | [492.68, 517.18] | 22.13 / 23.83 / 24.22 | 352.00 |
| `C_ClaimMeta` | 116 | [537.50, 821.73] | 0.46 / 0.94 / 1.45 | 59.85 | 116 | [515.27, 840.74] | 0.47 / 0.89 / 1.05 | 57.62 |
| `C_PreArrivalWait` | 16 | [548.61, 649.74] | 98.99 / 100.55 / 101.13 | 1425.69 | 16 | [525.37, 646.15] | 119.48 / 120.09 / 120.50 | 1907.13 |
| `C_SentinelWait` | 153 | [277.59, 878.48] | 1.12 / 233.84 / 234.91 | 8840.49 | 156 | [274.90, 882.90] | 7.38 / 214.60 / 215.31 | 9048.58 |
| `C_ReduceHit` | 1024 | [619.01, 883.39] | 1.08 / 10.27 / 13.88 | 2746.52 | 1024 | [625.66, 894.10] | 1.08 / 9.93 / 13.51 | 2816.78 |
| `C_ReduceMiss` | 607 | [703.42, 877.08] | 1.03 / 9.39 / 13.81 | 1278.25 | 474 | [711.06, 883.38] | 1.04 / 9.43 / 12.97 | 1190.82 |
| `C_CEndWait` | 1 | [855.89, 885.89] | 30.00 / 30.00 / 30.00 | 30.00 | 1 | [854.10, 896.73] | 42.63 / 42.63 / 42.63 | 42.63 |

#### cfd70f3 g_base_prof (0/0/0, 0x1c25f9c4, ref)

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

## 5. Three-Stage Uninstrumented Gap Breakdown & Finish-5 Timestamps

#### b0a0c59 g_all_prof (A+B+C, 0xfc25f9c4)

**rank0**

- Send tail batch gaps & `tw0_gap`:
| Role | tail_gap n | p50 / p95 / max (us) | sum (us) | gap_pct_p50 | tw0_gap p50 / max (us) |
|---|---:|---|---:|---:|---|
| `S0` | 7 | 1.79 / 6.63 / 6.63 | 18.36 | 77.6% | 3.66 / 3.66 |
| `NonFM_S` | 59 | 1.53 / 6.55 / 6.84 | 148.65 | 76.7% | 12.07 / 13.28 |
| `FM_S` | 50 | 1.65 / 6.46 / 6.52 | 123.16 | 73.5% | 13.66 / 14.83 |

- Reduce inter-hit gaps (`pre-dd` vs `post-dd`):
| Phase | Role | n | p50 / p95 / max (us) | sum_gap (us) | ClaimMeta% | ReduceMiss% | SentinelWait% | Other% | Uninst% |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|
| pre-dd | `NonFM_S` | 133 | 0.00 / 3.03 / 95.48 | 168.51 | 0.0% | 4.1% | 51.4% | 2.1% | 42.4% |
| pre-dd | `FM_S` | 125 | 0.00 / 20.47 / 103.09 | 503.81 | 0.0% | 0.0% | 51.4% | 0.8% | 47.8% |
| pre-dd | `R0_15` | 327 | 0.00 / 17.18 / 110.30 | 824.16 | 0.0% | 1.6% | 52.0% | 0.0% | 46.5% |
| pre-dd | `W0_15` | 381 | 0.00 / 12.75 / 156.65 | 1066.91 | 0.0% | 0.6% | 66.0% | 0.0% | 33.3% |
| post-dd | `NonFM_S` | 3 | 0.00 / 0.00 / 0.00 | 0.00 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| post-dd | `FM_S` | 4 | 0.00 / 0.00 / 0.00 | 0.00 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| post-dd | `R0_15` | 1 | 0.00 / 0.00 / 0.00 | 0.00 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| post-dd | `W0_15` | 3 | 0.00 / 0.00 / 0.00 | 0.00 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |

- Finish-5 timestamps: `g2_end=610.91`, `g_end=647.41`, `last_C_TailWait=853.25` (`tid=0` S0), `dd=862.22`, `last_WaitOrMiss=860.58` (`tid=36` W0_15 `C_ReduceMiss`), `last_C_ReduceHit=874.56` (`tid=35` W0_15), `rd=875.75`, `S0_C_CEndWait.end=876.82` (`+ 2.26 us` after last ReduceHit), `c_end=878.20` (`c_end - rd = +2.45 us`).

**slowest(rank30)**

- Send tail batch gaps & `tw0_gap`:
| Role | tail_gap n | p50 / p95 / max (us) | sum (us) | gap_pct_p50 | tw0_gap p50 / max (us) |
|---|---:|---|---:|---:|---|
| `S0` | 4 | 2.73 / 14.31 / 14.31 | 19.92 | 83.2% | 4.50 / 4.50 |
| `NonFM_S` | 31 | 1.78 / 15.79 / 16.08 | 155.40 | 84.5% | 16.15 / 16.87 |
| `FM_S` | 24 | 2.81 / 15.15 / 15.37 | 145.19 | 82.8% | 14.70 / 15.53 |

- Reduce inter-hit gaps (`pre-dd` vs `post-dd`):
| Phase | Role | n | p50 / p95 / max (us) | sum_gap (us) | ClaimMeta% | ReduceMiss% | SentinelWait% | Other% | Uninst% |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|
| pre-dd | `NonFM_S` | 132 | 0.00 / 18.91 / 134.13 | 530.12 | 0.0% | 1.7% | 63.9% | 0.8% | 33.6% |
| pre-dd | `FM_S` | 110 | 0.00 / 38.78 / 129.89 | 570.93 | 0.0% | 0.0% | 64.5% | 0.9% | 34.6% |
| pre-dd | `R0_15` | 254 | 0.00 / 26.85 / 192.70 | 1447.37 | 0.0% | 0.2% | 77.9% | 0.0% | 22.0% |
| pre-dd | `W0_15` | 343 | 0.00 / 18.96 / 164.61 | 1718.81 | 0.0% | 1.2% | 77.8% | 0.0% | 21.0% |
| post-dd | `NonFM_S` | 28 | 0.00 / 0.00 / 0.00 | 0.00 | 0.0% | 0.0% | 0.0% | 0.0% | 100.0% |
| post-dd | `FM_S` | 23 | 0.00 / 15.90 / 20.33 | 36.23 | 0.0% | 0.0% | 23.8% | 0.0% | 76.2% |
| post-dd | `R0_15` | 38 | 0.00 / 3.55 / 15.28 | 31.93 | 0.0% | 25.6% | 6.3% | 0.0% | 68.1% |
| post-dd | `W0_15` | 49 | 0.00 / 6.70 / 15.14 | 45.67 | 0.0% | 47.8% | 4.4% | 0.0% | 47.8% |

- Finish-5 timestamps: `g2_end=608.10`, `g_end=645.46`, `last_C_TailWait=851.38` (`tid=0` S0), `dd=856.13`, `last_WaitOrMiss=878.85` (`tid=44` W0_15 `C_ReduceMiss`), `last_C_ReduceHit=894.58` (`tid=2` NonFM_S), `rd=895.86`, `S0_C_CEndWait.end=896.86` (`+ 2.28 us` after last ReduceHit), `c_end=898.24` (`c_end - rd = +2.38 us`).

#### b0a0c59 g_bc_prof (B+C, 0xdc25f9c4)

**rank0**

- Send tail batch gaps & `tw0_gap`:
| Role | tail_gap n | p50 / p95 / max (us) | sum (us) | gap_pct_p50 | tw0_gap p50 / max (us) |
|---|---:|---|---:|---:|---|
| `S0` | 4 | 2.61 / 4.79 / 4.79 | 9.81 | 69.1% | 3.97 / 3.97 |
| `NonFM_S` | 40 | 1.74 / 3.94 / 4.32 | 78.76 | 66.2% | 12.27 / 13.20 |
| `FM_S` | 27 | 1.79 / 4.86 / 5.81 | 65.93 | 64.5% | 13.67 / 14.48 |

- Reduce inter-hit gaps (`pre-dd` vs `post-dd`):
| Phase | Role | n | p50 / p95 / max (us) | sum_gap (us) | ClaimMeta% | ReduceMiss% | SentinelWait% | Other% | Uninst% |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|
| pre-dd | `NonFM_S` | 132 | 0.00 / 16.19 / 107.81 | 450.77 | 0.6% | 25.8% | 23.1% | 0.7% | 49.7% |
| pre-dd | `FM_S` | 109 | 0.00 / 21.64 / 145.18 | 661.71 | 0.5% | 15.9% | 46.0% | 0.6% | 37.0% |
| pre-dd | `R0_15` | 324 | 0.00 / 14.98 / 135.18 | 1281.50 | 0.3% | 43.4% | 31.4% | 0.0% | 24.8% |
| pre-dd | `W0_15` | 357 | 0.00 / 14.49 / 138.99 | 1345.22 | 0.1% | 36.6% | 42.7% | 0.0% | 20.6% |
| post-dd | `NonFM_S` | 12 | 0.00 / 11.52 / 11.92 | 31.47 | 0.0% | 65.1% | 7.0% | 0.0% | 28.0% |
| post-dd | `FM_S` | 4 | 0.00 / 0.39 / 0.39 | 0.39 | 0.0% | 100.0% | 0.0% | 0.0% | 0.0% |
| post-dd | `R0_15` | 12 | 0.00 / 10.34 / 10.83 | 37.85 | 0.0% | 62.5% | 8.8% | 0.0% | 28.8% |
| post-dd | `W0_15` | 27 | 0.00 / 11.13 / 17.04 | 65.42 | 0.0% | 62.2% | 8.5% | 0.0% | 29.3% |

- Finish-5 timestamps: `g2_end=606.10`, `g_end=646.93`, `last_C_TailWait=835.96` (`tid=0` S0), `dd=859.36`, `last_WaitOrMiss=878.74` (`tid=17` R0_15 `C_SentinelWait`), `last_C_ReduceHit=883.44` (`tid=17` R0_15), `rd=884.62`, `S0_C_CEndWait.end=886.06` (`+ 2.62 us` after last ReduceHit), `c_end=887.44` (`c_end - rd = +2.82 us`).

**slowest(rank30)**

- Send tail batch gaps & `tw0_gap`:
| Role | tail_gap n | p50 / p95 / max (us) | sum (us) | gap_pct_p50 | tw0_gap p50 / max (us) |
|---|---:|---|---:|---:|---|
| `S0` | 4 | 4.72 / 13.09 / 13.09 | 21.06 | 83.5% | 2.35 / 2.35 |
| `NonFM_S` | 32 | 3.45 / 13.53 / 13.82 | 162.72 | 84.0% | 13.55 / 15.78 |
| `FM_S` | 28 | 3.67 / 13.81 / 13.94 | 145.48 | 84.4% | 14.28 / 15.15 |

- Reduce inter-hit gaps (`pre-dd` vs `post-dd`):
| Phase | Role | n | p50 / p95 / max (us) | sum_gap (us) | ClaimMeta% | ReduceMiss% | SentinelWait% | Other% | Uninst% |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|
| pre-dd | `NonFM_S` | 154 | 0.00 / 25.35 / 122.98 | 853.39 | 0.4% | 22.9% | 41.8% | 0.4% | 34.5% |
| pre-dd | `FM_S` | 109 | 0.00 / 25.62 / 147.51 | 929.10 | 0.2% | 15.4% | 55.1% | 0.5% | 28.8% |
| pre-dd | `R0_15` | 317 | 0.00 / 29.19 / 123.25 | 1938.95 | 0.4% | 15.7% | 54.4% | 0.0% | 29.5% |
| pre-dd | `W0_15` | 390 | 0.00 / 25.86 / 134.67 | 2182.59 | 0.1% | 15.9% | 63.1% | 0.0% | 20.9% |
| post-dd | `NonFM_S` | 2 | 0.00 / 0.00 / 0.00 | 0.00 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| post-dd | `FM_S` | 0 | - | 0.00 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| post-dd | `R0_15` | 3 | 0.00 / 0.31 / 0.31 | 0.31 | 0.0% | 100.0% | 0.0% | 0.0% | 0.0% |
| post-dd | `W0_15` | 2 | 0.00 / 0.00 / 0.00 | 0.00 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |

- Finish-5 timestamps: `g2_end=613.72`, `g_end=650.83`, `last_C_TailWait=866.25` (`tid=0` S0), `dd=870.18`, `last_WaitOrMiss=887.85` (`tid=16` R0_15 `C_SentinelWait`), `last_C_ReduceHit=892.54` (`tid=16` R0_15), `rd=893.83`, `S0_C_CEndWait.end=894.91` (`+ 2.37 us` after last ReduceHit), `c_end=896.29` (`c_end - rd = +2.46 us`).

#### b0a0c59 g_c_prof (C only, 0x9c25f9c4)

**rank0**

- Send tail batch gaps & `tw0_gap`:
| Role | tail_gap n | p50 / p95 / max (us) | sum (us) | gap_pct_p50 | tw0_gap p50 / max (us) |
|---|---:|---|---:|---:|---|
| `S0` | 5 | 1.94 / 3.48 / 3.48 | 10.85 | 55.5% | 3.19 / 3.19 |
| `NonFM_S` | 29 | 2.62 / 9.08 / 9.17 | 113.73 | 66.0% | 12.85 / 13.36 |
| `FM_S` | 24 | 2.37 / 11.25 / 11.58 | 101.15 | 65.6% | 11.03 / 12.11 |

- Reduce inter-hit gaps (`pre-dd` vs `post-dd`):
| Phase | Role | n | p50 / p95 / max (us) | sum_gap (us) | ClaimMeta% | ReduceMiss% | SentinelWait% | Other% | Uninst% |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|
| pre-dd | `NonFM_S` | 143 | 0.00 / 20.76 / 130.67 | 527.58 | 0.4% | 23.4% | 23.2% | 0.8% | 52.1% |
| pre-dd | `FM_S` | 137 | 0.00 / 22.02 / 61.09 | 505.64 | 1.1% | 30.5% | 16.0% | 0.7% | 51.7% |
| pre-dd | `R0_15` | 303 | 0.00 / 16.68 / 129.99 | 1297.95 | 0.4% | 32.7% | 36.5% | 0.0% | 30.4% |
| pre-dd | `W0_15` | 385 | 0.00 / 12.46 / 142.18 | 1393.38 | 0.1% | 29.5% | 49.7% | 0.0% | 20.6% |
| post-dd | `NonFM_S` | 5 | 0.00 / 0.00 / 0.00 | 0.00 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| post-dd | `FM_S` | 0 | - | 0.00 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| post-dd | `R0_15` | 1 | 10.83 / 10.83 / 10.83 | 10.83 | 0.0% | 54.5% | 10.0% | 0.0% | 35.5% |
| post-dd | `W0_15` | 3 | 0.00 / 0.30 / 0.30 | 0.30 | 0.0% | 100.0% | 0.0% | 0.0% | 0.0% |

- Finish-5 timestamps: `g2_end=609.82`, `g_end=646.78`, `last_C_TailWait=853.61` (`tid=0` S0), `dd=857.51`, `last_WaitOrMiss=878.48` (`tid=23` R0_15 `C_SentinelWait`), `last_C_ReduceHit=883.39` (`tid=23` R0_15), `rd=884.74`, `S0_C_CEndWait.end=885.89` (`+ 2.50 us` after last ReduceHit), `c_end=887.28` (`c_end - rd = +2.54 us`).

**slowest(rank31)**

- Send tail batch gaps & `tw0_gap`:
| Role | tail_gap n | p50 / p95 / max (us) | sum (us) | gap_pct_p50 | tw0_gap p50 / max (us) |
|---|---:|---|---:|---:|---|
| `S0` | 2 | 2.31 / 10.91 / 10.91 | 13.22 | 68.4% | 2.18 / 2.18 |
| `NonFM_S` | 32 | 2.30 / 8.40 / 8.94 | 110.21 | 64.8% | 10.78 / 11.58 |
| `FM_S` | 27 | 2.30 / 9.86 / 10.09 | 98.20 | 63.8% | 11.77 / 12.86 |

- Reduce inter-hit gaps (`pre-dd` vs `post-dd`):
| Phase | Role | n | p50 / p95 / max (us) | sum_gap (us) | ClaimMeta% | ReduceMiss% | SentinelWait% | Other% | Uninst% |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|
| pre-dd | `NonFM_S` | 106 | 0.00 / 40.59 / 119.01 | 807.41 | 0.2% | 19.6% | 55.3% | 0.7% | 24.2% |
| pre-dd | `FM_S` | 110 | 0.00 / 19.13 / 113.80 | 553.03 | 0.9% | 18.8% | 33.7% | 0.8% | 45.8% |
| pre-dd | `R0_15` | 255 | 0.00 / 13.57 / 89.09 | 969.35 | 0.6% | 28.6% | 35.2% | 0.0% | 35.6% |
| pre-dd | `W0_15` | 322 | 0.00 / 19.28 / 120.45 | 1491.40 | 0.1% | 17.1% | 60.9% | 0.0% | 21.9% |
| post-dd | `NonFM_S` | 38 | 0.00 / 15.38 / 25.81 | 122.03 | 0.0% | 50.7% | 10.0% | 0.0% | 39.3% |
| post-dd | `FM_S` | 23 | 0.00 / 22.35 / 24.47 | 98.76 | 0.0% | 58.7% | 7.9% | 0.0% | 33.4% |
| post-dd | `R0_15` | 53 | 0.00 / 21.02 / 26.96 | 168.76 | 0.0% | 52.7% | 10.5% | 0.0% | 36.9% |
| post-dd | `W0_15` | 70 | 0.00 / 17.21 / 22.76 | 223.93 | 0.0% | 64.6% | 7.9% | 0.0% | 27.5% |

- Finish-5 timestamps: `g2_end=609.85`, `g_end=646.50`, `last_C_TailWait=851.00` (`tid=0` S0), `dd=853.03`, `last_WaitOrMiss=883.38` (`tid=3` NonFM_S `C_ReduceMiss`), `last_C_ReduceHit=894.10` (`tid=13` FM_S), `rd=895.52`, `S0_C_CEndWait.end=896.73` (`+ 2.63 us` after last ReduceHit), `c_end=898.11` (`c_end - rd = +2.59 us`).

#### cfd70f3 g_base_prof (0/0/0, 0x1c25f9c4, ref)

**rank0**

- Send tail batch gaps & `tw0_gap`:
| Role | tail_gap n | p50 / p95 / max (us) | sum (us) | gap_pct_p50 | tw0_gap p50 / max (us) |
|---|---:|---|---:|---:|---|
| `S0` | 3 | 3.70 / 9.33 / 9.33 | 15.70 | 68.3% | 6.97 / 6.97 |
| `NonFM_S` | 25 | 2.56 / 10.61 / 10.71 | 103.00 | 68.8% | 5.32 / 6.46 |
| `FM_S` | 25 | 2.55 / 8.79 / 8.89 | 91.28 | 64.7% | 5.65 / 6.37 |

- Reduce inter-hit gaps (`pre-dd` vs `post-dd`):
| Phase | Role | n | p50 / p95 / max (us) | sum_gap (us) | ClaimMeta% | ReduceMiss% | SentinelWait% | Other% | Uninst% |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|
| pre-dd | `NonFM_S` | 146 | 0.00 / 15.50 / 108.49 | 579.18 | 0.7% | 38.9% | 30.2% | 0.7% | 29.5% |
| pre-dd | `FM_S` | 132 | 0.00 / 21.03 / 95.46 | 567.52 | 0.8% | 30.2% | 15.7% | 0.6% | 52.7% |
| pre-dd | `R0_15` | 300 | 0.00 / 19.53 / 133.28 | 1386.07 | 0.5% | 30.6% | 41.7% | 0.0% | 27.2% |
| pre-dd | `W0_15` | 385 | 0.00 / 13.96 / 137.95 | 1398.27 | 0.2% | 38.9% | 39.5% | 0.0% | 21.4% |
| post-dd | `NonFM_S` | 2 | 0.00 / 0.33 / 0.33 | 0.33 | 0.0% | 100.0% | 0.0% | 0.0% | 0.0% |
| post-dd | `FM_S` | 1 | 0.00 / 0.00 / 0.00 | 0.00 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| post-dd | `R0_15` | 0 | - | 0.00 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| post-dd | `W0_15` | 11 | 0.00 / 9.47 / 9.47 | 9.87 | 0.0% | 52.0% | 11.2% | 0.0% | 36.8% |

- Finish-5 timestamps: `g2_end=604.93`, `g_end=641.67`, `last_C_TailWait=851.84` (`tid=0` S0), `dd=862.43`, `last_WaitOrMiss=879.63` (`tid=46` W0_15 `C_ReduceMiss`), `last_C_ReduceHit=884.92` (`tid=46` W0_15), `rd=886.10`, `S0_C_CEndWait.end=887.22` (`+ 2.30 us` after last ReduceHit), `c_end=888.67` (`c_end - rd = +2.57 us`).

**slowest(rank29)**

- Send tail batch gaps & `tw0_gap`:
| Role | tail_gap n | p50 / p95 / max (us) | sum (us) | gap_pct_p50 | tw0_gap p50 / max (us) |
|---|---:|---|---:|---:|---|
| `S0` | 3 | 3.83 / 9.21 / 9.21 | 16.77 | 69.0% | 6.25 / 6.25 |
| `NonFM_S` | 24 | 3.21 / 12.86 / 13.21 | 138.20 | 73.2% | 5.70 / 7.05 |
| `FM_S` | 21 | 2.85 / 13.61 / 13.67 | 127.61 | 71.1% | 6.07 / 7.84 |

- Reduce inter-hit gaps (`pre-dd` vs `post-dd`):
| Phase | Role | n | p50 / p95 / max (us) | sum_gap (us) | ClaimMeta% | ReduceMiss% | SentinelWait% | Other% | Uninst% |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|
| pre-dd | `NonFM_S` | 140 | 0.00 / 21.99 / 161.33 | 892.81 | 0.2% | 15.8% | 53.8% | 0.5% | 29.7% |
| pre-dd | `FM_S` | 121 | 0.00 / 20.66 / 164.41 | 760.63 | 0.4% | 15.5% | 47.4% | 0.6% | 36.1% |
| pre-dd | `R0_15` | 312 | 0.00 / 23.46 / 186.31 | 2196.09 | 0.3% | 17.6% | 61.0% | 0.0% | 21.1% |
| pre-dd | `W0_15` | 404 | 0.00 / 18.26 / 174.95 | 2246.08 | 0.2% | 17.4% | 62.3% | 0.0% | 20.1% |
| post-dd | `NonFM_S` | 0 | - | 0.00 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| post-dd | `FM_S` | 0 | - | 0.00 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| post-dd | `R0_15` | 0 | - | 0.00 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| post-dd | `W0_15` | 0 | - | 0.00 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |

- Finish-5 timestamps: `g2_end=604.89`, `g_end=642.05`, `last_C_TailWait=885.38` (`tid=0` S0), `dd=891.82`, `last_WaitOrMiss=885.32` (`tid=31` R0_15 `C_ReduceMiss`), `last_C_ReduceHit=891.01` (`tid=31` R0_15), `rd=892.56`, `S0_C_CEndWait.end=902.36` (`+ 11.35 us` after last ReduceHit), `c_end=903.82` (`c_end - rd = +11.26 us`).

## 6. Top-3 Slowest Send & Reduce Core Tail-25 us Event Replay

#### b0a0c59 g_all_prof (A+B+C, 0xfc25f9c4)

**rank0**

- Top-3 Slowest Send Cores (last 25 us window):
  - `tid=13` (`FM_S`, `last_sb_end=620.46`): C_SendBatch[596.91,598.51](1.60, a0=12,a1=23) -> (gap 1.46) C_SendBatch[599.97,600.60](0.62, a0=48,a1=6) -> (gap 2.89) C_SendBatch[603.49,604.14](0.65, a0=33,a1=7) -> (gap 1.79) C_SendBatch[605.93,606.52](0.58, a0=41,a1=6) -> (gap 1.31) C_SendBatch[607.83,608.52](0.69, a0=44,a1=7) -> (gap 6.50) C_SendBatch[615.02,615.68](0.67, a0=47,a1=7) -> (gap 1.65) C_SendBatch[617.34,618.36](1.02, a0=50,a1=14) -> (gap 1.55) C_SendBatch[619.91,620.46](0.55, a0=55,a1=6) -> (gap 6.60) C_ClaimMeta[627.05,627.73](0.68, a0=0,a1=1024)
  - `tid=14` (`FM_S`, `last_sb_end=620.27`): C_SendBatch[596.69,598.24](1.55, a0=12,a1=23) -> (gap 1.78) C_SendBatch[600.02,600.74](0.72, a0=48,a1=7) -> (gap 2.81) C_SendBatch[603.55,604.23](0.68, a0=33,a1=7) -> (gap 1.80) C_SendBatch[606.03,606.72](0.69, a0=41,a1=7) -> (gap 1.30) C_SendBatch[608.03,608.62](0.59, a0=44,a1=7) -> (gap 6.28) C_SendBatch[614.90,615.54](0.64, a0=47,a1=7) -> (gap 1.72) C_SendBatch[617.26,618.09](0.83, a0=50,a1=14) -> (gap 1.61) C_SendBatch[619.71,620.27](0.56, a0=55,a1=7) -> (gap 6.94) C_ClaimMeta[627.20,627.76](0.56, a0=0,a1=1024)
  - `tid=3` (`NonFM_S`, `last_sb_end=620.26`): C_SendBatch[596.16,597.25](1.09, a0=12,a1=18) -> (gap 1.58) C_SendBatch[598.83,599.50](0.67, a0=48,a1=9) -> (gap 1.03) C_DrainMte[600.53,602.25](1.72, a0=1,a1=0) -> (gap 1.06) C_SendBatch[603.32,604.15](0.83, a0=33,a1=9) -> (gap 1.49) C_SendBatch[605.64,606.41](0.77, a0=41,a1=9) -> (gap 1.44) C_SendBatch[607.86,608.45](0.59, a0=44,a1=9) -> (gap 6.47) C_SendBatch[614.92,615.67](0.75, a0=47,a1=9) -> (gap 1.59) C_SendBatch[617.26,618.22](0.96, a0=50,a1=18) -> (gap 1.46) C_SendBatch[619.68,620.26](0.58, a0=55,a1=9) -> (gap 5.65) C_ClaimMeta[625.91,626.88](0.96, a0=0,a1=1024) -> (gap 5.85) C_TailWait[632.73,775.87](143.14, a0=21,a1=0)
- Top-3 Slowest Reduce Cores (last 25 us window):
  - `tid=35` (`W0_15`, `last_rh_end=874.56`): C_ReduceHit[845.80,855.54](9.74, a0=635,a1=6) -> (gap 0.00) C_ReduceHit[855.54,856.44](0.90, a0=638,a1=6) -> (gap 0.00) C_ReduceHit[856.44,856.94](0.50, a0=446,a1=6) -> (gap 0.00) C_ReduceHit[856.94,866.17](9.23, a0=636,a1=6) -> (gap 0.00) C_ReduceHit[866.17,874.56](8.38, a0=444,a1=6)
  - `tid=6` (`NonFM_S`, `last_rh_end=872.64`): C_ReduceHit[847.60,859.15](11.55, a0=856,a1=6) -> (gap 3.08) C_NotifyReady[862.22,862.72](0.50, a0=0,a1=0) -> (gap 0.00) C_ReduceHit[862.72,863.62](0.90, a0=861,a1=6) -> (gap 0.00) C_ReduceHit[863.62,864.11](0.49, a0=664,a1=6) -> (gap 0.00) C_ReduceHit[864.11,872.64](8.53, a0=669,a1=6)
  - `tid=34` (`W0_15`, `last_rh_end=870.99`): C_ReduceHit[845.52,855.10](9.58, a0=585,a1=6) -> (gap 0.00) C_ReduceHit[855.10,855.95](0.84, a0=588,a1=6) -> (gap 0.00) C_ReduceHit[855.95,856.45](0.50, a0=381,a1=6) -> (gap 0.00) C_ReduceHit[856.45,865.64](9.20, a0=1020,a1=6) -> (gap 0.00) C_ReduceHit[865.64,870.99](5.34, a0=380,a1=6)

**slowest(rank30)**

- Top-3 Slowest Send Cores (last 25 us window):
  - `tid=10` (`FM_S`, `last_sb_end=619.94`): C_SendBatch[594.42,595.79](1.37, a0=12,a1=26) -> (gap 1.10) C_DrainMte[596.89,597.92](1.03, a0=1,a1=0) -> (gap 12.96) C_SendBatch[610.88,611.72](0.85, a0=50,a1=7) -> (gap 2.12) C_SendBatch[613.84,615.28](1.44, a0=43,a1=27) -> (gap 3.83) C_SendBatch[619.12,619.94](0.83, a0=55,a1=7) -> (gap 7.95) C_ClaimMeta[627.89,628.97](1.08, a0=0,a1=1024)
  - `tid=9` (`FM_S`, `last_sb_end=619.88`): C_SendBatch[594.82,596.51](1.68, a0=12,a1=30) -> (gap 1.19) C_DrainMte[597.70,599.46](1.76, a0=1,a1=0) -> (gap 11.22) C_SendBatch[610.68,611.57](0.89, a0=50,a1=7) -> (gap 2.15) C_SendBatch[613.72,615.19](1.47, a0=43,a1=28) -> (gap 3.92) C_SendBatch[619.11,619.88](0.77, a0=55,a1=7) -> (gap 7.83) C_ClaimMeta[627.71,628.80](1.10, a0=0,a1=1024)
  - `tid=8` (`FM_S`, `last_sb_end=619.79`): C_SendBatch[594.37,596.29](1.92, a0=12,a1=29) -> (gap 1.11) C_DrainMte[597.40,599.06](1.66, a0=1,a1=0) -> (gap 11.66) C_SendBatch[610.72,611.75](1.04, a0=50,a1=6) -> (gap 2.01) C_SendBatch[613.76,615.25](1.48, a0=43,a1=27) -> (gap 3.72) C_SendBatch[618.96,619.79](0.83, a0=55,a1=7) -> (gap 8.00) C_ClaimMeta[627.79,628.88](1.08, a0=0,a1=1024)
- Top-3 Slowest Reduce Cores (last 25 us window):
  - `tid=2` (`NonFM_S`, `last_rh_end=894.58`): C_ReduceHit[861.40,871.75](10.35, a0=669,a1=6) -> (gap 0.00) C_ReduceHit[871.75,881.43](9.68, a0=670,a1=6) -> (gap 0.00) C_ReduceHit[881.43,882.46](1.03, a0=798,a1=6) -> (gap 0.00) C_ReduceHit[882.46,883.48](1.02, a0=665,a1=6) -> (gap 0.00) C_ReduceHit[883.48,884.41](0.93, a0=666,a1=6) -> (gap 0.00) C_ReduceHit[884.41,884.90](0.49, a0=667,a1=6) -> (gap 0.00) C_ReduceHit[884.90,894.05](9.15, a0=793,a1=6) -> (gap 0.00) C_ReduceHit[894.05,894.58](0.52, a0=795,a1=6)
  - `tid=17` (`R0_15`, `last_rh_end=889.03`): C_ReduceHit[859.51,869.54](10.03, a0=93,a1=6) -> (gap 0.00) C_ReduceHit[869.54,879.00](9.45, a0=94,a1=6) -> (gap 0.00) C_ReduceHit[879.00,879.96](0.96, a0=89,a1=6) -> (gap 0.00) C_ReduceHit[879.96,880.46](0.50, a0=90,a1=6) -> (gap 0.00) C_ReduceHit[880.46,889.03](8.57, a0=91,a1=6)
  - `tid=46` (`W0_15`, `last_rh_end=888.58`): C_SentinelWait[866.68,867.69](1.01, a0=1,a1=0) -> (gap 3.64) C_ReduceHit[871.33,873.57](2.24, a0=349,a1=6) -> (gap 0.00) C_ReduceMiss[873.57,874.56](0.99, a0=350,a1=6) -> (gap 0.00) C_ReduceMiss[874.56,875.60](1.04, a0=345,a1=6) -> (gap 0.00) C_ReduceMiss[875.60,876.42](0.81, a0=346,a1=6) -> (gap 0.00) C_ReduceMiss[876.42,876.91](0.49, a0=347,a1=6) -> (gap 0.00) C_ReduceHit[876.91,886.15](9.24, a0=350,a1=6) -> (gap 0.00) C_ReduceHit[886.15,887.24](1.08, a0=345,a1=6) -> (gap 0.00) C_ReduceHit[887.24,888.08](0.85, a0=346,a1=6) -> (gap 0.00) C_ReduceHit[888.08,888.58](0.49, a0=347,a1=6)

#### b0a0c59 g_bc_prof (B+C, 0xdc25f9c4)

**rank0**

- Top-3 Slowest Send Cores (last 25 us window):
  - `tid=14` (`FM_S`, `last_sb_end=619.73`): C_SendBatch[604.47,605.97](1.49, a0=11,a1=24) -> (gap 2.34) C_SendBatch[608.30,609.91](1.60, a0=38,a1=27) -> (gap 1.94) C_DrainMte[611.85,613.04](1.19, a0=1,a1=0) -> (gap 1.30) C_SendBatch[614.34,615.18](0.84, a0=45,a1=7) -> (gap 1.54) C_SendBatch[616.73,617.46](0.74, a0=54,a1=7) -> (gap 1.55) C_SendBatch[619.01,619.73](0.71, a0=55,a1=7) -> (gap 9.90) C_ClaimMeta[629.63,630.32](0.69, a0=728,a1=8)
  - `tid=13` (`FM_S`, `last_sb_end=619.48`): C_SendBatch[604.40,606.14](1.73, a0=11,a1=29) -> (gap 2.12) C_SendBatch[608.26,609.99](1.73, a0=38,a1=26) -> (gap 1.72) C_DrainMte[611.72,614.40](2.68, a0=1,a1=0) -> (gap 1.41) C_SendBatch[615.80,616.87](1.07, a0=45,a1=14) -> (gap 1.79) C_SendBatch[618.66,619.48](0.81, a0=55,a1=6) -> (gap 10.58) C_ClaimMeta[630.06,630.41](0.36, a0=744,a1=8)
  - `tid=12` (`FM_S`, `last_sb_end=619.27`): C_SendBatch[604.45,606.09](1.64, a0=11,a1=30) -> (gap 1.67) C_SendBatch[607.76,609.45](1.69, a0=38,a1=27) -> (gap 1.82) C_DrainMte[611.26,613.11](1.85, a0=1,a1=0) -> (gap 1.19) C_SendBatch[614.30,615.21](0.90, a0=45,a1=7) -> (gap 1.49) C_SendBatch[616.70,617.43](0.73, a0=54,a1=6) -> (gap 1.21) C_SendBatch[618.64,619.27](0.63, a0=55,a1=6) -> (gap 9.78) C_ClaimMeta[629.05,629.45](0.40, a0=704,a1=8) -> (gap 2.68) C_TailWait[632.13,633.83](1.70, a0=1,a1=0)
- Top-3 Slowest Reduce Cores (last 25 us window):
  - `tid=17` (`R0_15`, `last_rh_end=883.44`): C_SentinelWait[858.16,859.26](1.10, a0=1,a1=0) -> (gap 3.48) C_ReduceMiss[862.74,864.51](1.77, a0=120,a1=6) -> (gap 0.24) C_SentinelWait[864.75,865.85](1.10, a0=1,a1=0) -> (gap 3.23) C_ReduceMiss[869.08,871.14](2.05, a0=120,a1=6) -> (gap 0.28) C_SentinelWait[871.42,872.52](1.10, a0=1,a1=0) -> (gap 3.18) C_ReduceMiss[875.70,877.35](1.65, a0=120,a1=6) -> (gap 0.28) C_SentinelWait[877.64,878.74](1.10, a0=1,a1=0) -> (gap 2.99) C_ReduceHit[881.72,883.44](1.72, a0=120,a1=6)
  - `tid=3` (`NonFM_S`, `last_rh_end=881.64`): C_ReduceHit[854.61,858.98](4.36, a0=923,a1=6) -> (gap 0.00) C_ReduceMiss[858.98,859.97](0.99, a0=1019,a1=6) -> (gap 0.00) C_ReduceHit[859.97,860.80](0.83, a0=811,a1=6) -> (gap 0.00) C_ReduceMiss[860.80,861.26](0.46, a0=813,a1=6) -> (gap 0.00) C_ReduceMiss[861.26,867.70](6.44, a0=1019,a1=6) -> (gap 0.00) C_ReduceHit[867.70,868.22](0.52, a0=813,a1=6) -> (gap 0.00) C_ReduceMiss[868.22,874.20](5.98, a0=1019,a1=6) -> (gap 0.44) C_SentinelWait[874.64,875.75](1.11, a0=1,a1=0) -> (gap 3.99) C_ReduceHit[879.74,881.64](1.90, a0=1019,a1=6)
  - `tid=35` (`W0_15`, `last_rh_end=881.44`): C_ReduceMiss[854.58,861.04](6.46, a0=635,a1=6) -> (gap 0.00) C_ReduceMiss[861.04,861.87](0.83, a0=376,a1=6) -> (gap 0.00) C_ReduceHit[861.87,862.41](0.54, a0=380,a1=6) -> (gap 0.00) C_ReduceMiss[862.41,867.96](5.55, a0=635,a1=6) -> (gap 0.00) C_ReduceMiss[867.96,868.41](0.45, a0=376,a1=6) -> (gap 0.50) C_SentinelWait[868.91,870.02](1.11, a0=1,a1=0) -> (gap 3.52) C_ReduceHit[873.54,875.53](2.00, a0=635,a1=6) -> (gap 0.00) C_ReduceMiss[875.53,875.87](0.34, a0=376,a1=6) -> (gap 0.00) C_ReduceHit[875.87,881.44](5.57, a0=376,a1=6)

**slowest(rank30)**

- Top-3 Slowest Send Cores (last 25 us window):
  - `tid=0` (`S0`, `last_sb_end=626.45`): C_SendBatch[601.24,602.11](0.87, a0=40,a1=9) -> (gap 13.09) C_SendBatch[615.20,616.04](0.84, a0=50,a1=9) -> (gap 1.82) C_SendBatch[617.86,618.95](1.09, a0=33,a1=27) -> (gap 1.41) C_SendBatch[620.37,620.98](0.61, a0=48,a1=9) -> (gap 4.72) C_SendBatch[625.70,626.45](0.75, a0=55,a1=9) -> (gap 2.35) C_TailWait[628.80,866.25](237.45, a0=106,a1=0)
  - `tid=7` (`NonFM_S`, `last_sb_end=625.83`): C_SendBatch[601.47,602.25](0.78, a0=40,a1=9) -> (gap 12.80) C_SendBatch[615.05,615.91](0.86, a0=50,a1=9) -> (gap 1.52) C_SendBatch[617.43,618.24](0.81, a0=33,a1=18) -> (gap 1.51) C_SendBatch[619.75,620.78](1.03, a0=48,a1=18) -> (gap 4.14) C_SendBatch[624.91,625.83](0.92, a0=55,a1=9) -> (gap 8.95) C_ClaimMeta[634.78,635.26](0.48, a0=656,a1=8) -> (gap 2.95) C_TailWait[638.22,638.65](0.43, a0=1,a1=0)
  - `tid=9` (`FM_S`, `last_sb_end=625.75`): C_SendBatch[601.14,601.76](0.62, a0=40,a1=7) -> (gap 13.57) C_SendBatch[615.33,615.93](0.59, a0=50,a1=7) -> (gap 1.72) C_SendBatch[617.64,618.67](1.03, a0=33,a1=13) -> (gap 1.44) C_SendBatch[620.11,621.04](0.94, a0=48,a1=14) -> (gap 3.98) C_SendBatch[625.02,625.75](0.72, a0=55,a1=7) -> (gap 11.03) C_ClaimMeta[636.78,637.24](0.46, a0=720,a1=8)
- Top-3 Slowest Reduce Cores (last 25 us window):
  - `tid=16` (`R0_15`, `last_rh_end=892.54`): C_SentinelWait[857.09,869.94](12.84, a0=3,a1=0) -> (gap 2.13) C_ReduceMiss[872.06,873.78](1.71, a0=126,a1=6) -> (gap 0.36) C_SentinelWait[874.13,875.24](1.10, a0=1,a1=0) -> (gap 3.54) C_ReduceMiss[878.78,880.38](1.60, a0=126,a1=6) -> (gap 0.25) C_SentinelWait[880.63,881.74](1.10, a0=1,a1=0) -> (gap 3.18) C_ReduceMiss[884.92,886.45](1.54, a0=126,a1=6) -> (gap 0.29) C_SentinelWait[886.74,887.85](1.10, a0=1,a1=0) -> (gap 2.98) C_ReduceHit[890.83,892.54](1.70, a0=126,a1=6)
  - `tid=42` (`W0_15`, `last_rh_end=889.88`): C_ReduceMiss[867.32,869.24](1.91, a0=297,a1=6) -> (gap 0.00) C_ReduceMiss[869.24,869.67](0.44, a0=489,a1=6) -> (gap 0.22) C_SentinelWait[869.89,870.99](1.10, a0=1,a1=0) -> (gap 3.38) C_ReduceMiss[874.37,876.60](2.23, a0=297,a1=6) -> (gap 0.00) C_ReduceMiss[876.60,877.00](0.40, a0=489,a1=6) -> (gap 0.32) C_SentinelWait[877.33,878.43](1.10, a0=1,a1=0) -> (gap 3.35) C_ReduceMiss[881.78,883.75](1.98, a0=297,a1=6) -> (gap 0.00) C_ReduceHit[883.75,884.27](0.51, a0=489,a1=6) -> (gap 0.00) C_ReduceHit[884.27,889.88](5.61, a0=297,a1=6)
  - `tid=7` (`NonFM_S`, `last_rh_end=887.27`): C_ReduceMiss[866.22,867.66](1.44, a0=873,a1=6) -> (gap 0.31) C_SentinelWait[867.97,869.07](1.11, a0=1,a1=0) -> (gap 3.94) C_ReduceMiss[873.01,874.40](1.39, a0=873,a1=6) -> (gap 0.27) C_SentinelWait[874.67,875.78](1.10, a0=1,a1=0) -> (gap 3.51) C_ReduceMiss[879.28,880.70](1.41, a0=873,a1=6) -> (gap 0.27) C_SentinelWait[880.97,882.07](1.10, a0=1,a1=0) -> (gap 3.62) C_ReduceHit[885.69,887.27](1.58, a0=873,a1=6)

#### b0a0c59 g_c_prof (C only, 0x9c25f9c4)

**rank0**

- Top-3 Slowest Send Cores (last 25 us window):
  - `tid=13` (`FM_S`, `last_sb_end=623.25`): C_SendBatch[599.60,602.14](2.54, a0=11,a1=30) -> (gap 2.28) C_SendBatch[604.42,605.64](1.22, a0=50,a1=14) -> (gap 1.71) C_DrainMte[607.35,609.30](1.94, a0=1,a1=0) -> (gap 7.60) C_SendBatch[616.89,619.54](2.65, a0=36,a1=33) -> (gap 2.50) C_SendBatch[622.04,623.25](1.22, a0=54,a1=13) -> (gap 9.04) C_ClaimMeta[632.30,632.67](0.37, a0=752,a1=8) -> (gap 2.70) C_TailWait[635.37,636.72](1.36, a0=1,a1=0)
  - `tid=5` (`NonFM_S`, `last_sb_end=621.58`): C_SendBatch[599.92,601.89](1.97, a0=11,a1=9) -> (gap 2.71) C_SendBatch[604.61,606.05](1.44, a0=50,a1=18) -> (gap 9.08) C_SendBatch[615.13,617.75](2.62, a0=36,a1=44) -> (gap 2.49) C_SendBatch[620.25,621.58](1.34, a0=54,a1=18) -> (gap 9.80) C_ClaimMeta[631.38,631.85](0.46, a0=736,a1=8)
  - `tid=15` (`NonFM_S`, `last_sb_end=621.48`): C_SendBatch[597.10,598.88](1.78, a0=47,a1=9) -> (gap 2.62) C_SendBatch[601.51,602.96](1.46, a0=11,a1=18) -> (gap 8.83) C_SendBatch[611.79,614.02](2.22, a0=36,a1=27) -> (gap 2.52) C_SendBatch[616.53,617.95](1.42, a0=45,a1=18) -> (gap 2.09) C_SendBatch[620.04,621.48](1.45, a0=54,a1=18) -> (gap 10.20) C_ClaimMeta[631.68,632.05](0.37, a0=744,a1=8)
- Top-3 Slowest Reduce Cores (last 25 us window):
  - `tid=23` (`R0_15`, `last_rh_end=883.39`): C_ReduceMiss[853.29,858.48](5.18, a0=939,a1=6) -> (gap 0.26) C_SentinelWait[858.73,859.84](1.11, a0=1,a1=0) -> (gap 3.51) C_ReduceMiss[863.36,864.78](1.42, a0=939,a1=6) -> (gap 0.24) C_SentinelWait[865.02,866.13](1.11, a0=1,a1=0) -> (gap 3.08) C_ReduceMiss[869.21,870.89](1.68, a0=939,a1=6) -> (gap 0.29) C_SentinelWait[871.18,872.29](1.11, a0=1,a1=0) -> (gap 3.28) C_ReduceMiss[875.57,877.08](1.51, a0=939,a1=6) -> (gap 0.29) C_SentinelWait[877.37,878.48](1.11, a0=1,a1=0) -> (gap 3.27) C_ReduceHit[881.75,883.39](1.64, a0=939,a1=6)
  - `tid=24` (`R0_15`, `last_rh_end=882.07`): C_SentinelWait[857.31,858.42](1.10, a0=1,a1=0) -> (gap 3.53) C_ReduceMiss[861.95,863.48](1.53, a0=875,a1=6) -> (gap 0.24) C_SentinelWait[863.71,864.82](1.10, a0=1,a1=0) -> (gap 3.18) C_ReduceMiss[868.00,869.54](1.53, a0=875,a1=6) -> (gap 0.29) C_SentinelWait[869.83,870.94](1.10, a0=1,a1=0) -> (gap 3.23) C_ReduceMiss[874.17,875.88](1.71, a0=875,a1=6) -> (gap 0.29) C_SentinelWait[876.17,877.27](1.10, a0=1,a1=0) -> (gap 3.19) C_ReduceHit[880.46,882.07](1.61, a0=875,a1=6)
  - `tid=4` (`NonFM_S`, `last_rh_end=880.15`): C_ReduceMiss[853.68,860.20](6.51, a0=1003,a1=6) -> (gap 0.49) C_SentinelWait[860.68,861.79](1.10, a0=1,a1=0) -> (gap 3.89) C_ReduceMiss[865.68,867.19](1.52, a0=1003,a1=6) -> (gap 0.28) C_SentinelWait[867.48,868.58](1.10, a0=1,a1=0) -> (gap 3.72) C_ReduceMiss[872.29,873.80](1.50, a0=1003,a1=6) -> (gap 0.26) C_SentinelWait[874.06,875.16](1.10, a0=1,a1=0) -> (gap 3.36) C_ReduceHit[878.53,880.15](1.62, a0=1003,a1=6)

**slowest(rank31)**

- Top-3 Slowest Send Cores (last 25 us window):
  - `tid=12` (`FM_S`, `last_sb_end=625.91`): C_SendBatch[601.44,604.91](3.47, a0=12,a1=42) -> (gap 2.65) C_SendBatch[607.56,608.89](1.33, a0=33,a1=13) -> (gap 1.63) C_SendBatch[610.53,611.56](1.03, a0=48,a1=6) -> (gap 1.55) C_SendBatch[613.11,614.23](1.13, a0=50,a1=13) -> (gap 1.58) C_DrainMte[615.81,617.35](1.54, a0=1,a1=0) -> (gap 6.97) C_SendBatch[624.33,625.91](1.58, a0=55,a1=6) -> (gap 8.54) C_ClaimMeta[634.45,634.91](0.46, a0=792,a1=8) -> (gap 2.77) C_TailWait[637.67,638.88](1.21, a0=1,a1=0)
  - `tid=10` (`FM_S`, `last_sb_end=625.57`): C_SendBatch[600.18,602.09](1.92, a0=43,a1=14) -> (gap 2.83) C_SendBatch[604.93,607.69](2.76, a0=12,a1=41) -> (gap 2.22) C_SendBatch[609.91,610.89](0.99, a0=48,a1=7) -> (gap 1.98) C_SendBatch[612.88,614.02](1.15, a0=50,a1=14) -> (gap 1.36) C_DrainMte[615.38,616.61](1.23, a0=1,a1=0) -> (gap 7.27) C_SendBatch[623.89,625.57](1.69, a0=55,a1=7) -> (gap 9.16) C_ClaimMeta[634.73,635.24](0.50, a0=800,a1=8) -> (gap 2.81) C_TailWait[638.05,639.29](1.24, a0=1,a1=0)
  - `tid=14` (`FM_S`, `last_sb_end=624.68`): C_SendBatch[602.27,605.53](3.26, a0=12,a1=43) -> (gap 2.38) C_SendBatch[607.91,609.02](1.11, a0=33,a1=7) -> (gap 1.76) C_SendBatch[610.78,611.80](1.02, a0=48,a1=7) -> (gap 1.72) C_SendBatch[613.52,614.66](1.14, a0=50,a1=14) -> (gap 8.30) C_SendBatch[622.97,624.68](1.71, a0=55,a1=7) -> (gap 8.55) C_ClaimMeta[633.22,633.69](0.47, a0=736,a1=8) -> (gap 2.76) C_TailWait[636.46,638.40](1.94, a0=1,a1=0)
- Top-3 Slowest Reduce Cores (last 25 us window):
  - `tid=13` (`FM_S`, `last_rh_end=894.10`): C_ReduceMiss[869.83,870.64](0.81, a0=856,a1=6) -> (gap 0.00) C_ReduceMiss[870.64,871.15](0.51, a0=857,a1=6) -> (gap 0.54) C_SentinelWait[871.68,872.79](1.11, a0=1,a1=0) -> (gap 4.20) C_ReduceMiss[876.99,879.31](2.32, a0=728,a1=6) -> (gap 0.00) C_ReduceHit[879.31,880.39](1.08, a0=729,a1=6) -> (gap 0.00) C_ReduceMiss[880.39,881.48](1.09, a0=920,a1=6) -> (gap 0.00) C_ReduceMiss[881.48,882.44](0.95, a0=984,a1=6) -> (gap 0.00) C_ReduceHit[882.44,883.42](0.99, a0=921,a1=6) -> (gap 0.00) C_ReduceHit[883.42,884.48](1.05, a0=985,a1=6) -> (gap 0.00) C_ReduceHit[884.48,885.42](0.94, a0=856,a1=6) -> (gap 0.00) C_ReduceHit[885.42,885.92](0.50, a0=857,a1=6) -> (gap 0.00) C_ReduceHit[885.92,892.74](6.82, a0=728,a1=6) -> (gap 0.00) C_ReduceHit[892.74,893.61](0.87, a0=920,a1=6) -> (gap 0.00) C_ReduceHit[893.61,894.10](0.49, a0=984,a1=6)
  - `tid=3` (`NonFM_S`, `last_rh_end=889.87`): C_ReduceMiss[864.45,867.12](2.67, a0=772,a1=6) -> (gap 0.00) C_ReduceHit[867.12,868.01](0.89, a0=648,a1=6) -> (gap 0.00) C_ReduceMiss[868.01,868.56](0.55, a0=649,a1=6) -> (gap 0.00) C_ReduceMiss[868.56,875.07](6.51, a0=772,a1=6) -> (gap 0.00) C_ReduceMiss[875.07,875.48](0.42, a0=649,a1=6) -> (gap 0.47) C_SentinelWait[875.95,877.07](1.11, a0=1,a1=0) -> (gap 4.18) C_ReduceMiss[881.25,883.38](2.14, a0=772,a1=6) -> (gap 0.00) C_ReduceHit[883.38,883.92](0.54, a0=649,a1=6) -> (gap 0.00) C_ReduceHit[883.92,889.87](5.95, a0=772,a1=6)
  - `tid=12` (`FM_S`, `last_rh_end=888.88`): C_ReduceMiss[858.95,865.48](6.54, a0=792,a1=6) -> (gap 0.00) C_ReduceMiss[865.48,865.90](0.42, a0=793,a1=6) -> (gap 0.44) C_SentinelWait[866.34,867.45](1.11, a0=1,a1=0) -> (gap 4.38) C_ReduceMiss[871.83,873.80](1.97, a0=792,a1=6) -> (gap 0.00) C_ReduceMiss[873.80,874.22](0.42, a0=793,a1=6) -> (gap 0.29) C_SentinelWait[874.51,875.62](1.11, a0=1,a1=0) -> (gap 4.33) C_ReduceMiss[879.95,882.05](2.10, a0=792,a1=6) -> (gap 0.00) C_ReduceHit[882.05,882.62](0.57, a0=793,a1=6) -> (gap 0.00) C_ReduceHit[882.62,888.88](6.26, a0=792,a1=6)

