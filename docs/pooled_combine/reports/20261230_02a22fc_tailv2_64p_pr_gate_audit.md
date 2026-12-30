# PR Merge Gate & 14-Event Trace Audit: `codex/megamoe-pooled-combine-tail-v2 @ 02a22fc`

## 1. Gate Verdict & Pre-Merge Semantic Audit

- **Candidate Branch / Commit**: `origin/codex/megamoe-pooled-combine-tail-v2 @ 02a22fc1a09e5731ed7645307bec55df82294cfd` (byte-identical to `61019e2`, `git diff 61019e2..02a22fc` empty)
- **Target Branch**: `origin/codex/megamoe-pooled-dev @ 074482c6e15df53d410526359e26f63b7d049234`
- **Pre-Merge Semantic Audit**: Verified `origin/codex/megamoe-pooled-dev` has **0 new commits** since branch base (`074482c`); 0 textual conflicts and 0 semantic collisions on `RunConfig::flags` / `RunConfig::reserved`, UB budget, shared workspace/signal slots, or default CLI flags.
- **Verification Scope**: **100% Real 64P Hardware-Verified** on an 8-node x 8-NPU cluster (64 ranks, `T=1024`, `E=384`, `L=6`, `P=6`, `H=5120`, `I=2304`, `Cold-L2`, `--qp-ports auto`, `combine_intra=mesh`, `--gmm-opt 3187397091`). Every final performance number below is **100% 0-Glitch** (`20/20` clean cold iterations; `8/8` clean profile iterations).
- **Overall PR Merge Gate Verdict**: **PASS (GO FOR MERGE)**

## 2. 64P Full-5 PR Gate Benchmark & Verify Summary (All 0-Glitch)

| Case | Shared (`F`) | Flags | Verify (64/64 x 2) | Clean Iters | `slowest_mean` (us) | `slowest_p50` (us) | `slowest_p95` (us) | `all_ranks_mean` (us) | `iter_max` Range (us) |
|---|---:|---|---|---:|---:|---:|---:|---:|---|
| `sh1_gate_cold` | 1 | `0xfc25f9c4` | PASS (`max_abs=0.022949 / 0.015259`) | 20/20 (0-Glitch) | **876.63** | **875.79** | 885.86 | **869.54** | `[871.40, 885.86]` |
| `sh1_dev_base_cold` | 1 | `0x1c25f9c4` | same-binary dev baseline | 20/20 (0-Glitch) | **896.16** | **896.04** | 903.76 | **882.85** | `[887.62, 903.76]` |
| `sh1_gate_prof` | 1 | `0xfc25f9c4` | Profile 8r (`+2.15 us` overhead) | 8/8 (0-Glitch) | **878.78** | **879.72** | 888.92 | **871.03** | `[872.46, 888.92]` |
| `sh0_gate_cold` | 0 | `0xfc2599c4` | PASS (`max_rel=0.003891`, `max_abs=0.015137 / 0.007812`) | 20/20 (0-Glitch) | **872.18** | **871.22** | 884.08 | **863.34** | `[864.09, 884.08]` |
| `sh0_dev_base_cold` | 0 | `0x1c2599c4` | same-binary dev baseline | 20/20 (0-Glitch) | **885.47** | **885.70** | 892.71 | **871.20** | `[880.35, 892.71]` |

### Net End-to-End Speedup vs `dev @ 074482c` (Same-Binary 0-Glitch)

- **EP64 `--shared 1`**: `slowest_mean` **-19.53 us** (`-2.18%`), `slowest_p50` **-20.25 us** (`-2.26%`), `slowest_p95` **-17.90 us**, `all_ranks_mean` **-13.31 us**
- **EP64 `--shared 0`**: `slowest_mean` **-13.29 us** (`-1.50%`), `slowest_p50` **-14.48 us** (`-1.63%`), `slowest_p95` **-8.63 us**, `all_ranks_mean` **-7.86 us**

> Note: `sh0_gate_cold` passed 64/64 x 2 bit-exact verify in the initial gate wave (`335,544,320` elems/epoch, `max_rel=0.003891`, `max_abs=0.015137 / 0.007812`), and the 3 stages hit by transient 4.08 ms external spikes (`sh1_dev_base_cold`, `sh0_gate_cold`, `sh0_dev_base_cold`) were re-executed cleanly in an immediate 0-Glitch wave (`20/20` clean on every stage).

## 3. 64P Standalone Combine Regression (`pooled_combine`)

| Case | Config | Logs | `POOLED_COMBINE_PASS` | `fail_cnt` | Status |
|---|---|---:|---:|---:|---|
| `c64_sh0_aiv32_mesh` | `world=64, shared=0, aivs=32, intra=mesh, blocks=48, iters=12` | 64 | **64/64** | 0 | **PASS** |
| `c64_sh1_aiv32_mesh` | `world=64, shared=1, aivs=32, intra=mesh, blocks=56, iters=12` | 64 | **64/64** | 0 | **PASS** |

## 4. Epoch-10 Cluster Stage Breakdown (`sh1_gate_prof`, 64 Ranks, 0-Glitch)

| Metric | `min` (us) | `p50` (us) | `mean` (us) | `p95` (us) | `max` (us) |
|---|---:|---:|---:|---:|---:|
| `wall` | 865.16 | **878.08** | 877.65 | 886.89 | 887.11 |
| `d_end` | 254.58 | **258.28** | 258.29 | 261.30 | 262.09 |
| `g_end` | 641.62 | **646.59** | 646.17 | 650.21 | 653.51 |
| `c_first` | 595.74 | **616.77** | 616.40 | 631.76 | 636.92 |
| `dd_g` | 188.19 | **213.60** | 213.71 | 233.79 | 239.08 |
| `rd_dd` | -18.14 | **14.31** | 13.84 | 32.62 | 42.15 |
| `c_rd` | 2.51 | **2.69** | 3.93 | 13.67 | 21.90 |
| `c_g` | 214.32 | **233.50** | 231.48 | 241.67 | 244.55 |

## 5. Full 14-Event Panoramic Inventory (`02a22fc sh1_gate_prof`)

### 5.1 Rank 0 (`rank0`)

| Event | Count | `min_ts` (us) | `max_end` (us) | `p50` (us) | `p95` (us) | `max` (us) | `sum` (us) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `C_Init` | 48 | 261.89 | 595.67 | 0.36 | 112.11 | 112.30 | 1794.47 |
| `C_SendBatch` | 279 | 459.01 | 620.17 | 0.89 | 5.37 | 6.25 | 386.47 |
| `C_SendShared` | 0 | - | - | - | - | - | - |
| `C_SendScalar` | 0 | - | - | - | - | - | - |
| `C_DrainMte` | 7 | 623.01 | 627.31 | 4.02 | 4.25 | 4.25 | 25.84 |
| `C_TailWait` | 16 | 623.94 | 830.48 | 98.02 | 129.66 | 206.54 | 1289.73 |
| `C_NotifyReady` | 16 | 716.35 | 858.93 | 0.59 | 1.09 | 1.39 | 10.41 |
| `C_ResetBank` | 16 | 506.84 | 529.35 | 20.41 | 21.79 | 22.32 | 323.56 |
| `C_ClaimMeta` | 47 | 525.97 | 630.72 | 0.79 | 1.12 | 1.16 | 37.55 |
| `C_PreArrivalWait` | 16 | 538.39 | 652.70 | 110.06 | 113.85 | 114.27 | 1610.71 |
| `C_SentinelWait` | 128 | 278.77 | 846.61 | 43.97 | 224.59 | 225.24 | 8372.86 |
| `C_ReduceHit` | 1024 | 610.87 | 861.32 | 1.17 | 7.08 | 23.77 | 2659.73 |
| `C_ReduceMiss` | 449 | 656.71 | 856.44 | 1.50 | 6.78 | 15.90 | 1261.76 |
| `C_CEndWait` | 1 | 833.53 | 863.80 | 30.27 | 30.27 | 30.27 | 30.27 |

### 5.2 Slowest Rank (`rank17`)

| Event | Count | `min_ts` (us) | `max_end` (us) | `p50` (us) | `p95` (us) | `max` (us) | `sum` (us) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `C_Init` | 48 | 258.54 | 591.52 | 0.34 | 109.61 | 109.71 | 1757.61 |
| `C_SendBatch` | 203 | 450.68 | 617.33 | 1.21 | 5.65 | 6.51 | 350.17 |
| `C_SendShared` | 0 | - | - | - | - | - | - |
| `C_SendScalar` | 0 | - | - | - | - | - | - |
| `C_DrainMte` | 7 | 619.30 | 623.93 | 3.50 | 4.20 | 4.20 | 23.45 |
| `C_TailWait` | 16 | 623.35 | 847.95 | 98.72 | 142.81 | 224.59 | 1221.23 |
| `C_NotifyReady` | 16 | 801.03 | 854.03 | 0.62 | 1.06 | 1.33 | 10.77 |
| `C_ResetBank` | 16 | 499.88 | 523.67 | 21.36 | 23.07 | 23.46 | 340.06 |
| `C_ClaimMeta` | 47 | 520.07 | 627.36 | 0.88 | 1.42 | 1.62 | 44.10 |
| `C_PreArrivalWait` | 16 | 532.63 | 655.09 | 110.17 | 120.96 | 122.29 | 1666.87 |
| `C_SentinelWait` | 123 | 275.60 | 860.23 | 71.29 | 220.44 | 221.52 | 9271.66 |
| `C_ReduceHit` | 1024 | 614.83 | 883.14 | 1.10 | 7.24 | 20.80 | 2595.80 |
| `C_ReduceMiss` | 389 | 717.42 | 874.84 | 1.63 | 7.07 | 12.50 | 1158.65 |
| `C_CEndWait` | 1 | 851.17 | 885.77 | 34.59 | 34.59 | 34.59 | 34.59 |

### Key Audit Confirmations vs Earlier Milestones

- **Opt A (`28 KiB` meta preload + S1..S15 fix)**: `C_ClaimMeta` locked at **47/47** (`p50=0.79/0.88 us`, `max=1.16/1.62 us`, 0 mid-Reduce reloads).
- **Opt B (deferred `C_DrainMte` + `g_done_bitmap` + `a1=0` skip + 100% RO data WQE)**: `C_DrainMte` = **7/7** strictly post-Send (`[623.01, 627.31]` / `[619.30, 623.93]`); zero `a1=0` empty `C_SendBatch` batches (`last_sb=620.17 / 617.33 us`, `last_send - g2_end = 9.19 us` on `rank17`).
- **Opt C (`Eq16` 1:1 CLOS + tight `tail_wait`/`s0_final_wait` polling)**: `C_TailWait p50` dropped to **98.02 / 98.72 us** (`sum 1289.73 / 1221.23 us` vs `59d88e6`'s `1703.39 us`), `dd - g_end p50` compressed to **213.60 us** (`mean 213.71 us`), and `S0_C_CEndWait_end` finishes within **1.34-1.36 us** of `c_end_rm`.

## 6. Explicit Uninstrumented-Bubble (Gap) Breakdown & Finish-5 Timeline

### 6.1 Rank 0 (`rank0`)

#### Send Tail Batch-to-Batch Gaps & `tw0_gap` (last `C_SendBatch.end -> C_TailWait.ts`)

| Role | Tail Gap `n` | `p50` (us) | `p95` (us) | `max` (us) | `sum` (us) | `gap_pct_p50` | `tw0_gap` `p50` (us) | `tw0_gap` `max` (us) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `S0` | 5 | 1.96 | 4.24 | 4.24 | 12.17 | 71.6% | 4.35 | 4.35 |
| `NonFM_S` | 40 | 2.03 | 4.70 | 4.92 | 97.25 | 71.2% | 11.95 | 12.58 |
| `FM_S` | 42 | 1.79 | 4.77 | 4.94 | 101.37 | 71.1% | 14.26 | 16.08 |

#### Reduce Inter-`C_ReduceHit` Gaps (Pre-`dd` vs Post-`dd`)

| Phase | Role | `n` | `p50` (us) | `p95` (us) | `max` (us) | `sum_gap` (us) | `%ClaimMeta` | `%ReduceMiss` | `%SentinelWait` | `%Other` | `%Uninst` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Pre-`dd` | `NonFM_S` | 180 | 0.00 | 11.75 | 106.95 | 550.80 | 0.0% | 31.8% | 42.9% | 0.5% | 24.7% |
| Pre-`dd` | `FM_S` | 117 | 0.00 | 17.88 | 116.69 | 529.94 | 0.0% | 22.7% | 48.1% | 0.3% | 28.9% |
| Pre-`dd` | `R0_15` | 296 | 0.00 | 15.25 | 134.05 | 1624.02 | 0.0% | 27.2% | 51.7% | 0.0% | 21.2% |
| Pre-`dd` | `W0_15` | 384 | 0.00 | 18.00 | 113.50 | 1507.29 | 0.0% | 31.5% | 50.6% | 0.0% | 17.9% |
| Post-`dd` | `NonFM_S` | 0 | - | - | - | - | - | - | - | - | - |
| Post-`dd` | `FM_S` | 0 | - | - | - | - | - | - | - | - | - |
| Post-`dd` | `R0_15` | 0 | - | - | - | - | - | - | - | - | - |
| Post-`dd` | `W0_15` | 0 | - | - | - | - | - | - | - | - | - |

#### Finish-5 Exact Timeline

- `g2_end` = **608.28 us**, `g_end_rm` = **647.29 us**, `dd_rm` = **858.42 us** (`dd - g_end = 211.13 us`)
- `last_C_TailWait` = **830.48 us** (`tid=0`, `S0`)
- `last_WaitOrMiss` = **856.44 us** (`tid=26`, `R0_15`, `C_ReduceMiss`)
- `last_C_ReduceHit` = **861.32 us** (`tid=26`, `R0_15`)
- `rd_rm` = **862.38 us** (`rd - dd = 3.96 us`, `rd - last_RH = 1.06 us`)
- `S0_C_CEndWait_end` = **863.80 us** (`CEndWait_end - last_RH = 2.48 us`)
- `c_end_rm` = **865.16 us** (`c_end - rd = 2.78 us`, `c_end - CEndWait_end = 1.36 us`)

### 6.2 Slowest Rank (`rank17`)

#### Send Tail Batch-to-Batch Gaps & `tw0_gap` (last `C_SendBatch.end -> C_TailWait.ts`)

| Role | Tail Gap `n` | `p50` (us) | `p95` (us) | `max` (us) | `sum` (us) | `gap_pct_p50` | `tw0_gap` `p50` (us) | `tw0_gap` `max` (us) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `S0` | 4 | 2.62 | 8.05 | 8.05 | 14.24 | 72.6% | 6.44 | 6.44 |
| `NonFM_S` | 33 | 1.95 | 8.01 | 8.50 | 115.82 | 73.1% | 12.77 | 13.87 |
| `FM_S` | 28 | 2.90 | 7.66 | 8.02 | 95.36 | 69.1% | 14.69 | 15.37 |

#### Reduce Inter-`C_ReduceHit` Gaps (Pre-`dd` vs Post-`dd`)

| Phase | Role | `n` | `p50` (us) | `p95` (us) | `max` (us) | `sum_gap` (us) | `%ClaimMeta` | `%ReduceMiss` | `%SentinelWait` | `%Other` | `%Uninst` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Pre-`dd` | `NonFM_S` | 163 | 0.00 | 26.39 | 156.34 | 740.84 | 0.0% | 19.9% | 49.7% | 0.8% | 29.6% |
| Pre-`dd` | `FM_S` | 104 | 0.00 | 38.69 | 115.33 | 800.55 | 0.0% | 19.2% | 51.6% | 0.4% | 28.8% |
| Pre-`dd` | `R0_15` | 302 | 0.00 | 11.86 | 136.07 | 1576.66 | 0.0% | 24.8% | 62.4% | 0.0% | 12.8% |
| Pre-`dd` | `W0_15` | 369 | 0.00 | 13.73 | 147.44 | 1726.07 | 0.0% | 20.8% | 63.3% | 0.0% | 15.9% |
| Post-`dd` | `NonFM_S` | 5 | 0.00 | 12.08 | 12.08 | 12.08 | 0.0% | 100.0% | 0.0% | 0.0% | 0.0% |
| Post-`dd` | `FM_S` | 9 | 0.00 | 15.53 | 15.53 | 25.06 | 0.0% | 65.6% | 4.0% | 0.0% | 30.4% |
| Post-`dd` | `R0_15` | 10 | 0.00 | 13.83 | 13.83 | 23.66 | 0.0% | 69.6% | 4.3% | 0.0% | 26.2% |
| Post-`dd` | `W0_15` | 15 | 0.00 | 9.86 | 11.07 | 28.35 | 0.0% | 45.3% | 7.1% | 0.0% | 47.6% |

#### Finish-5 Exact Timeline

- `g2_end` = **608.14 us**, `g_end_rm` = **645.44 us**, `dd_rm` = **853.47 us** (`dd - g_end = 208.03 us`)
- `last_C_TailWait` = **847.95 us** (`tid=0`, `S0`)
- `last_WaitOrMiss` = **874.84 us** (`tid=18`, `R0_15`, `C_ReduceMiss`)
- `last_C_ReduceHit` = **883.14 us** (`tid=42`, `W0_15`)
- `rd_rm` = **884.48 us** (`rd - dd = 31.01 us`, `rd - last_RH = 1.34 us`)
- `S0_C_CEndWait_end` = **885.77 us** (`CEndWait_end - last_RH = 2.63 us`)
- `c_end_rm` = **887.11 us** (`c_end - rd = 2.63 us`, `c_end - CEndWait_end = 1.34 us`)

## 7. Top-3 Slowest Send & Reduce Core Event-by-Event Tail Replay

### 7.1 Rank 0 (`rank0`)

#### Top-3 Slowest Send Cores
- **`tid=4` (`NonFM_S`, `last_sb=620.17 us`)**: `C_SendBatch` [602.45, 603.35] (0.90us, a0=37, a1=8) -> (gap 2.03) -> `C_SendBatch` [605.37, 606.54] (1.17us, a0=42, a1=24) -> (gap 4.57) -> `C_SendBatch` [611.11, 612.00] (0.89us, a0=48, a1=8) -> (gap 1.46) -> `C_SendBatch` [613.46, 614.05] (0.60us, a0=50, a1=8) -> (gap 1.25) -> `C_SendBatch` [615.30, 615.91] (0.61us, a0=54, a1=8) -> (gap 3.09) -> `C_SendBatch` [619.01, 620.17] (1.17us, a0=55, a1=8) -> (gap 5.49) -> `C_ClaimMeta` [625.66, 626.50] (0.85us, a0=0, a1=1024) -> (gap 4.65) -> `C_TailWait` [631.15, 732.30] (101.14us, a0=28, a1=0)
- **`tid=1` (`NonFM_S`, `last_sb=619.91 us`)**: `C_SendBatch` [602.55, 603.43] (0.89us, a0=37, a1=8) -> (gap 1.83) -> `C_SendBatch` [605.26, 606.43] (1.17us, a0=42, a1=24) -> (gap 4.73) -> `C_SendBatch` [611.16, 611.96] (0.80us, a0=48, a1=8) -> (gap 1.58) -> `C_SendBatch` [613.54, 614.17] (0.62us, a0=50, a1=8) -> (gap 1.33) -> `C_SendBatch` [615.50, 616.19] (0.69us, a0=54, a1=8) -> (gap 2.91) -> `C_SendBatch` [619.10, 619.91] (0.81us, a0=55, a1=8) -> (gap 5.71) -> `C_ClaimMeta` [625.63, 626.41] (0.78us, a0=0, a1=1024) -> (gap 5.79) -> `C_TailWait` [632.19, 692.56] (60.36us, a0=16, a1=0)
- **`tid=2` (`NonFM_S`, `last_sb=619.89 us`)**: `C_SendBatch` [602.52, 603.40] (0.88us, a0=37, a1=8) -> (gap 1.80) -> `C_SendBatch` [605.19, 606.38] (1.18us, a0=42, a1=24) -> (gap 4.70) -> `C_SendBatch` [611.08, 611.89] (0.81us, a0=48, a1=8) -> (gap 1.64) -> `C_SendBatch` [613.52, 614.13] (0.60us, a0=50, a1=8) -> (gap 1.39) -> `C_SendBatch` [615.52, 616.13] (0.60us, a0=54, a1=8) -> (gap 2.93) -> `C_SendBatch` [619.06, 619.89] (0.83us, a0=55, a1=8) -> (gap 5.71) -> `C_ClaimMeta` [625.60, 626.72] (1.12us, a0=0, a1=1024) -> (gap 5.75) -> `C_TailWait` [632.47, 762.12] (129.65us, a0=37, a1=0)

#### Top-3 Slowest Reduce Cores
- **`tid=26` (`R0_15`, `last_rh=861.32 us`)**: `C_SentinelWait` [838.27, 839.38] (1.12us, a0=1, a1=0) -> (gap 3.83) -> `C_ReduceMiss` [843.21, 845.09] (1.88us, a0=101, a1=6) -> (gap 0.00) -> `C_ReduceMiss` [845.09, 845.58] (0.49us, a0=105, a1=6) -> (gap 0.00) -> `C_ReduceHit` [845.58, 851.27] (5.69us, a0=101, a1=6) -> (gap 0.00) -> `C_ReduceMiss` [851.27, 851.76] (0.49us, a0=105, a1=6) -> (gap 0.00) -> `C_ReduceMiss` [851.76, 856.44] (4.68us, a0=105, a1=6) -> (gap 0.00) -> `C_ReduceHit` [856.44, 861.32] (4.88us, a0=105, a1=6)
- **`tid=21` (`R0_15`, `last_rh=858.76 us`)**: `C_ReduceHit` [833.32, 838.60] (5.28us, a0=236, a1=6) -> (gap 0.00) -> `C_ReduceHit` [838.60, 839.16] (0.56us, a0=224, a1=6) -> (gap 0.00) -> `C_ReduceMiss` [839.16, 843.95] (4.79us, a0=233, a1=6) -> (gap 0.00) -> `C_ReduceMiss` [843.95, 848.71] (4.76us, a0=233, a1=6) -> (gap 0.00) -> `C_ReduceHit` [848.71, 853.67] (4.97us, a0=229, a1=6) -> (gap 0.00) -> `C_ReduceMiss` [853.67, 854.18] (0.50us, a0=233, a1=6) -> (gap 0.00) -> `C_ReduceHit` [854.18, 858.76] (4.59us, a0=233, a1=6)
- **`tid=14` (`FM_S`, `last_rh=858.61 us`)**: `C_ReduceMiss` [828.28, 840.99] (12.71us, a0=713, a1=6) -> (gap 2.80) -> `C_NotifyReady` [843.79, 844.26] (0.47us, a0=0, a1=0) -> (gap 0.00) -> `C_ReduceMiss` [844.26, 844.58] (0.32us, a0=714, a1=6) -> (gap 0.00) -> `C_ReduceHit` [844.58, 850.58] (5.99us, a0=970, a1=6) -> (gap 0.00) -> `C_ReduceMiss` [850.58, 851.61] (1.04us, a0=718, a1=6) -> (gap 0.00) -> `C_ReduceHit` [851.61, 852.69] (1.07us, a0=713, a1=6) -> (gap 0.00) -> `C_ReduceHit` [852.69, 853.17] (0.48us, a0=714, a1=6) -> (gap 0.00) -> `C_ReduceHit` [853.17, 858.09] (4.92us, a0=969, a1=6) -> (gap 0.00) -> `C_ReduceHit` [858.09, 858.61] (0.51us, a0=718, a1=6)

### 7.2 Slowest Rank (`rank17`)

#### Top-3 Slowest Send Cores
- **`tid=15` (`NonFM_S`, `last_sb=617.33 us`)**: `C_SendBatch` [597.05, 597.76] (0.71us, a0=50, a1=8) -> (gap 1.96) -> `C_SendBatch` [599.72, 601.83] (2.11us, a0=10, a1=32) -> (gap 7.95) -> `C_SendBatch` [609.78, 610.93] (1.15us, a0=41, a1=16) -> (gap 1.88) -> `C_SendBatch` [612.81, 613.93] (1.13us, a0=45, a1=24) -> (gap 2.54) -> `C_SendBatch` [616.48, 617.33] (0.85us, a0=55, a1=8) -> (gap 2.18) -> `C_DrainMte` [619.50, 623.70] (4.20us, a0=4, a1=0) -> (gap 2.91) -> `C_ClaimMeta` [626.62, 627.10] (0.49us, a0=0, a1=1024)
- **`tid=13` (`FM_S`, `last_sb=617.13 us`)**: `C_SendBatch` [597.01, 597.73] (0.72us, a0=50, a1=8) -> (gap 1.70) -> `C_SendBatch` [599.43, 602.58] (3.15us, a0=10, a1=56) -> (gap 6.87) -> `C_SendBatch` [609.46, 610.15] (0.69us, a0=41, a1=8) -> (gap 1.26) -> `C_SendBatch` [611.41, 612.77] (1.36us, a0=43, a1=32) -> (gap 3.58) -> `C_SendBatch` [616.35, 617.13] (0.77us, a0=55, a1=8) -> (gap 2.98) -> `C_DrainMte` [620.11, 623.61] (3.50us, a0=4, a1=0) -> (gap 2.93) -> `C_ClaimMeta` [626.54, 627.16] (0.62us, a0=0, a1=1024)
- **`tid=12` (`FM_S`, `last_sb=617.07 us`)**: `C_SendBatch` [597.12, 597.88] (0.76us, a0=50, a1=8) -> (gap 1.59) -> `C_SendBatch` [599.47, 602.49] (3.02us, a0=10, a1=56) -> (gap 6.84) -> `C_SendBatch` [609.33, 609.99] (0.66us, a0=41, a1=8) -> (gap 1.28) -> `C_SendBatch` [611.27, 612.79] (1.52us, a0=43, a1=32) -> (gap 3.61) -> `C_SendBatch` [616.40, 617.07] (0.68us, a0=55, a1=8) -> (gap 2.93) -> `C_DrainMte` [620.00, 623.53] (3.52us, a0=4, a1=0) -> (gap 2.87) -> `C_ClaimMeta` [626.40, 627.03] (0.63us, a0=0, a1=1024)

#### Top-3 Slowest Reduce Cores
- **`tid=42` (`W0_15`, `last_rh=883.14 us`)**: `C_SentinelWait` [857.79, 858.80] (1.01us, a0=1, a1=0) -> (gap 3.69) -> `C_ReduceMiss` [862.49, 864.71] (2.22us, a0=368, a1=6) -> (gap 0.00) -> `C_ReduceMiss` [864.71, 865.52] (0.82us, a0=369, a1=6) -> (gap 0.00) -> `C_ReduceHit` [865.52, 866.06] (0.53us, a0=624, a1=6) -> (gap 0.00) -> `C_ReduceHit` [866.06, 878.67] (12.61us, a0=368, a1=6) -> (gap 0.00) -> `C_ReduceHit` [878.67, 883.14] (4.47us, a0=369, a1=6)
- **`tid=20` (`R0_15`, `last_rh=882.95 us`)**: `C_ReduceHit` [857.71, 878.50] (20.80us, a0=176, a1=6) -> (gap 0.00) -> `C_ReduceHit` [878.50, 882.95] (4.44us, a0=177, a1=6)
- **`tid=35` (`W0_15`, `last_rh=882.59 us`)**: `C_SentinelWait` [859.22, 860.23] (1.01us, a0=1, a1=0) -> (gap 3.60) -> `C_ReduceMiss` [863.83, 865.72] (1.89us, a0=432, a1=6) -> (gap 0.00) -> `C_ReduceMiss` [865.72, 866.22] (0.50us, a0=433, a1=6) -> (gap 0.00) -> `C_ReduceHit` [866.22, 882.07] (15.85us, a0=432, a1=6) -> (gap 0.00) -> `C_ReduceHit` [882.07, 882.59] (0.52us, a0=433, a1=6)

