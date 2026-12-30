# MegaMoE Pooled Full5 `dev @ 074482c` (PR #32 + PR #34 + PR #35 Combo) EP64 Validation Report

## 1. Executive Verdict — ALL-TIME RECORD & ZERO-CONFLICT MERGE PASS (`678.89 us` `--shared 1`, `669.69 us` `--shared 0`)
- **Commit**: `origin/codex/megamoe-pooled-dev @ 074482c6e15df53d410526359e26f63b7d049234` (PR #32 Wave-0 SharedGMM1 Scheme B + PR #34 Combine Prebuild/RO-0SO/Opt1 + PR #35 flag migration to `run.flags` bits 26..28).
- **Build Artifacts** (`BLOCK_M=128`, `BLOCK_N=512`, 3-node parallel):
  - `full5_distributed.o = 1,380,888 B` (`60.82 s`)
  - `full5_distributed_profiled.o = 1,754,552 B` (`63.98 s`)
  - `full5_distributed_host = 224,968 B` (`15.02 s`)
- **Correctness**:
  - `p0_combo_sh1_cold` (`--shared 1`, `flags=0x1c25f9c4`): **64/64 ranks x 2 epochs strict bit-exact PASS** (`335,544,320` elems x 2).
  - `p2_combo_sh0_cold` (`--shared 0`, `flags=0x1c2599c4`): **64/64 ranks x 2 epochs strict bit-exact PASS** (`335,544,320` elems x 2, `max_rel=0.003891`, `max_abs=0.007812`).
  - All 5/5 stages (**88/88 iterations**) **0-glitch clean**.
- **Additive Synergy Confirmed (Zero Bit Conflict)**:
  - **P0 (PR #32 + PR #34 combo, `--shared 1`)**: **`678.89 us` `all_ranks_mean` / `687.80 us` `slowest_p50` / `688.10 us` `slowest_mean` / `692.00 us` `slowest_p95`** (first time ever sub-680 us on `--shared 1`!).
  - **PR #34 stacked on PR #32 (`P0` vs `P1`)**: **`-6.85 / -5.57 / -5.11 / -5.65 us`**!
  - **PR #32 stacked on PR #34 (`P0` vs `P3`)**: **`-3.06 / -2.75 / -2.51 / -1.74 us`**!
  - **P2 (combo, `--shared 0`)**: **`669.69 us` `all_ranks_mean` / `678.50 us` `slowest_p50`** (new `--shared 0` mean record!).

## 2. Test Configuration
- Topology: 8 nodes x 8 NPUs = 64 ranks (Ascend950DT V120, `world=64`), all 8 nodes idle pre/post.
- Fixed args: `--tokens 1024 --local-experts 6 --topk 6 --hidden 5120 --intermediate 2304 --split32 1 --w-rotate 8 --send-order flat --cold-l2 1 --combine-intra mesh --clock-align 1 --clock-align-mode each --clock-align-lead-us 200000` (`32G+16W+32D+16S+0C`).

## 3. Clean 0-Glitch Cold L2 (20 Measured Iterations) 2x2 Matrix
| Stage | `--shared` | `--gmm-opt` | `flags` | PR #32 | PR #34 | Verify (64r x 2) | `all_ranks_mean` (us) | `slowest_p50` (us) | `slowest_mean` (us) | `slowest_p95` (us) | `iter_max` Range (us) |
|---|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| **`p0_combo_sh1_cold`** | **1** | `3187397091` | **`0x1c25f9c4`** | **ON** | **ON** | **PASS** | **678.89** | **687.80** | **688.10** | **692.00** | **`[685.26, 692.00]`** |
| `p3_pr34_only_sh1_cold` | 1 | `3187398627` | `0x1c25f9c4` | OFF | ON | — | 681.95 | 690.55 | 690.61 | 693.74 | `[688.15, 693.74]` |
| `p1_pr32_only_sh1_cold` | 1 | `3187397091` | `0x25f9c4` | ON | OFF | — | 685.74 | 693.37 | 693.21 | 697.65 | `[689.73, 697.65]` |
| **`p2_combo_sh0_cold`** | **0** | `3187397091` | **`0x1c2599c4`** | ON | **ON** | **PASS** | **669.69** | **678.50** | 679.74 | 693.05 | `[674.83, 693.05]` |

## 4. P0 Profile 8r & Ep10 Trace Audit (`p0_combo_sh1_prof`, 8/8 0-Glitch, 0 Overflow / 0 Negative / 0 Overlaps)
- **Profile 8r Summary**: `all_ranks_mean = 678.50 us`, `slowest_p50 = 686.86 us`, `slowest_mean = 688.15 us`, `slowest_p95 = 698.61 us` (`iter_max_rng = [683.32, 698.61]`).
- **Ep10 64-Rank Summary**:
  - `wall`: mean **`686.09`** (p50 `686.01`, min **`679.26`**, max `696.71`)
  - `d_end`: mean `169.05` (p50 `168.98`)
  - `w_end`: mean **`474.56`** (p50 `469.42`, `-6.93 us` vs pre-PR #32 `481.49`)
  - `g_end`: mean **`646.42`** (p50 `645.84`, min `636.64`, `-2.16 us` vs pre-PR #32 `648.58`)
  - `c_first`: mean `611.08` (p50 `611.98`)
  - **`dd - g_end`**: mean **`17.52`** (p50 `17.42`, min **`1.62`**)
  - `rd - dd`: mean `19.52` (p50 `19.19`)
  - `c_end - rd`: mean **`2.63`** (p50 `2.62`)
  - **`c_end - g_end`**: mean **`39.67`** (p50 `39.79`, min **`25.51`**)
- **Per-Core Trace Verification (`rank0` / `slowest rank62`)**:
  - **PR #32 Proof (`SharedGMM1`)**: `min_ts = 5.7 / 5.9 us` (vs `9.7 / 7.4 us` pre-PR #32, `-4.0 us` earlier start!), `max_end = 90.3 / 92.2 us` (vs `95.7 us`), `sum32 = 59.7 / 60.5 us`.
  - **PR #34 Proof (Combine)**:
    - `C_SendBatch` p50 = **`1.52 / 1.45 us`** (`FM` **`1.47 / 1.45 us`**, `NonFM` **`1.54 / 1.45 us`** — zero FM lag!).
    - `last_send - GMM2_end` = **`14.83 / 13.52 us`**.
    - `C_TailWait` p50 = `1.01 / 0.92 us`, `C_DrainMte` p50 = `2.20 / 1.80 us`.
