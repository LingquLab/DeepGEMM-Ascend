# EP64 Full5 `--shared 1` Tail 1-by-1 & 1W SPSC 2-Block Lookahead Ablation (`cf4242c`)

- **Branch / Commit**: `codex/megamoe-pooled-w-tail-alt @ cf4242cb27591305c114b3f4eca56424b1a56229` (base `3f82a0d`)
- **Changed Files (SHA256 verified)**:
  - `deep_gemm/include/deep_gemm/megamoe_pooled/weights/engine.hpp`: `4266afc2fc7b072d9fca3e86440cd765028a56957628daf6b178b189adc0ab8f` (`bit 13 = 8192` tail-pair `e4,e5` 1-by-1)
  - `deep_gemm/include/deep_gemm/megamoe_pooled/gmm/gmm_scheduler.hpp`: `7f1dc91f1035cfa5fb5395806cacb19aa1242f6fd8646d5bb861768f63c949ee` (`bit 9 = 512` burst `3->1`, `bit 10 = 1024` 2-block lookahead)
- **Binary Size**: `full5_distributed.o = 1,342,744 B` (`+4,096 B` ELF page), `full5_distributed_profiled.o = 1,704,104 B` (`+0 B`).
- **Config**: `world=64 (8x8)`, `T=1024`, `L=6`, `P=6`, `F=1`, `H=5120`, `I=2304`, `B=76`, `flags=0x25f9c4`, `combine_intra=mesh`, `cold_l2=1`.
- **Verification**: Group A (`3187406307`) `--verify 1` 64/64 x 2 epochs **bit-exact PASS** (`ep1 max_abs=0.022949`, `ep2 max_abs=0.015259`, 0 deadlock).

## 1. 0-Glitch Cold L2 20r Ablation (100/100 clean measured iterations on identical 8-node cluster)

| Group | `--gmm-opt` | Mode | `all_ranks_mean` | `slowest_p50` | `slowest_mean` | `slowest_p95` | `iter_max` Range | Delta vs `g0` (`all / p50 / mean`) |
|---|---|---|---:|---:|---:|---:|---|---|
| **Group B (WINNER)** | `3187405283` (`\| 8192`) | Tail-pair `e4,e5` 1-by-1 only | **686.21** | **693.65** | **693.48** | **697.48** | `[689.84, 697.48]` | **`-0.61 / -0.83 / -1.13 us`** |
| Group C | `3187405795` (`\| 8192 \| 512`) | Tail-pair + burst `3->1` | 686.72 | 694.06 | 694.26 | 697.48 | `[691.58, 697.48]` | `-0.10 / -0.42 / -0.35 us` |
| **Group 0 (Base)** | `3187397091` | Default 2-pair | 686.82 | 694.48 | 694.61 | 698.59 | `[691.46, 698.59]` | baseline |
| Group A | `3187406307` (`\| 8192 \| 1024`) | Tail-pair + 2-block lookahead | 701.53 | 716.16 | 716.37 | 724.73 | `[711.41, 724.73]` | `+14.71 / +21.68 / +21.76 us` |
| Group D | `3187406323` (`\| 8192 \| 16 \| 1024`) | `e2..e5` 1-by-1 + 2-block lookahead | 702.20 | 716.38 | 716.94 | 724.24 | `[711.67, 724.24]` | `+15.38 / +21.90 / +22.33 us` |

## 2. Profile 8r (0-Glitch) & Ep10 64-Rank / Trace Tail Audit (0 overflow, 0 neg, 0 overlaps)

| Metric (us) | `g0_base` (`3187397091`) | **`gb_tail` (`3187405283`)** | **`ga_smooth` (`3187406307`)** |
|---|---:|---:|---:|
| Profile 8r `all_ranks_mean / slowest_p50` | `688.04 / 694.53` | **`687.66 / 694.25`** | `704.33 / 720.09` |
| Ep10 `w_end` (64r mean / p50) | `482.75 / 473.96` | `483.76 / 476.04` (`+1.01`) | `480.89 / 481.12` (`-1.86`) |
| Ep10 **`g_end`** (64r mean / p50 / max) | `645.81 / 644.86 / 662.47` | `646.84 / 646.33 / 660.29` | **`684.51 / 687.60 / 706.05` (`+38.70`)** |
| Ep10 `c_first_reduce` (64r mean) | `613.08` | `614.16` | **`593.87` (`-19.21`)** |
| Ep10 **`dd - g_end`** (mean / p50 / min) | `31.26 / 32.30 / 7.57` | `32.52 / 33.26 / 12.58` | **`5.39 / 2.41 / -9.87` (`-25.87`)** |
| Ep10 `rd - dd` (mean / p50) | `14.53 / 14.28` | **`12.49 / 12.94` (`-2.04`)** | `18.33 / 18.68` (`+3.80`) |
| Ep10 **`c_end - g_end`** (mean / p50 / min) | `48.46 / 48.56 / 30.99` | **`47.64 / 48.75 / 32.22` (`-0.82`)** | **`26.36 / 23.48 / 9.40` (`-22.10`)** |
| Trace `GMM2` last-50us tiles (`rank0 / slowest`) | `127 (26.5%) / 121 (25.2%)` | `125 (26.0%) / 124 (25.8%)` | **`80 (16.7%) / 30 (6.2%)`** |
| Trace `GMM2_end - GMM1_end` (`rank0 / slowest`) | `29.44 / 31.44` | `42.10 / 46.90` | `31.75 / 19.46` |
| Trace `last C_SendBatch - GMM2_end` (`rank0 / slowest`) | `+27.54 / +24.11` | **`+22.67 / +21.29`** | **`+20.49 / +17.66`** |
| Trace 32-AIC sum (`Shared1+GMM1+GMM2+Shared2`, `rank0 / slowest`) | `601.0 / 600.3` | `600.0 / 596.9` | **`597.9 / 603.0`** |

## 3. Root-Cause Diagnosis & Verdict

1. **`gb_tail` (`bit 13 = 8192`, pure tail-pair `e4,e5` 1-by-1) — CLEAN WIN (`-0.61 ~ -1.13 us`)**:
   - Successfully avoids full 1-by-1's `+16.2 us` `w_end` penalty (`483.76 vs 482.75 us`) while cutting `last C_SendBatch - GMM2_end` by `-2.8 ~ -4.9 us`, `rd - dd` by `-2.04 us`, and E2E Cold L2 across every percentile (`-0.61 / -0.83 / -1.13 / -1.11 us`).
2. **`ga_smooth` / `gd_e25` (`bit 10 = 1024`, 2-block lookahead) — NO-GO AS-IS, BUT PROVES `~20 us` COMBINE UPSIDE**:
   - Combine tail physics was **100% validated**: `GMM2` started `-47.5 us` earlier (`137.8 vs 185.3 us`), last-50us `GMM2` ratio plunged from `26.5% -> 16.7%` (slowest rank `6.2%`), **`dd - g_end` plummeted `-25.87 us` (`31.26 -> 5.39 us`)**, and **`c_end - g_end` plummeted `-22.10 us` (`48.46 -> 26.36 us`)**!
   - Why E2E regressed `+14.7 ~ +21.8 us`: 32-AIC Cube compute sum was unchanged/faster (`597.9 vs 601.0 us` on rank0), yet `g_end` exploded **`+38.70 us`** (`645.81 -> 684.51 us`, max `706.05 us`, creating `~101 us` of AIC idle bubbles vs `~41 us` baseline) because `inflight >= dom_cnt + 4` throttled the `1W SPSC` ring and starved AIC workers.
   - **Next high-leverage direction**: achieve earlier `GMM1/GMM2` interleaving without starving AIC (relax SPSC inflight throttle or prioritize ready `GMM2` blocks over `GMM1` strictly when `GMM2` is already ready, never stalling AIC when `GMM2` is not yet ready).
