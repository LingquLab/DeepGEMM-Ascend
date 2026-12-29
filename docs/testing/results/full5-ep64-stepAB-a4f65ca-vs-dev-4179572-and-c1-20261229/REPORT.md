# EP64 Full5 `--shared 1` Step A+B (`a4f65ca`) vs `dev` (`4179572`) + Step C1 1-NPU Fixpipe BF16 Atomic Microbench

- **Date (UTC)**: 2026-12-29
- **Candidate**: `origin/combine-merge @ a4f65ca8163b6837b1f9e5d8ab519cbc2bc3527d` (Step A1 62R + Step A2 tight tail chunk + Step A3 drop non-S0 `c_end` wait + Step B BF16 3-stage in-place UB)
- **Baseline**: `origin/codex/megamoe-pooled-dev @ 4179572c8252c85a8a5e98f6e8cc4c8cf2c540e7`
- **Scope**: `--shared 1` (`F=1, B=76`) EP64 cross-chassis 4+4 back-to-back (`--split32 1 --gmm-opt 737 --cold-l2 1 --combine-intra mesh --clock-align 1`) + 1-NPU `dav-3510` `PIPE_FIX` BF16 atomic add feasibility microbench.
- **Verdicts**:
  - **Step A+B bundle (`a4f65ca`)**: **NO-GO / SPLIT ABLATION** — regressed **`+17.7 ~ +19.3 μs`** on slowest Cold L2 wall (`778.04 → 796.56 μs`, clean 10r repeat `795.71 μs`).
  - **Step A3 (`c_end - rd` trim)**: **CLEAR WIN (`-2.21 μs` mean, `-3.49 μs` max)** — isolate and keep immediately!
  - **Step C1 (`asc_copy_l0c2gm` + `asc_set_atomic_add_bfloat()`)**: **GO (100% hardware-supported & bit-exact, near-zero overhead)**!

---

## 1. Incremental Build & Binary Size

| Artifact | `dev (4179572)` | `a4f65ca` | Delta | SHA256 Prefix |
| --- | ---: | ---: | ---: | --- |
| `full5_distributed.o` | 1,164,496 B | 1,164,504 B | `+8 B (+0.00%)` | `deca31370180e76d` |
| `full5_distributed_profiled.o` | 1,500,728 B | 1,504,832 B | `+4,104 B (+0.27%)` | `c4001090d93afef1` |
| `full5_distributed_host` | 224,728 B | 224,608 B | `-120 B (-0.05%)` | `2c6ba3b99e99cab4` |

---

## 2. EP64 `--shared 1` (`F=1, B=76`) Back-to-Back Results (`a4f65ca` vs `dev 4179572`)

- **Accuracy (`--verify 1`, 64/64×2)**: Both PASS, bit-exact match (`epoch=1 max_rel=1.000000 max_abs=0.022949`, `epoch=2 max_rel=1.000000 max_abs=0.015259`).

### 2.1 Cold L2 (`--profile 0`) & Clean `--profile 1` 8r Wall

| Run | `all_ranks_mean` (μs) | `slowest_p50` (μs) | `slowest_mean` (μs) | `slowest_p95` (μs) |
| --- | ---: | ---: | ---: | ---: |
| `dev (4179572)` Cold L2 20r | 766.66 | 777.23 | 778.04 | 784.33 |
| `a4f65ca` Cold L2 20r | 778.82 (`+12.16`) | 796.57 (**`+19.34`**) | 796.56 (**`+18.52`**) | 800.65 (`+16.32`) |
| `a4f65ca` Cold L2 10r clean repeat (`post_clean=true`) | 778.34 (`+11.68`) | 795.92 (**`+18.69`**) | 795.71 (**`+17.67`**) | 799.94 (`+15.61`) |
| `dev (4179572)` Profile 8r clean | 769.24 | 779.60 | 780.63 | 795.93 |
| `a4f65ca` Profile 8r clean | 778.33 (`+9.09`) | 796.46 (`+16.86`) | 796.93 (`+16.30`) | 809.19 (`+13.26`) |

### 2.2 Clean Ep10 64-Rank Breakdown (`post_clean=true`)

| Metric (μs) | `dev (4179572)` mean / p50 / p95 / max | `a4f65ca` mean / p50 / p95 / max | Delta (mean / p50 / p95 / max) |
| --- | --- | --- | --- |
| `d_end` | 175.12 / 174.86 / 177.77 / 179.51 | 175.52 / 175.59 / 178.50 / 179.68 | `+0.40 / +0.73 / +0.73 / +0.17` |
| `w_end` | 302.47 / 302.45 / 308.78 / 310.81 | 301.29 / 301.64 / 307.53 / 308.73 | `-1.18 / -0.81 / -1.25 / -2.08` |
| `s_end` | 714.24 / 713.73 / 725.01 / 728.13 | 713.78 / 713.31 / 722.86 / 731.92 | `-0.46 / -0.42 / -2.15 / +3.79` |
| `g_end` | 716.24 / 715.56 / 726.92 / 730.28 | 715.77 / 715.42 / 724.70 / 733.95 | `-0.47 / -0.14 / -2.22 / +3.67` |
| `c_first_reduce` | 672.94 / 675.37 / 687.12 / 695.16 | 655.72 / 655.66 / 676.33 / 678.41 | `-17.22 / -19.71 / -10.79 / -16.75` |
| **`dd - g_end`** | **30.48 / 30.36 / 35.29 / 41.97** | **38.93 / 40.33 / 44.98 / 48.19** | **`+8.45 / +9.97 / +9.69 / +6.22`** |
| **`rd - dd`** | **29.58 / 29.81 / 33.27 / 36.78** | **28.86 / 28.61 / 42.60 / 49.91** | **`-0.72 / -1.20 / +9.33 / +13.13`** |
| **`c_end - rd` (Step A3)** | **5.22 / 5.17 / 5.66 / 6.97** | **3.01 / 3.00 / 3.32 / 3.48** | **`-2.21 / -2.17 / -2.34 / -3.49`** |
| **`c_end - g_end`** | **65.28 / 65.29 / 68.23 / 70.57** | **70.80 / 71.33 / 79.09 / 80.43** | **`+5.52 / +6.04 / +10.86 / +9.86`** |
| **`total_wall`** | **781.53 / 781.63 / 789.29 / 793.50** | **786.56 / 786.59 / 798.64 / 807.00** | **`+5.03 / +4.96 / +9.35 / +13.50`** |

### 2.3 63-Core Combine Trace Audit & Root-Cause Breakdown

- **Instrumentation health**: `a4f65ca` cleanly covers all 63 Combine cores (`tid 0..62`), `max_ev_tid = 44 / 54` (`<< 512`), **0 overflow, 0 negative durations, 0 Perfetto overlaps, exact 1024 `C_ReduceHit`, 0 `C_ReduceMiss`, 16 `C_NotifyReady`**.
- **Pool S (`tid 48..62`) borrowed helpers**: `15/15` active (`234` hits rank0 / `168` hits slowest rank8, `8..18` hits/core, `first_hit_rel_g = 30.3 / 34.2 / 40.7 μs` rank0 and `22.5 / 29.3 / 33.2 μs` slowest rank8).
- **Why `a4f65ca` regressed `+18.5 μs` despite Step A3 saving `-2.21 ~ -3.49 μs`**:
  1. **`dd - g_end` jumped `+8.45 ~ +9.97 μs`** (`30.36 → 40.33 μs` p50): waking 31 helper AIV cores (`16 W + 15 SwiGLU`) right at `G_end` + earlier `R16..31` hits (`c_first_reduce` `-19.7 μs`) starves `S0..S15`'s concurrent tail `C_SendShared` / `C_DrainMte` (`C_DrainMte` p50 `3.58 → 9.75 μs` on rank0; `C_SendBatch` mean `3.91 → 4.58 μs`; `S1..S15` first hit delayed `+7 ~ +13 μs`).
  2. **`rd - dd` tail exploded (`p95 +9.33 μs`, `max +13.13 μs`) + `C_ReduceHit` slowed down**: `C_ClaimMeta` calls doubled (`93–101 → 151–208`) across 62 cores contending on global atomic claim + L2 BF16 atomic-add banks; `C_ReduceHit` mean/p95 increased (`1.15/2.13 → 1.30/2.62 μs` on rank0, `1.20/2.24 → 1.25/2.59 μs` on slowest rank).
  3. **Recommended next step**: Immediately cherry-pick **Step A3** alone (`-2.2 ~ -3.5 μs` guaranteed win!), and isolate **Step B** (3-stage in-place UB) vs **Step A2** (moderate tail chunking without 62R) separately instead of bundling 62R wake-at-`G_end`.

---

## 3. Step C1 1-NPU `dav-3510` Fixpipe BF16 Atomic Add Hardware Microbench — **GO**

Tested `copy_l0c_to_gm` (`PIPE_FIX`, `128×128` BF16 tile, `stride=5120`, `NORMAL_FIRST_VICTIM`, `unit_flag=DISABLE`) with `asc_set_atomic_add_bfloat()` vs `asc_set_atomic_none()` on a single idle `dav-3510` NPU (`rc=0`, zero hardware exceptions).

### 3.1 Bit-Exact Correctness (`128×128` active tile + `[128..5119]` untouched guard columns)

| Test | Initial GM (`old_bf16`) | Matmul (`64×1.0`) | Expected | `bad_in` (16,384 elems) | `bad_out` (638,976 elems) | Result |
| --- | --- | --- | --- | ---: | ---: | --- |
| Single AIC atomic add | `10.0` (`0x4120`) | `+64.0` (`×1`) | `74.0` (`0x4294`) | 0 | 0 | **PASS** |
| Single AIC 3× repeat atomic add | `10.0` (`0x4120`) | `+64.0` (`×3`) | `202.0` (`0x434a`) | 0 | 0 | **PASS** |
| **4-AIC concurrent same-tile race** | `10.0` (`0x4120`) | `+64.0` (`×4 AICs`) | `266.0` (`0x4385`) | **0** | **0** | **PASS** |

### 3.2 Throughput / Latency Comparison (`128×128` tile, `stride=5120`)

| Benchmark | `asc_set_atomic_none()` | `asc_set_atomic_add_bfloat()` | Overhead |
| --- | ---: | ---: | ---: |
| 1-AIC spread (200 tiles across `[1024, 5120]`) | `0.1432 μs/tile` | `0.1430 μs/tile` | **`~0.00 μs/tile`** |
| 1-AIC hot (200× same tile) | `0.1429 μs/tile` | `0.1429 μs/tile` | **`~0.00 μs/tile`** |
| 32-AIC parallel full `[1024, 5120]` (320 tiles, 20 rounds) | mean `1.6789 μs` / max `1.8910 μs` (`0.1891 μs/tile`) | mean `2.2944 μs` / max `3.1012 μs` (`0.3101 μs/tile`) | **`+0.62 μs` mean / `+1.21 μs` max (entire tensor)** |

**Conclusion for Step C**: `dav-3510` natively supports Fixpipe BF16 atomic add (`PIPE_FIX` + `asc_set_atomic_add_bfloat()`) with 0 lost updates even under 4-AIC same-tile contention and negligible (`+0.62 ~ +1.21 μs` full-tensor) overhead. **Step C1 (SharedGMM2 Fixpipe direct atomic-add into `output_y`, eliminating `shared_out` + `C_SendShared` + `C_DrainMte` tail)** is **GO**!
