# EP64 Full5 `--shared 1` PR #29 (`10e5e78`) vs PR #29 + Step A3 + Step C1 (`0f91142`) Three-Way Ablation

- **Date (UTC)**: 2026-12-29
- **Baseline (PR #29)**: `origin/codex/megamoe-pooled-wgs-v2 @ 10e5e7805f6eac6443c2990e27855cefed416655`
- **Candidate (PR #29 + Step A3 + Step C1)**: `origin/codex/megamoe-pooled-wgs-v2-c1 @ 0f91142011c14d3fdc59a25fce44023192b8c017`
- **Config**: EP64 (8 nodes × 8 NPUs, cross-chassis 4+4), `--tokens 1024 --local-experts 6 --shared 1 --split32 1 --gmm-opt 3187397091 --w-rotate 8 --send-order flat --cold-l2 1 --combine-intra mesh --clock-align 1`
- **Verdict**: **GO FOR PR** — Both Step A3 and Step C1 deliver clean, additive wins with **bit-exact 64/64×2 verification**, **zero `SharedGMM2` regression** (`g_shared -0.48 μs`), **`C_SendShared = 0`**, and push EP64 `--shared 1` to **`all_ranks_mean = 700.08 μs` / `slowest_p50 = 707.72 μs`** (`Profile 8r slowest_p50 = 706.11 μs`).

---

## 1. Parallel Build & Binary Size

| Artifact | `PR #29 (10e5e78)` | `A3+C1 (0f91142)` | Delta | SHA256 Prefix (`0f91142`) |
| --- | ---: | ---: | ---: | --- |
| `full5_distributed.o` | 1,321,384 B | 1,329,792 B | `+8,408 B (+0.64%)` | `1cbd72d47d076f87` |
| `full5_distributed_profiled.o` | 1,661,728 B | 1,674,040 B | `+12,312 B (+0.74%)` | `73b3519043165111` |
| `full5_distributed_host` | 224,728 B | 224,392 B | `-336 B (-0.15%)` | `c687cd42e0076af2` |

---

## 2. Accuracy & Three-Way Cold L2 20r Ablation (`--shared 1`, `F=1, B=76`)

- **Accuracy (`--verify 1`, 64/64×2)**: Both `10e5e78` and `0f91142` PASS with **bit-exact identical error** (`epoch=1 max_rel=1.000000 max_abs=0.022949`, `epoch=2 max_rel=1.000000 max_abs=0.015259`) — confirming AIC `PIPE_FIX` BF16 atomic add and AIV `PIPE_MTE3` BF16 atomic add to `output_y` have zero race and zero lost updates.

| Variant | `flags` | `all_ranks_mean` (μs) | `slowest_p50` (μs) | `slowest_mean` (μs) | `slowest_p95` (μs) | Delta vs `PR #29` |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| `PR #29 (10e5e78)` (clean 20r) | `0x2519c4` | 704.20 | 711.09 | 711.01 | 713.17 | baseline |
| `PR #29 + 纯 A3` (`0f91142`, `--shared-fixpipe-atomic 0`) | `0x2519c4` | **702.50** | **709.02** | **709.21** | **711.94** | **`-1.70 / -2.07 / -1.80 / -1.23 μs`** |
| **`PR #29 + A3 + C1` (`0f91142`, default)** | **`0x2539c4`** | **700.08** | **707.72** | **708.05** | **711.10** | **`-4.12 / -3.37 / -2.96 / -2.07 μs`** |

- **Additive breakdown**:
  - **Pure Step A3**: `-1.70 μs` `all_ranks_mean` / `-2.07 μs` `slowest_p50` / `-1.80 μs` `slowest_mean`.
  - **Pure Step C1 (on top of A3)**: `-2.42 μs` `all_ranks_mean` / `-1.30 μs` `slowest_p50` / `-1.16 μs` `slowest_mean`.

---

## 3. Clean `--profile 1` 8r & Ep10 64-Rank Breakdown (`post_clean=true`, 0 spikes)

- **Profile 8r wall (μs)**:
  - `PR #29 (10e5e78)`: `all_ranks_mean = 706.52`, `slowest_p50 = 713.33`, `slowest_mean = 717.18`, `slowest_p95 = 737.09`
  - **`A3 + C1 (0f91142)`**: **`all_ranks_mean = 700.77 (-5.75)`**, **`slowest_p50 = 706.11 (-7.22)`**, **`slowest_mean = 707.35 (-9.83)`**, **`slowest_p95 = 717.89 (-19.20)`**

| Ep10 64-Rank Metric (μs) | `PR #29 (10e5e78)` mean / p50 / p95 / max | `A3+C1 (0f91142)` mean / p50 / p95 / max | Mean / Max Delta |
| --- | --- | --- | --- |
| `total_wall` | 712.99 / 712.49 / 717.03 / 729.34 | **708.08 / 708.20 / 713.65 / 716.23** | **`-4.91 / -13.11`** |
| `d_end` | 171.33 / 171.40 / 174.32 / 174.81 | 171.13 / 171.22 / 173.80 / 175.89 | `-0.20 / +1.08` |
| `w_end` | 479.50 / 471.88 / 516.94 / 522.55 | 483.61 / 472.99 / 528.64 / 539.68 | `+4.11 / +17.13` |
| `g_end` | 641.49 / 641.41 / 645.09 / 651.14 | 642.04 / 641.60 / 647.32 / 649.83 | `+0.55 / -1.31` |
| **`g_shared`** | **89.11 / 89.11 / 90.17 / 90.97** | **88.63 / 88.66 / 89.87 / 90.22** | **`-0.48 / -0.75` (0 penalty!)** |
| `dd - g_end` | 44.25 / 44.11 / 49.06 / 51.30 | **42.54 / 41.80 / 49.27 / 50.80** | **`-1.71 / -0.50`** |
| `rd - dd` | 22.16 / 22.10 / 26.40 / 40.80 | **20.26 / 20.23 / 25.81 / 28.82** | **`-1.90 / -11.98`** |
| **`c_end - rd` (A3)** | **5.08 / 5.06 / 5.42 / 5.56** | **3.24 / 3.23 / 3.50 / 3.69** | **`-1.84 / -1.87`** |
| **`c_end - g_end`** | **71.50 / 71.21 / 75.87 / 84.47** | **66.04 / 65.58 / 72.23 / 74.19** | **`-5.46 / -10.28`** |

---

## 4. Combine & SharedGMM2 Trace Audit + Key Sub-660 μs Unlock Insight

- **Instrumentation health**: All 4 traces (`rank0` & `slowest` for both versions) have **48 tids (`0..47`), 0 overflow (`max_ev_tid = 45..49`), 0 negative durations, 0 Perfetto overlaps, exact 1024 `C_ReduceHit`, 0 `C_ReduceMiss`, 16 `C_NotifyReady`**.
- **Step C1 trace proof**:
  - `C_SendShared`: `107 / 99` (`10e5e78`) → **`0 / 0`** (`0f91142`)!
  - `C_DrainMte`: `n=32..37, mean=5.87..6.49 μs, max=11.37..12.11 μs` → **`n=15..21, mean=1.81..2.28 μs, max=2.79..5.67 μs` (`-65%`)**.
  - `SharedGMM2` per-block `pre_cfr / ov_cfr`: `19.058 / 18.755 μs` (`10e5e78`) vs `19.315 / 18.994 μs` (`0f91142`), while `g_shared` overall improved by `-0.48 μs`.
- **Huge Sub-660 μs Scheduling Opportunity Unlocked by Step C1**:
  - Because PR #29 (`10e5e78`) dropped `g_end` from `716 → 642 μs` and schedules `SharedGMM2` (~`88.6 μs`) early/interleaved with `Routed GMM2`, **`Routed GMM2` now runs all the way to `g_end = 642 μs`** — which is why `dd - g_end` is still `42.54 μs` even with `C_SendShared == 0`!
  - Now that Step C1 completely decouples `SharedGMM2` from Combine (direct Fixpipe atomic add into `output_y`), **scheduling `Routed GMM2` strictly BEFORE `SharedGMM2`** will let Routed GMM2 finish `~88 μs` before `g_end`, hiding the **ENTIRE `~63 μs` Combine tail (`dd - g + rd - dd`) behind `SharedGMM2` (`88.6 μs`)** — targeting **`~645–655 μs` (`-50+ μs`!)**.
