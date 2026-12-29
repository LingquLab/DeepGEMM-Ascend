# EP64 Full5 `--shared 1` Step C1-Tail v2 (`6961c98`) Dual-Group Ablation — SUB-700 μs BREAKTHROUGH!

- **Date (UTC)**: 2026-12-29
- **Candidate**: `origin/codex/megamoe-pooled-wgs-v2-c1 @ 6961c982182ece998b7f1c11aaa508e2f0baa18e` (`gmm_scheduler.hpp` SHA256 `a951ff0a...`)
- **Baselines**: `PR #29 (10e5e78)` & `A3+C1 (0f91142)`
- **Config**: EP64 cross-chassis 4+4, `--tokens 1024 --local-experts 6 --shared 1 --split32 1 --w-rotate 8 --send-order flat --cold-l2 1 --combine-intra mesh --clock-align 1` (`post_clean=true`, 0 spikes across all 4 runs!)
- **Verdict**: **GO FOR PR (with `demote_shared` OFF by default!)** — Pure `SharedGMM2` strict tail (`3187401187`, where `bit 12 = 0`!) shatters 700 μs to **`all_ranks_mean = 693.92 μs` (`-10.28 μs` vs PR #29!)** / **`slowest_p50 = 703.38 μs` (`-7.71 μs`!)** and slashes Combine exposed time `C_end - G_end` from `71.50 μs → 55.89 μs` (**`-15.61 μs`**)!

---

## 1. Critical Bit-12 Polarity Discovery!

- PR #29 default `--gmm-opt 3187397091` = **`0xBDFB11E3` ALREADY HAS `bit 12 (0x1000 = 4096) == 1`**!
- Adding `4096` (`3187401187` = **`0xBDFB21E3`**) carried out of bit 12 into bit 13, turning **`bit 12 == 0` (`demote_shared = false`)**!
- Therefore:
  - **Group 1 (`3187397091`, `bit 12 = 1`) actually ran `demote_shared = ON`** → deferred some `SharedGMM1` blocks to `623–645 μs`, inflating `g_end` by `+25.3 μs` (`646.1 → 671.4 μs`) and regressing overall wall (`706.01 / 713.07 μs`) even though `dd - g` fell to `+4.33 μs`.
  - **Group 2 (`3187401187`, `bit 12 = 0`) actually ran `demote_shared = OFF` (pure `SharedGMM2` strict tail only)** → `SharedGMM1` finished cleanly at `95–105 μs` hiding Dispatch, `Routed GMM2` finished **`~30 μs` earlier** (`609.3 μs` vs `639.7 μs`), and `SharedGMM2` (`26.7 μs`) ran strictly at `[595.4, 638.8]` / `[617.2, 656.6]`!

---

## 2. Build, Accuracy & Cold L2 20r Comparison (All 0 Spikes, `post_clean=true`)

- **Build**: `full5_distributed.o` `1,338,248 B` (`+4,096 B` vs `6209099`, 57.7s); `full5_distributed_profiled.o` `1,682,776 B` (`+4,096 B`, 60.5s).
- **Accuracy (`--verify 1`, 64/64×2)**: Both Group 1 & Group 2 **PASS bit-exact identical** (`ep1 max_rel=1.000000 max_abs=0.022949`, `ep2 max_rel=1.000000 max_abs=0.015259`).

| Variant | `gmm-opt` (`bit 12`) | `all_ranks_mean` | `slowest_p50` | `slowest_mean` | `slowest_p95` | Delta vs `PR #29` |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| `PR #29 (10e5e78)` | `3187397091` (unused) | 704.20 μs | 711.09 μs | 711.01 μs | 713.17 μs | baseline |
| `A3 + C1 (0f91142)` | `3187397091` (unused) | 700.08 μs | 707.72 μs | 708.05 μs | 711.10 μs | `-4.12 / -3.37 / -2.96 μs` |
| `6961c98 Group 1` (`demote_shared=ON`) | `3187397091` (`bit12=1`) | 706.01 μs | 713.07 μs | 713.72 μs | 724.55 μs | `+1.81 / +1.98 / +2.71 μs` |
| **`6961c98 Group 2` (`demote_shared=OFF`, pure `SharedGMM2` tail)** | **`3187401187` (`bit12=0`)** | **`693.92 μs`** | **`703.38 μs`** | **`703.80 μs`** | **`723.85 μs`** | **`-10.28 / -7.71 / -7.21 μs`!!** |

- **Profile 8r (0 spikes)**:
  - `PR #29`: `706.52 / p50 713.33 / mean 717.18 / p95 737.09 μs`
  - **`6961c98 Group 2` (`demote_shared=OFF`)**: **`695.93 (-10.59) / p50 705.24 (-8.09) / mean 705.71 (-11.47) / p95 712.98 (-24.11) μs`**!

---

## 3. Clean Ep10 64-Rank Breakdown & Pool G Exact Spans

| Ep10 64-Rank Metric (μs) | `PR #29 (10e5e78)` | `A3+C1 (0f91142)` | `6961c98 G1 (demote ON)` | **`6961c98 G2 (demote OFF)`** | Delta (`G2 - PR #29`) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `total_wall` mean / p50 / max | 712.99 / 712.49 / 729.34 | 708.08 / 708.20 / 716.23 | 713.51 / 714.14 / 723.17 | **701.98 / 701.97 / 710.97** | **`-11.01 / -10.52 / -18.37`** |
| `g_end` mean / p50 | 641.49 / 641.41 | 642.04 / 641.60 | 671.41 / 670.35 | 646.10 / 644.97 | `+4.61 / +3.56` |
| `g_shared` mean | 89.11 | 88.63 | 86.53 | 88.78 | `-0.33` |
| **`dd - g_end` mean / p50** | 44.25 / 44.11 | 42.54 / 41.80 | 4.33 / 5.76 | **30.98 / 30.82** | **`-13.27 / -13.29`** |
| `rd - dd` mean / max | 22.16 / 40.80 | 20.26 / 28.82 | 35.11 / 44.18 | **22.22 / 26.88** | `+0.06 / -13.92` |
| `c_end - rd` mean / max | 5.08 / 5.56 | 3.24 / 3.69 | 2.66 / 2.96 | **2.68 / 3.04** | **`-2.40 / -2.52`** |
| **`c_end - g_end` mean / p50 / max** | **71.50 / 71.21 / 84.47** | **66.04 / 65.58 / 74.19** | **42.11 / 42.97 / 56.37** | **55.89 / 55.73 / 68.21** | **`-15.61 / -15.48 / -16.26`** |

### Pool G (`pid=2`) Event Spans (`[min_ts, max_end]`, `sum_per_32aic`)

| Trace | `SharedGMM1` (72 tiles) | `Routed GMM1` (432 tiles) | `Routed GMM2` (480 tiles) | `SharedGMM2` (80 tiles) |
| --- | --- | --- | --- | --- |
| `0f91142` rank0 | `[10.0, 94.8]` (`61.0`) | `[70.3, 579.2]` (`346.4`) | `[181.4, 639.7]` (`164.4`) | `[542.8, 638.6]` (`26.8`) |
| `G1 (demote ON)` rank0 | `[10.5, 623.4]` (`58.6`) | `[58.1, 576.2]` (`346.3`) | `[178.9, 608.0]` (`164.2`) | `[593.8, 658.4]` (`27.2`) |
| `G1 (demote ON)` slow r58 | `[16.5, 645.4]` (`61.4`) | `[67.0, 579.8]` (`346.4`) | `[179.3, 621.7]` (`164.7`) | `[612.5, 672.8]` (`27.8`) |
| **`G2 (demote OFF)` rank0** | **`[9.6, 95.1]` (`61.2`)** | **`[67.0, 562.2]` (`347.4`)** | **`[180.1, 609.3]` (`164.2`)** | **`[595.4, 638.8]` (`26.7`)** |
| **`G2 (demote OFF)` slow r30** | **`[17.9, 104.8]` (`64.3`)** | **`[75.2, 598.2]` (`346.8`)** | **`[186.1, 620.5]` (`163.9`)** | **`[617.2, 656.6]` (`27.1`)** |

- **All 4 traces**: 48 tids, **0 overflow (`max_ev = 49..53`), 0 negative durations, 0 Perfetto overlaps, exact 1024 `C_ReduceHit`, `C_SendShared = 0`**!
- **Action Item**: Disable `demote_shared` in `run_gmm_spsc_1w_dispatcher_worker` (do not bind it to `bit 12` which is already set in `3187397091`) so the default `--gmm-opt 3187397091` gets the **pure `SharedGMM2` strict tail** (`693.92 μs` all_ranks_mean / `703.38 μs` slowest_p50 / `55.89 μs` Combine exposed time)!
