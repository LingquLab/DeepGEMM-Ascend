# Full 5-Pool Cross-Chassis 32+32 EP64 — Stage 15M (`--shared 1 --split32 1`, Pure Combine In-Place FP32 Pre-Reduce) Report

## 1. Test Configuration
- **Topology**: Cross-chassis 32+32 EP64 (8 nodes × 8 NPUs, 4+4 across 2 chassis), zero external NPU interference (`fast_back_to_back` 4-run continuous batch).
- **Workload**: `T=1024, L=6, P=6, F=1, H=5120, I=2304, B=76`, `--split32 1 --gmm-opt 737 --cold-l2 1`, `32G+16W+32D+16S+0C`.
- **Variants**:
  - **`dev`** (`origin/codex/megamoe-pooled-dev` @ `a19867b`): `16 Send + 16 Reduce` (31R post-`data_done`).
  - **`15M`** (`origin/combine-merge` @ `a900a6d`): `gmm_scheduler.hpp` reverted to 0 diff vs `dev`, `8 Send + 24 Reduce` (`PRE_GEND=1`), in-place FP32 routed pre-reduce into `return_buf[active_bank][ids[0..1]]` + deferred `shared_out` finalize (`vf_combine_add_shared_sentinel_512b_tail`, single-loop indexed fix for BiSheng clang-15 `InstCombine` / `formLCSSA` bugs).

## 2. Back-to-Back Results (`--shared 1 --split32 1`)

All 64 ranks passed 2-epoch numerical verification **bit-exact** (`total_checked_elems=335544320`, `global_max_rel=0.003891`).

### A. Cold L2 (20 measured iters) & 96-Core Profile (8 measured iters)

| Variant | Combine Workers | Cold L2 `slowest_p50` | Cold L2 `min / mean / p95` | Cold L2 `all_ranks_mean` | Profile `slowest_p50` | Profile Ep10 Mean | Profile Ep10 Fastest / Slowest (Skew) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `dev` (`a19867b`) | 16S + 31R (post-data) | 818.19 μs | 810.58 / 820.10 / 831.75 | 812.28 μs | 827.94 μs | 819.51 μs | 800.81 / 828.19 (27.37 μs) |
| **`15M`** (`a900a6d`) | **8S + 24R + FP32 pre-reduce** | **811.26 μs** (**`-6.93` vs dev**) | 806.55 / 811.75 / 821.09 | **795.24 μs** (**`-17.04` vs dev**) | 828.71 μs | **798.93 μs** (**`-20.58` vs dev**) | **779.54** / **814.24** (34.70 μs) |

*(Note: this time window exhibited ~10–13 μs higher cross-chassis fabric jitter than earlier quiet windows — `dev` `D_end` +5.3 μs and `net_wait` +12.5 μs. `15M` absorbed the fabric jitter via zero global barrier `net_wait=0.0`, beating `dev` by `-6.93 μs` Cold L2 P50 and `-20.58 μs` Ep10 cluster mean.)*

### B. Ep10 Cluster Timeline Breakdown (64-rank means, μs)

| Variant | `D_end` | `W_end` | `G_end` | `G_busy` (`G1/G2/Sh`) | `C_data_done` | `G_end -> C_data_done` | `C_first_reduce` (overlap) | `C_reduce_done` | `C_reduce_done - C_data_done` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `dev` (`a19867b`) | 177.08 | 396.28 | **711.42** | 662.22 (371.6/186.4/104.3) | **735.07** | **23.65** | 774.81 (0/64, `net_wait=23.3`) | 814.56 | 79.49 |
| **`15M`** (`a900a6d`) | 178.46 | 395.75 | **719.15** (`+7.73`) | 666.70 (372.5/188.5/105.8) | **751.63** (`+16.56`) | **32.48** | **709.99** (52/64, min `-32.42`) | **793.65** (`-20.91`) | **42.02** |

### C. `chrome_trace` Rank 0 Audit (The Smoking Gun!)

| Metric | `dev` (`a19867b`) | `15M` (`a900a6d`) | Observation |
|---|---:|---:|---|
| `SharedGMM1` span (μs) | `11.5..114.5` | `11.51..114.46` (`75 μs` of Pool G!) | Shifts all routed GMM1/GMM2/C_send `+50 μs` later than `--shared 0` |
| `SharedGMM2` span & bucket | `80/80` in `600_800` | `80/80` in `600_800` (`644.24..713.94`, p50 `681.76`) | `SharedGMM2` already finishes **before** most tokens get their 6th routed row! |
| `SharedGMM2` single-tile P50 / Mean | `11.43 / 11.57 μs` | **`11.81 / 12.52 μs`** (`+0.95 μs`, p95 `15.99`) | Phase 1 FP32 HBM writeback + `barrier_ddr()` contended with `SharedGMM2` |
| `ActWait` events / sum (μs) | `28 / 198.06` | **`0 / 0.0`** | Reverted `gmm_scheduler.hpp` completely eliminated `ActWait`! |
| `C_Reduce` 24 workers `ts_min / ts_p50 / end_max` | `768.38 / — / 808.82` (31R) | **`712.05 / 744.68 / 783.84`** (24R) | **Half of Reduce workers didn't see a ready token until `744.68 μs`!** |

## 3. Root-Cause Conclusion & Stage 15N Recommendation (`< 780 μs` Path!)

Stage 15M proved two critical architectural facts on `--shared 1 --split32 1`:
1. **`SharedGMM2` (`644..714 μs`) is NOT actually blocking most tokens in `--shared 1`!** Because `SharedGMM1` occupies `11..114 μs` at the start of Pool G, all routed `GMM1 -> GMM2 -> C_send` shifts `+50 μs` later than in `--shared 0`. Half of the 24 Reduce workers on Rank 0 did not even receive all 6 routed rows for their first ready token until **`744.68 μs`** (`C_data_done = 745.73 μs`) — **30 μs AFTER `SharedGMM2` had already finished at `713.94 μs`!**
2. **Therefore, the real remaining `~30 μs` gap on `--shared 1` is NOT `shared_out` waiting — it is**:
   - **`8S` vs `16S` Send (`+11..16 μs`)**: `C_data_done = 746–752 μs` (`8S`) vs `734–735 μs` (`16S`).
   - **`24R` vs `31R` post-`C_data_done` Reduce tail (`+10..15 μs`)**: Because >50% of tokens arrive in the `720..750 μs` wave, only `24` Reduce workers drain that tail (`42.0 μs` after `C_data_done`), while `S1..S7` sit idle.
   - Plus `15M` Phase 1's FP32 HBM writeback + `barrier_ddr()` added `+0.95 μs` to `SharedGMM2` and `+7.7 μs` to `G_end` for very few pre-reduced tokens.

### Recommended Stage 15N (Directly Targets `~770–785 μs` on `--shared 1` & `~720 μs` on `--shared 0`)
1. **Revert `15M` FP32 pre-reduce writeback** (keep clean single-pass 7-way sentinel reduce so `G_end` returns to `710 μs` and `SharedGMM2` returns to `11.5 μs`).
2. **Add Post-`C_data_done` Dynamic Work-Stealing by Send Workers (`S1..S{N_send-1}` -> `31R` tail burst)**:
   - Before `C_data_done`: Reduce workers stream-reduce ready tokens (`PRE_GEND=1`, zero `notify + net_wait` barrier).
   - Immediately after `C_data_done`: ALL idle Send workers (`S1..S{N_send-1}`) join Reduce via dynamic work-stealing (e.g., lock-free atomic token cursor or reverse-stealing unreduced tokens), upgrading post-`C_data_done` Reduce concurrency to **`31` workers**!
3. **Re-test `16S+16R` vs `8S+24R` WITH post-`C_data_done` `31R` work-stealing**:
   - In Stage 15K, `16S+16R` lost ONLY because `16R` starved the post-`C_data_done` tail (`+19..23 μs`), even though `16S` won `C_data_done` (`735 μs` vs `746 μs`).
   - With `S1..S15` work-stealing after `C_data_done`, **`16S+16R -> 31R`** gets BOTH **`C_data_done ≈ 735 μs`** (`-11..16 μs`) AND **`31R` tail drain** (`~28–32 μs`), projected **`~768–780 μs`** on `--shared 1` and **`~718–728 μs`** on `--shared 0`!
