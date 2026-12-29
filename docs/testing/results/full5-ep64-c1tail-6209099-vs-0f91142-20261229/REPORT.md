# EP64 Full5 `--shared 1` Step C1-Tail (`6209099`) vs `0f91142` & PR #29 (`10e5e78`)

- **Date (UTC)**: 2026-12-29
- **Candidate (Step C1-Tail)**: `origin/codex/megamoe-pooled-wgs-v2-c1 @ 62090990cada25cb540ab68a1c20f669b5fd66bd`
- **Previous (A3 + C1)**: `0f91142011c14d3fdc59a25fce44023192b8c017`
- **PR #29 Baseline**: `10e5e7805f6eac6443c2990e27855cefed416655`
- **Config**: EP64 cross-chassis 4+4, `--tokens 1024 --local-experts 6 --shared 1 --split32 1 --gmm-opt 3187397091 --w-rotate 8 --send-order flat --cold-l2 1 --combine-intra mesh --clock-align 1`
- **Verdict**: **SMALL WIN (`-1.0 ~ -1.5 μs` on Ep10, bit-exact PASS) + EXACT SCHEDULER BUG IDENTIFIED** — `engine.hpp` skip-Shared-`g_done` works as intended, but `gmm_scheduler.hpp:1872` still dispatched `SharedGMM2` (`26.7 μs`) at `555–561 μs` because `all_routed_gmm2_dispatched` checks *queued* rather than *claimed/drained* (`routed_unclaimed == 0`).

---

## 1. Express Parallel Build & Accuracy

- **Build** (0 error, reusing `clock.rel.o` & `full5_distributed_host` from `0f91142`):
  - `full5_distributed.o`: `1,329,792 B` → `1,334,152 B` (`+4,360 B / +0.33%`, 58.4s)
  - `full5_distributed_profiled.o`: `1,674,040 B` → `1,678,680 B` (`+4,640 B / +0.28%`, 60.3s)
- **Accuracy (`--verify 1`, 64/64×2)**: **PASS, bit-exact identical** to `0f91142` & `10e5e78` (`ep1 max_rel=1.000000 max_abs=0.022949`, `ep2 max_rel=1.000000 max_abs=0.015259`).

---

## 2. EP64 `--shared 1` Comparison (`10e5e78` → `0f91142` → `6209099`)

- **Cold L2 20r**: `6209099` `slowest_p50 = 707.32 μs` (vs `0f91142` `707.72 μs` = `-0.40 μs`, vs `10e5e78` `711.09 μs` = `-3.77 μs`; 1 single 11 ms spike in 20r pulled `mean` up).
- **Clean Profile 8r (`post_clean=true`, 0 spikes)**: `6209099` `all_ranks_mean = 701.11`, `slowest_p50 = 707.21`, `slowest_mean = 708.43`, `slowest_p95 = 719.54 μs` (vs `0f91142` `700.77 / 706.11 / 707.35 / 717.89 μs`).

| Ep10 64-Rank Metric (μs) | `PR #29 (10e5e78)` | `A3+C1 (0f91142)` | **`C1-Tail (6209099)`** | Delta (`6209099 - 0f91142`) |
| --- | ---: | ---: | ---: | ---: |
| `total_wall` mean / p50 / max | 712.99 / 712.49 / 729.34 | 708.08 / 708.20 / 716.23 | **707.11 / 706.73 / 717.79** | **`-0.97 / -1.47 / +1.56`** |
| `g_end` mean / p50 | 641.49 / 641.41 | 642.04 / 641.60 | 642.32 / 641.44 | `+0.28 / -0.16` |
| `g_shared` mean / p50 | 89.11 / 89.11 | 88.63 / 88.66 | 88.92 / 88.77 | `+0.29 / +0.11` |
| `dd - g_end` mean / p50 | 44.25 / 44.11 | 42.54 / 41.80 | **41.53 / 41.07** | **`-1.01 / -0.73`** |
| `rd - dd` mean / max | 22.16 / 40.80 | 20.26 / 28.82 | 20.42 / **27.70** | `+0.16 / -1.12` |
| `c_end - rd` mean / max | 5.08 / 5.56 | 3.24 / 3.69 | **2.84 / 3.16** | **`-0.40 / -0.53`** |
| **`c_end - g_end` mean / max** | **71.50 / 84.47** | **66.04 / 74.19** | **64.80 / 72.01** | **`-1.24 / -2.18`** |

---

## 3. Exact Trace Anatomy: Why `dd - g_end` Was Still `41.53 μs` (Exact Fix Pinpointed!)

Inspecting Pool G (`pid=2`) exact event spans in the pulled Chrome Traces (`[min_ts, max_end]`, `sum_per_32aic`):

| Trace | `SharedGMM1` (72 tiles) | `Routed GMM1` (432 tiles) | `Routed GMM2` (480 tiles) | `SharedGMM2` (80 tiles) |
| --- | --- | --- | --- | --- |
| `0f91142` rank0 | `[10.0, 94.8]` (`61.0 μs`) | `[70.3, 579.2]` (`346.4 μs`) | `[181.4, 639.7]` (`164.4 μs`) | `[542.8, 638.6]` (`26.8 μs`) |
| `6209099` rank0 | `[18.3, 104.6]` (`63.7 μs`) | `[75.0, 603.7]` (`344.7 μs`) | `[182.5, 641.4]` (`164.9 μs`) | **`[561.5, 637.2]` (`26.7 μs`)** |
| `6209099` slowest rank45 | `[9.7, 96.7]` (`62.5 μs`) | `[69.4, 567.0]` (`349.4 μs`) | `[180.1, 627.9]` (`164.9 μs`) | **`[555.6, 640.4]` (`26.7 μs`)** |

**Two critical facts proven by the trace**:
1. **`SharedGMM2` alone is `26.7 μs`** (the `88.9 μs` `g_shared` total is `62.5 μs SharedGMM1` + `26.7 μs SharedGMM2`).
2. **Why `SharedGMM2` still launched at `555.6–561.5 μs` (42 μs before `GMM1` ended and 80 μs before `GMM2` ended!)**:
   - In `gmm_scheduler.hpp:1872`, `all_routed_gmm2_dispatched` checks only whether every Routed GMM2 block has been **staged into the job queue** (`w2_dispatched_blocks == total_blocks`), NOT whether those queued Routed jobs have been **claimed by AICs**!
   - By `~555 μs`, all Routed GMM2 blocks are staged in the queue (with `~85 μs` of unclaimed Routed GMM1/GMM2 still sitting ahead/alongside), so `all_routed_gmm2_dispatched` flips `true` immediately and dumps all 80 `SharedGMM2` tiles into the same queue to interleave with Routed GMM2 all the way to `641.4 μs`!
3. **Exact Fix**: Gate `defer_shared_gmm2_tail` on **`all_routed_gmm2_dispatched && routed_unclaimed == 0`** (or keep `SharedGMM2` in a separate lower-priority claim path only after all Routed GMM1/GMM2 jobs are claimed). That strictly pushes the entire `26.7 μs` `SharedGMM2` to the tail (`~615..642 μs`), letting Routed GMM2 finish `~27 μs` earlier and immediately unlocking **`~20–25 μs`** (`707 → ~682–687 μs`).
   - *Stretch opportunity*: Since `SharedGMM1` (`62.5 μs`) + `SharedGMM2` (`26.7 μs`) = `89.2 μs` and Dispatch finishes at `171 μs` (already covered by early Routed GMM1 once `d_first_routed_x` arrives), deferring part of `SharedGMM1` or keeping `SharedGMM2` strictly last can hide even more of the `65 μs` Combine tail.
