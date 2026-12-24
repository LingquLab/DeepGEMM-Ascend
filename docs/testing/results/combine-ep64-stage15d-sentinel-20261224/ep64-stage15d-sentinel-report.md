# Cross-Chassis 32+32 EP64 Standalone Combine — Stage 15D (`7c81074`) Breaks `240 μs` (`239.247 μs`) & `light` Breakdown

## 1. Headline Progression (Same 8-Node Cross-Chassis Set, 0 Foreign PIDs, 64/64 PASS)

- **Topology & workload**: Cross-Chassis 32+32 EP64 (4 nodes SuperPod-A + 4 nodes SuperPod-B, 8 NPUs/node, 64 ranks), `--aivs 32` (`8 Send + 24 Reduce`), `BS=1024, TopK=6, E=6 (384 global experts), H=5120, BF16, --shared 0, --qp-ports auto, --intra-urma 0`.

| Build | Mode | Formal Rounds | Accuracy | P50 (μs) | Min (μs) | Mean (μs) | P95 (μs) | Max (μs) | Stddev (μs) | vs `f4d443c` | Effective BW (Total / CLOS / 64-Rank Agg) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`f4d443c` (golden baseline)** | `plain` | 20 | 64/64 PASS | `274.876` | `272.603` | `274.912` | `276.223` | `277.035` | `0.962` | baseline | `228.9 / 200.3 GB/s` · `14.65 TB/s` |
| **`9974ce2` (Stage 15B)** | `plain` | 20 | 64/64 PASS | `353.339` | `351.855` | `355.999` | `373.897` | `386.614` | `8.359` | `+78.46 μs` | `178.1 / 155.8 GB/s` · `11.40 TB/s` |
| **`34cce17` (Stage 15C)** | `plain` | 20 | 64/64 PASS | `246.424` | `245.571` | `246.640` | `247.591` | `250.292` | `1.024` | `-28.45 μs` (`-10.35%`) | `255.3 / 223.4 GB/s` · `16.34 TB/s` |
| **`7c81074` (Stage 15D)** | `plain` | 20 | **64/64 PASS** | **`239.247`** | **`237.988`** | **`239.659`** | **`241.616`** | **`242.576`** | **`1.142`** | **`-35.63 μs` (`-12.96%`)** | **`263.0 / 230.1 GB/s` · `16.83 TB/s`** |
| **`7c81074` (Stage 15D)** | `light` | 10 | **64/64 PASS** | **`241.878`** | **`240.571`** | **`241.963`** | **`243.559`** | **`243.559`** | **`0.971`** | `+2.63 μs` trace | 20,480 formal records + `PipeUtilization` |

---

## 2. `PipeUtilization` (`node0_all8`, 80 rows): Stage 15D vs Stage 15C vs `f4d443c`

| Metric | `f4d443c` (`full`) | Stage 15C (`02e60b2` `light`) | **Stage 15D (`7c81074` `light`)** | Stage 15D vs 15C | Stage 15D vs `f4d443c` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `task duration(us)` | 288.108 | 242.781 | **`238.158`** | `-4.62 μs` | **`-49.95 μs`** |
| `aiv_scalar_time(us)` | 213.290 (74.1%) | 182.280 (75.1%) | **`174.084`** (73.1%) | **`-8.20 μs`** | **`-39.21 μs`** |
| `aiv_vec_time(us)` | 53.326 (18.5%) | 29.929 (12.3%) | **`29.574`** (12.4%) | `-0.36 μs` | **`-23.75 μs`** |
| `aiv_mte2_time(us)` | 33.752 (11.7%) | 38.680 (15.9%) | `38.668` (16.3%) | `-0.01 μs` | `+4.92 μs` |
| `aiv_mte3_time(us)` | 15.412 (5.3%) | 23.187 (9.5%) | `24.028` (10.1%) | `+0.84 μs` | `+8.62 μs` (hidden) |

---

## 3. 20,480-Record Stage Breakdown (`640` Rank-Epochs): Every Worker Done by `221.72 μs`, Yet `+13.85 μs` Remains Before `S0 c_end`!

### 3.1 Per-(Rank, Epoch) Critical Path (P50 / P95 / Max, μs from entry)

| Metric | Stage 15C (`02e60b2`) P50 | **Stage 15D (`7c81074`) P50** | P95 | Max | Delta (15D vs 15C) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `S0 first_send_us` | 15.480 | **`13.540`** | 14.002 | 14.420 | **`-1.94 μs`** (`10 μs` startup backoff worked!) |
| `S0 send_data_us` | 212.553 | **`209.603`** | 214.595 | 217.340 | **`-2.95 μs`** |
| `s0_data_done_us` | 220.920 | **`217.895`** | 222.952 | 225.962 | **`-3.03 μs`** |
| `send_max_data_done_us` | 224.245 | **`221.318`** | 224.598 | 230.386 | **`-2.93 μs`** |
| `s1_7_max_reduce_done_us` | 228.240 | **`221.664`** | 224.866 | 230.993 | **`-6.58 μs`** (now `0.35 μs` after Send!) |
| **`r_ded_max_reduce_done_us`** | `224.894` | **`221.721`** | `224.732` | `230.276` | **`-3.17 μs`** (now `0.40 μs` after Send!) |
| `r_ded_minus_s1_7_done_us` | `-3.222` | **`+0.141`** | `+3.978` | `+10.608` | **Perfectly aligned (`0.14 μs`)!** |
| **`s0_c_end_us`** | `240.554` | **`235.572`** | `238.362` | `240.767` | **`-4.98 μs`** (**STILL `+13.85 μs` after `221.72 μs`!**) |
| `max_exit_us` | 241.605 | **`236.587`** | 239.389 | 241.744 | **`-5.02 μs`** |

---

## 4. Why `+13.85 μs` (`221.72 → 235.57 μs`) Survived Stage 15D & Stage 15E Plan (`~226–229 μs`)

All 32 cores (8 Send + 24 Reduce) now finish 100% of Send AND Reduce at **`221.72 μs`**, yet `S0` still takes a nearly constant **`+13.85 μs`** (`P50: 221.72 → 235.57 μs`, `P95: 224.87 → 238.36 μs`) to write `c_end`:

1. **`S0` (`spin < 64`) & `S1..S7` (`spin < 32`) exhaust their spin budgets BEFORE `send_max_data_done` (`221.32 μs`)**:
   - `S0` finishes `notify_done` at `218.05 μs` and `S1..S6` finish at `217.82 μs` — **`3.3–3.5 μs` BEFORE the slowest sender finishes `data_done` at `221.32 μs`**.
   - During those `3.5 μs`, `S1..S6` burn out `spin < 32` and `S0` burns out `spin < 64`, **dropping back to the outer `step()` loop**!
   - On the outer `step()` loop, `S0..S6` re-run `release_owned_slots()` while `all_data_done` is still `false` (hitting the slow `release()` branch: `6 slots × 10 GM loads = 60` uncached GM loads) AND `S0` re-launches `asc_vf_call<vf_poll_any_stop>` SIMT VF + `fence<PIPE_V, PIPE_S>` + `DSB_UB`!
2. **8-core distributed `block_free` handoff (`48` individual `barrier_ddr()` stores + `48` `S0` poll reads) after `all_data_done`**:
   - Once `all_data_done` is true (`221.32 μs`), all 8 senders have already retired every single block — there is no reason to wait for 7 other cores (`S1..S7`) to notice `all_data_done`, each perform 6 `barrier_ddr()` stores, and then have `S0` poll 48 `block_free` slots one by one!
   - **Stage 15E fix**:
     - On `S1..S7`, once `data_done == true`, **stop calling `release()` / `finish_releases()` completely** and go straight to waiting for `c_end`.
     - On `S0`, once `notified` is true, stay in a **long tight spin** (never bouncing back to outer `step()` / `vf_poll_any_stop` every 64 iterations) waiting for `all_data_done` + `final_notifies` + `final_reduces`; the instant `all_data_done` lands (`221.32 μs`), **`S0` alone bulk-writes all remaining `block_free[0..slots-1]` with relaxed stores + ONE `release_barrier()`** (eliminating 7-core coordination, 47 extra `barrier_ddr()`s, and 48 `final_free` GM poll reads!).
     - Also check how much of the `13.85 μs` is inside `worker_stopped(StopSite::finish)` (`vf_poll_any_stop`) or `io.drained()` on `S0` (e.g., if `StopSite::finish` itself takes several μs, verify whether `S0` can overlap it before `final_reduces` or streamline `vf_poll_any_stop`).

Reclaiming `10–12 μs` of this `13.85 μs` control tail puts Cross-Chassis 32+32 EP64 standalone Combine at **`~227–229 μs`** (`-46 μs` / `-17%` faster than `f4d443c`, `> 17.5 TB/s` 64-rank aggregate)!
