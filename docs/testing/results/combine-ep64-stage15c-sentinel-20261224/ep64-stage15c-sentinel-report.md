# Cross-Chassis 32+32 EP64 Standalone Combine — Stage 15C (`34cce17` / `02e60b2`) Breakthrough (`246.424 μs`) & `light` Breakdown

## 1. Headline Results (Same 8-Node Cross-Chassis Set, 0 Foreign PIDs, 64/64 PASS)

- **Topology & workload**: Cross-Chassis 32+32 EP64 (4 nodes SuperPod-A + 4 nodes SuperPod-B, 8 NPUs/node, 64 ranks), `--aivs 32` (`8 Send + 24 Reduce`), `BS=1024, TopK=6, E=6 (384 global experts), H=5120, BF16, --shared 0, --qp-ports auto, --intra-urma 0`.
- **Device kernel parity**: `02e60b2` (`light` host check fix only) produced bit-identical `light/combine.o` SHA256 (`fb3c98bd5386e6c928a9e385d11c1a664dda3a8ee1bbe327515ff3cf6e269dfc`) to `34cce17`.

| Build | Mode | Formal Rounds | Accuracy | P50 (μs) | Min (μs) | Mean (μs) | P95 (μs) | Max (μs) | Stddev (μs) | vs `f4d443c` | Effective BW (Total / CLOS / 64-Rank Agg) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`f4d443c` (baseline)** | `plain` | 20 | 64/64 PASS | `274.876` | `272.603` | `274.912` | `276.223` | `277.035` | `0.962` | baseline | `228.9 / 200.3 GB/s` · `14.65 TB/s` |
| **`9974ce2` (Stage 15B)** | `plain` | 20 | 64/64 PASS | `353.339` | `351.855` | `355.999` | `373.897` | `386.614` | `8.359` | `+78.46 μs` | `178.1 / 155.8 GB/s` · `11.40 TB/s` |
| **`34cce17` (Stage 15C)** | `plain` | 20 | **64/64 PASS** | **`246.424`** | **`245.571`** | **`246.640`** | **`247.591`** | **`250.292`** | **`1.024`** | **`-28.45 μs` (`-10.35%`)** | **`255.3 / 223.4 GB/s` · `16.34 TB/s`** |
| **`02e60b2` (Stage 15C)** | `light` | 10 | **64/64 PASS** | **`248.430`** | **`246.561`** | **`248.650`** | **`251.607`** | **`251.607`** | **`1.342`** | `+2.01 μs` trace | 20,480 formal records + `PipeUtilization` |

- **512B physical alignment + 512B-tail sentinel verified**: 64/64 ranks × 30 iterations (`plain`) + 13 iterations (`light`) bit-exact PASS with zero mismatches.
- **Stage 15C vs Stage 15B**: **`-106.915 μs` (`-30.26%`)** in a single commit, smashing golden `f4d443c` by **`-28.452 μs` (`-10.35%`)**.

---

## 2. `PipeUtilization` (`node0_all8`, 80 rows): Stage 15C vs Stage 15B vs `f4d443c`

| Metric | `f4d443c` (`full`) | Stage 15B (`9974ce2` `light`) | **Stage 15C (`02e60b2` `light`)** | Stage 15C vs 15B | Stage 15C vs `f4d443c` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `task duration(us)` | 288.108 | 350.205 | **`242.781`** | **`-107.42 μs`** | **`-45.33 μs`** |
| `aiv_scalar_time(us)` | 213.290 (74.1%) | 237.509 (67.8%) | **`182.280`** (75.1%) | **`-55.23 μs` (`-23.3%`)** | **`-31.01 μs`** |
| `aiv_vec_time(us)` | 53.326 (18.5%) | 68.408 (19.5%) | **`29.929`** (12.3%) | **`-38.48 μs` (`-56.3%`)** | **`-23.40 μs`** |
| `aiv_mte2_time(us)` | 33.752 (11.7%) | 33.394 (9.6%) | `38.680` (15.9%) | `+5.29 μs` | `+4.93 μs` |
| `aiv_mte3_time(us)` | 15.412 (5.3%) | 40.248 (11.5%) | **`23.187`** (9.5%) | **`-17.06 μs` (`-42.4%`)** | `+7.78 μs` (hidden in `6.5..49 μs`) |
| `aiv_icache_miss_rate` | 0.017 | 0.009 | **`0.009`** | `0.000` | `-0.008` |

---

## 3. 20,480-Record Stage Breakdown (`640` Rank-Epochs): Reduce Critical-Path Latency Is Now ZERO!

### 3.1 Per-Role Timestamps (P50 / P95 / Max, μs from kernel entry)

| Role | `init` | `first_send` | `send_data` | `data_done` | `notify` | `notify_done` | `first_reduce` | `reduce_done` | `c_end` | `exit` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`S0` (1 AIV, 0 tok)** | 7.97 | 15.48 | **212.55** | 220.51 | **0.50** | **221.03** | — | — | **240.15** | 240.27 |
| **`S1..S7` (7 AIVs, 0 tok)** | 8.24 | 15.47 | **212.18** | 220.44 | **0.49** | **220.93** | — | **224.67** | — | 240.79 |
| **`R0..R23` (24 AIVs, 42–43 tok)** | 6.52 | — | — | — | — | — | **51.98** (P95 70.7) | **218.76** (P95 224.0) | — | 241.00 |

### 3.2 Per-(Rank, Epoch) Critical Path (`640` Rank-Epochs) — **The Next `+15.66 μs` Goldmine!**

| Metric | P50 (μs) | P95 (μs) | Max (μs) | Finding |
| :--- | :---: | :---: | :---: | :--- |
| `r_ded_min_first_reduce_us` | **49.392** | 50.094 | 50.696 | `R0..R23` finish `reset_inactive_bank` + batched `return_map` load and begin streaming Reduce by `49.4 μs`! |
| `s0_data_done_us` | **220.920** | 225.384 | 228.488 | |
| `send_max_data_done_us` | **224.245** | 227.034 | 229.340 | Slowest of all 8 senders (`S0..S7` skew = `3.33 μs`). |
| **`r_ded_max_reduce_done_us`** | **`224.894`** | `227.755` | `231.376` | **Slowest of all 24 `R0..R23` finishes literally `0.65 μs` after `send_max_data_done`! `R0..R23` skew collapsed from `70.6 μs → 6.1 μs`!** |
| **`s1_7_max_reduce_done_us`** | **`228.240`** | `231.066` | `233.569` | **BUG #1 (`+3.35 μs`)**: `S1..S7` have **0 tokens**, yet take `+3.74 μs` after `notify_done` (`220.93 → 224.67`, max `228.24 μs`) to publish dummy `reduce_done`! |
| **`s0_c_end_us`** | **`240.554`** | `244.570` | `249.393` | **BUG #2 (`+12.31 μs` after `s1_7_max_reduce_done`, `+15.66 μs` after `r_ded_max_reduce_done`!)**: `S0` burns **`15.66 μs`** after 100% of Send AND Reduce have finished! |
| `max_exit_us` | **241.605** | 245.672 | 250.288 | `+1.05 μs` exit propagation after `c_end`. |

---

## 4. Exact Root Cause of the Remaining `+15.66 μs` (`224.89 → 240.55 μs`) & Stage 15D Roadmap

Every single one of the 1,024 tokens is already **100% reduced by `224.894 μs`** (`0.65 μs` after `send_max_data_done`). The entire remaining **`+15.66 μs`** before `S0` publishes `c_end` (`240.554 μs`) is pure **post-Send `block_free` / `release()` / `advance_finish()` / `vf_poll_any_stop` control overhead**:

1. **Zero-token `S1..S7` dummy `reduce_done` (`+3.35 μs`)**:
   - Even when `sentinel_reduce_range()` assigns `0` tokens to `S1..S7`, `S1..S7` wait until after `notify_done` + `release()` to publish `p.reduce_done`, delaying `s1_7_max_reduce_done` to `228.24 μs` (`3.35 μs` behind `r_ded_max_reduce_done`).
   - **Fix**: Publish `p.reduce_done` for 0-token workers immediately at `init` (or have `S0` collect `reduce_done[0..g.reduce-1]` only when `g.reduce >= 16` in sentinel mode).
2. **`kLookahead = 4` release cap + `48 × 8` `send_done` scalar GM loads + `S0` `vf_poll_any_stop` SIMT loop (`+12.31 μs`)**:
   - With `num_block_slots = 48` (`6` slots/sender > `kLookahead = 4`), `S0..S7` cannot release their remaining slots in one step after `data_done`; each `release(s)` reads `block_free[s]` + `g_done[s]` + `8 × send_done[s][0..7]` (`~60` uncached GM loads/sender across 2+ `step()` passes).
   - While `final_free < 48`, `S0` does **not** enter the tight spin (`engine.hpp:1329`) and instead loops back through `step()`, launching `asc_vf_call<vf_poll_any_stop>` + `fence<PIPE_V, PIPE_S>` + `DSB_UB` on every poll + `87` scalar GM loads in `advance_finish()` (`notify_done[8]` + `reduce_done[31]` + `block_free[48]`).
   - **Fix**:
     - Once `data_done == true`, uncap `release()` (release all remaining `owned` slots in one pass).
     - Once `all_data_done` / `final_notifies` is observed (every sender has already retired all `total_blocks`!), every `send_done(s, i)` is guaranteed complete — release remaining `block_free` slots directly without `48 × 8 = 384` scalar `send_done` reads!
     - Let `S0` spin tightly on `final_free` + `final_reduces` without re-launching `vf_poll_any_stop` SIMT VF on every iteration.
3. **Minor `+1.9–2.4 μs` early Send bump (`first_send: 13.57 → 15.48 μs`, `send_data: 210.11 → 212.55 μs`)**:
   - Caused by `R0..R23` running `reset_inactive_bank()` concurrently with `S0..S7` `init → first_send` at `t = 6.5..20 μs`; delaying `reset_inactive_bank()` by ~`10 μs` (after `first_send`) or pacing it across `R0..R23` can reclaim `~2 μs` with zero impact on Reduce (since `R0..R23` only starts reducing at `~50 μs`).

**Projected Stage 15D floor**: Eliminating the `15.66 μs` post-Send `S0`/`release` tail + `~2 μs` early-send bump puts Cross-Chassis 32+32 EP64 standalone Combine at **`~229–232 μs`** (`-43 ~ -46 μs` faster than golden `f4d443c`, `~272 GB/s/rank` total / `~238 GB/s/rank` CLOS / **`~17.4 TB/s`** 64-rank aggregate)!
