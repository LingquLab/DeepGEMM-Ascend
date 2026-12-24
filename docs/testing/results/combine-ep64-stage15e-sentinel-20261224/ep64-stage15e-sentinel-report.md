# Cross-Chassis 32+32 EP64 Standalone Combine — Stage 15E (`a841835`) Hits `235.330 μs` (`17.11 TB/s`, `S0 c_end` `229.61 μs`)

## 1. Headline Progression (Cross-Chassis 32+32 EP64, 32 AIV, 0 Foreign PIDs, 64/64 PASS)

- **Topology & workload**: Cross-Chassis 32+32 EP64 (4 nodes SuperPod-A + 4 nodes SuperPod-B, 8 NPUs/node, 64 ranks), `--aivs 32` (`8 Send + 24 Reduce`), `BS=1024, TopK=6, E=6 (384 global experts), H=5120, BF16, --shared 0, --qp-ports auto, --intra-urma 0`.

| Stage / Commit | Mode | Formal Rounds | Accuracy | P50 (μs) | Min (μs) | Mean (μs) | P95 (μs) | Max (μs) | Stddev (μs) | vs `f4d443c` | Effective BW (Total / CLOS / 64-Rank Agg) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`f4d443c` (golden baseline)** | `plain` | 20 | 64/64 PASS | `274.876` | `272.603` | `274.912` | `276.223` | `277.035` | `0.962` | baseline | `228.9 / 200.3 GB/s` · `14.65 TB/s` |
| **`9974ce2` (Stage 15B)** | `plain` | 20 | 64/64 PASS | `353.339` | `351.855` | `355.999` | `373.897` | `386.614` | `8.359` | `+78.46 μs` | `178.1 / 155.8 GB/s` · `11.40 TB/s` |
| **`34cce17` (Stage 15C)** | `plain` | 20 | 64/64 PASS | `246.424` | `245.571` | `246.640` | `247.591` | `250.292` | `1.024` | `-28.45 μs` (`-10.35%`) | `255.3 / 223.4 GB/s` · `16.34 TB/s` |
| **`7c81074` (Stage 15D)** | `plain` | 20 | 64/64 PASS | `239.247` | `237.988` | `239.659` | `241.616` | `242.576` | `1.142` | `-35.63 μs` (`-12.96%`) | `263.0 / 230.1 GB/s` · `16.83 TB/s` |
| **`a841835` (Stage 15E)** | `plain` | 20 | **64/64 PASS** | **`235.330`** | **`234.072`** | **`235.714`** | **`238.357`** | **`238.994`** | **`1.346`** | **`-39.55 μs` (`-14.39%`)** | **`267.4 / 233.9 GB/s` · `17.11 TB/s`** |
| **`a841835` (Stage 15E)** | `light` | 10 | **64/64 PASS** | **`237.043`** | **`235.849`** | **`237.030`** | **`238.184`** | **`238.184`** | **`0.830`** | `+1.71 μs` trace | 20,480 formal records + `PipeUtilization` |

---

## 2. `PipeUtilization` (`node0_all8`, 80 rows): Stage 15E vs Stage 15D vs `f4d443c`

| Metric | `f4d443c` (`full`) | Stage 15D (`7c81074` `light`) | **Stage 15E (`a841835` `light`)** | Stage 15E vs 15D | Stage 15E vs `f4d443c` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `task duration(us)` | 288.108 | 238.158 | **`232.384`** | **`-5.77 μs`** | **`-55.72 μs`** |
| `aiv_scalar_time(us)` | 213.290 (74.1%) | 174.084 (73.1%) | **`172.857`** (74.5%) | `-1.23 μs` | **`-40.43 μs`** |
| `aiv_vec_time(us)` | 53.326 (18.5%) | 29.574 (12.4%) | **`29.496`** (12.7%) | `-0.08 μs` | **`-23.83 μs`** |
| `aiv_mte2_time(us)` | 33.752 (11.7%) | 38.668 (16.3%) | `38.292` (16.5%) | `-0.38 μs` | `+4.54 μs` |
| `aiv_mte3_time(us)` | 15.412 (5.3%) | 24.028 (10.1%) | `23.838` (10.3%) | `-0.19 μs` | `+8.43 μs` (hidden) |
| `aiv_icache_miss_rate` | 0.017 | 0.014 | **`0.009`** | `-0.005` | `-0.008` |

---

## 3. 20,480-Record Stage Breakdown (`640` Rank-Epochs): `S0` Tail Cut in Half (`13.85 → 7.94 μs`)!

| Metric (`per_rank_epoch`) | Stage 15C (`02e60b2`) P50 | Stage 15D (`7c81074`) P50 | **Stage 15E (`a841835`) P50** | P95 | Max | Takeaway |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `s0_data_done_us` | 220.920 | 217.895 | **`218.639`** | 223.127 | 225.469 | |
| `send_max_data_done_us` | 224.245 | 221.318 | **`221.226`** | 224.031 | **227.505** | 64-rank max wire+CQE floor = `227.5 μs`! |
| `s1_7_max_reduce_done_us` | 228.240 | 221.664 | **`221.495`** | 224.392 | 228.048 | `0.27 μs` behind `send_max_data_done`. |
| **`r_ded_max_reduce_done_us`** | `224.894` | `221.721` | **`221.968`** | `224.651` | **`227.256`** | `0.74 μs` behind `send_max_data_done`; 100% hidden! |
| **`s0_c_end_us`** | `240.554` | `235.572` | **`229.907`** | `233.216` | **`235.459`** | **`-5.67 μs` vs 15D (`S0` tail `13.85 → 7.94 μs`)!** |
| `max_exit_us` | 241.605 | 236.587 | **`230.935`** | 234.212 | **`236.639`** | `plain` P50 (`235.33 μs`) tracks 64-rank max `s0_c_end` (`235.46 μs`). |

---

## 4. What Makes Up the Final `7.94 μs` (`221.97 → 229.91 μs`)?

Stage 15E cut `S0`'s post-Reduce tail in half (`13.85 → 7.94 μs`). The final `7.94 μs` between `r_ded_max_reduce_done` (`221.97 μs`) and `s0_c_end` (`229.91 μs`) consists of three small items right on `S0`'s finish path (`engine.hpp:1415–1426`):
1. **48 cacheline-strided scalar `io.store_relaxed(block_free, 0..47)` writes** (`~3.0–3.5 μs`): could be batched via a single `asc_copy_ub2gm_align` MTE3 burst (`~0.5 μs`) or pre-issued as soon as `all_data_done` lands (`221.23 μs`, overlapping the last `0.74 μs` of `final_reduces`).
2. **One `worker_stopped(StopSite::finish)` SIMT VF (`vf_poll_any_stop`)** (`~2.5 μs`): required for abort safety before `c_end`.
3. **Final `io.store(c_end)` `barrier_ddr()`** (`~1.5–2.0 μs`) flushing the 48 `block_free` stores and publishing `c_end`.

With 64-rank max `send_max_data_done` already at **`227.51 μs`** and `r_ded_max_reduce_done` at **`227.26 μs`**, Stage 15E (`plain` P50 **`235.330 μs`**, Min **`234.072 μs`**, **`17.11 TB/s`** aggregate) is already within **`~7.8 μs`** of the 64-rank wire+CQE floor and **`-39.55 μs` (`-14.39%`) faster** than golden `f4d443c` (`274.876 μs`).
