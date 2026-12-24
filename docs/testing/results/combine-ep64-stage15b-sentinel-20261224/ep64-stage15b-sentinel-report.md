# Cross-Chassis 32+32 EP64 Standalone Combine — Stage 15B (`9974ce2`) Verification & Stage Breakdown

## 1. Test Configuration & Validity

- **Target branch & commits**:
  - **Stage 15B candidate**: `origin/codex/megamoe-pooled-combine` **`9974ce294430823a3f68815acfb3d99926bb62d3`** (`9974ce2`, dual-bank `return_buf` + 128B L2-sector tail 32B `0xFFFF` sentinel + `vf_combine_reduce_sentinel_all` + last-2B coarse probe)
  - **Back-to-back golden baseline**: `f4d443ca5993571bc11643138a998ad9c1e526fa` (`f4d443c`)
- **Topology & workload**: Cross-Chassis 32+32 EP64 (4 nodes SuperPod-A + 4 nodes SuperPod-B, 8 NPUs/node, 64 ranks), `--aivs 32` (`8 Send + 24 Reduce`), `BS=1024, TopK=6, E=6 (384 global experts), H=5120, BF16, --shared 0, --qp-ports auto, --intra-urma 0`.
- **Cleanliness**: Every reported run passed 1 Hz per-device `occupancy` guard on all 8 nodes (`0` foreign PIDs) and **64/64 bit-exact accuracy PASS** across all iterations.
- **Note on trace modes**: `d7` mode intentionally fails `invalid D7 batch, Ready or token timeline` under sentinel Reduce because `combine_trace.hpp` validates per-peer `observed[peer]` Ready timestamps skipped by Stage 15B; **`light` mode (`COMBINE_TRACE=light`)** natively supports sentinel Reduce and produced all `20,480` formal stage records (`64 ranks × 32 AIVs × 10 formal epochs`) plus `PipeUtilization`.

---

## 2. Back-to-Back Headline Comparison (Same 8-Node Set)

| Build | Mode | Formal Rounds | Accuracy | P50 (μs) | Min (μs) | Mean (μs) | P95 (μs) | Max (μs) | Stddev (μs) | Delta vs `f4d443c` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`f4d443c` (baseline)** | `plain` | 20 | 64/64 PASS | **`274.876`** | `272.603` | `274.912` | `276.223` | `277.035` | `0.962` | baseline |
| **`9974ce2` (Stage 15B)** | `plain` | 20 | 64/64 PASS | **`353.339`** | `351.855` | `355.999` | `373.897` | `386.614` | `8.359` | **`+78.46 μs` (`+28.5%`)** |
| **`9974ce2` (Stage 15B)** | `light` | 10 | 64/64 PASS | **`355.758`** | `353.454` | `356.012` | `360.415` | `360.415` | `1.788` | `+2.42 μs` trace overhead |

- Back-to-back `f4d443c` (`274.876 μs`, Min `272.603 μs`) reproduces prior golden `274.169 μs` within `0.26%`, confirming the **`+78.46 μs`** gap is 100% inside Stage 15B kernel execution.

---

## 3. Exact Microsecond Breakdown (`light`, 20,480 Formal Records & `PipeUtilization`)

### 3.1 Per-Role Stage Timeline (P50 / P95 / Max, μs from kernel entry)

| Role | `init` | `first_send` | `send_data` | `data_done` | `notify` | `notify_done` | `first_reduce` | `reduce_active` | `reduce_done` | `c_end` | `exit` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`S0` (1 AIV, 0 tok)** | 7.95 | 13.57 | **210.11** | 218.10 | **0.49** | **218.59** | — | — | — | **347.48** | 347.52 |
| **`S1..S7` (7 AIVs, 30 tok)** | 8.34 | 13.32 | **209.16** | 217.46 | **0.59** | **218.03** | **246.65** | **91.04** | **337.27** | — | 348.11 |
| **`R0..R23` (24 AIVs, 34 tok)** | 6.51 | — | — | — | — | — | **91.10** (P95 116.8) | 170.25 (P95 225.5) | **252.34** (P95 320.4) | — | 348.29 |

### 3.2 Per-(Rank, Epoch) Critical Path (`640` Rank-Epochs)

| Metric | P50 (μs) | P95 (μs) | Max (μs) | Takeaway |
| :--- | :---: | :---: | :---: | :--- |
| `send_max_data_done_us` | **221.190** | 225.072 | 230.157 | Send is completely uncontended (identical to `f4d443c` `210.26 μs` `send_data`), and skipping Ready broadcast saves **`-27.1 μs`** (`notify: 27.70 → 0.59 μs`). |
| `r_ded_min_first_reduce_us` | **73.578** | 80.330 | 84.331 | Dedicated reducers sit idle `6.5 → 73.6 μs` (`~67 μs` free window!), then stream-reduce early tokens; half of `R0..R23` (`P50`) are **100% done by `252.34 μs`**! |
| `r_ded_max_reduce_done_us` | **322.951** | 327.258 | 329.891 | `+70.6 μs` spread across `R0..R23` due to sequential token assignment vs ascending send order + tail `reset_inactive_bank`. |
| `s1_7_max_reduce_done_us` | **342.898** | 346.432 | 350.883 | **`S1..S7` is 100% always the critical-path straggler!** |
| `r_ded_minus_s1_7_done_us` | **`-20.067`** | `-14.440` | `-9.032` | In all 640 rank-epochs, `S1..S7` finishes `9.0–20.1+ μs` **later** than even the slowest `R0..R23` core. |
| `s0_c_end_us` | **347.774** | 352.015 | 357.612 | `S0` sits idle `129.2 μs` (`218.59 → 347.77 μs`) waiting for `reduce_done`. |

### 3.3 `PipeUtilization` (`node0_all8`, 80 rows) vs `f4d443c`

| Metric | `f4d443c` (`full`) | `9974ce2` (`light`) | Delta |
| :--- | :---: | :---: | :---: |
| `task duration(us)` | 288.108 | 350.205 | `+62.10 μs` |
| `aiv_scalar_time(us)` | 213.290 (74.1%) | **237.509** (67.8%) | **`+24.22 μs`** |
| `aiv_vec_time(us)` | 53.326 (18.5%) | **68.408** (19.5%) | **`+15.08 μs`** |
| `aiv_mte2_time(us)` | 33.752 (11.7%) | 33.394 (9.6%) | `-0.36 μs` |
| `aiv_mte3_time(us)` | 15.412 (5.3%) | **40.248** (11.5%) | **`+24.84 μs` (`2.61×`)** |
| `aiv_icache_miss_rate` | 0.017 | 0.009 | `-0.008` |

---

## 4. Root-Cause Diagnosis & Concrete Optimization Roadmap (Stage 15C)

What worked:
- **Zero Send contention** (`send_data = 209.2–210.1 μs`, identical to `f4d443c`), **`-27.1 μs` Ready broadcast elimination** (`notify = 0.59 μs`), and **working early streaming overlap** (`R0..R23` P50 `reduce_done = 252.34 μs` — already `22.5 μs` faster than `f4d443c`!).

Where `+105 μs` was lost on the Reduce side (`218 → 347.8 μs`), accounting for the entire `+78.46 μs` net regression:

1. **`+28.6 μs` dead gap on `S1..S7` (`notify_done 218.03 → first_reduce 246.65 μs`)**:
   - `reduce_sentinel()` calls scalar uncached `resolve_token()` (`7 × 30 = 210` sequential GM `load32`s) + `probe_token_coarse()` (`6 × 30 = 180` sequential GM `load32`s) instead of batched MTE2 `prepare_contiguous_plans()`. Those `~390` sequential GM loads (`~73 ns` each) burn `~28.6 μs` before `S1..S7` even issues its first `prefetch`, wiping out the entire `-27.1 μs` notify gain.
   - **Fix**: Restore batched MTE2 `prepare_contiguous_plans()` for `return_expect`/`return_map` (and/or skip `probe_token_coarse` on `S1..S7` once `all_data_done` is already past `221 μs` or batch-load tail words via MTE2!).
2. **`+25–30 μs` `reset_inactive_bank()` exposed at the tail of `S1..S7` (`aiv_mte3_time: 15.41 → 40.25 μs`, `2.61×`)**:
   - `reset_inactive_bank()` issues `491,520` non-contiguous 32B MTE3 writes (`15,920` strided 128B transactions/core) **after** Reduce finishes, sitting 100% on the critical path of `S1..S7` (`~315 → 342.9 μs`).
   - **Key observation**: `inactive_bank = (epoch ^ 1) & 1` is **completely cold and untouched for the entire duration of epoch `E`**! Meanwhile `R0..R23` sit completely idle from `init = 6.5 μs` until `first_reduce = 73.6–91.1 μs` (`67–85 μs` free window!), and `S0` sits idle after `notify_done = 218.6 μs`.
   - **Fix**: Move `reset_inactive_bank()` to the **start of epoch `E` on `R0..R23` only (`t = 6.5..35 μs`)** (0 work on `S1..S7`, 0 critical-path cost!) — and optionally benchmark contiguous full-line/256B UB→GM clears vs 128B strided 32B writes.
3. **`+32.5 μs` inside `S1..S7` `reduce_sentinel_try()` (`aiv_scalar +24.2 μs`, `aiv_vec +15.1 μs`)**:
   - Every token executes a hard serializing `fence<PIPE_V, PIPE_S>(4u); asc_sync_data_barrier(DSB_UB);` to read `sentinel_max` on `PIPE_S`, breaking `PIPE_S / MTE2 / V / MTE3` pipelining.
   - **Fix**: Pipeline sentinel status readback across double-buffered `out` stages (or defer `PIPE_V→PIPE_S` check by 1 token while next token's MTE2/V runs in parallel), and minimize vector sentinel overhead.
4. **`R0..R23` early/late skew (`252.34 → 322.95 μs`, `70.6 μs` spread) + `S1..S7` owning tail tokens `[816..1024)`**:
   - Ascending send order causes low-index tokens (`R0..R11`) to finish at `~252 μs` while `[816..1024)` (owned by late-starting `S1..S7`) arrive last, leaving `S1..S7` `20.1 μs` behind `R0..R23`.
   - **Fix**: Assign tokens interleaved across `R0..R23` (or give `R0..R23` a much larger share / all `1024` tokens, or assign `S1..S7` a small middle/early slice or `0–8` tokens since `R0..R23` can stream-reduce ~90%+ of tokens during `73..225 μs`).

With Fixes 1–4, `S0..S7` `send_max_data_done` is already **`221.2 μs`**, so Cross-Chassis 64P standalone Combine has a clear path down to **`~240–250 μs`** (beating golden `f4d443c` `274.88 μs` by **`25–35 μs`**).
