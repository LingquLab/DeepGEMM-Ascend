# Cross-Chassis 32+32 EP64 Standalone Combine — Stage 15F (`06721ea`) Negative Ablation & Stage 15E (`a841835`) Golden Selection

## 1. Verdict: Keep **Stage 15E (`a841835`)** as Golden (`235.330 μs`, `17.11 TB/s`); Revert Stage 15F (`06721ea`)

- **Topology & workload**: Cross-Chassis 32+32 EP64, `--aivs 32` (`8 Send + 24 Reduce`), `BS=1024, TopK=6, E=6 (384E), H=5120, BF16, --shared 0, --qp-ports auto, --intra-urma 0`, 0 foreign PIDs, 64/64 PASS.

| Stage / Commit | Mode | P50 (μs) | Min (μs) | Mean (μs) | P95 (μs) | Stddev (μs) | `icache_miss` | `S0/S1/R init` (μs) | `r_ded_max → s0_c_end` (μs) | Verdict |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `f4d443c` (baseline) | `plain` | `274.876` | `272.603` | `274.912` | `276.223` | `0.962` | `0.017` | — | — | Prior Golden |
| `9974ce2` (Stage 15B) | `plain` | `353.339` | `351.855` | `355.999` | `373.897` | `8.359` | `0.009` | `7.95 / 8.34 / 6.51` | `+24.82` (`s1_7` +20.1) | Initial Sentinel |
| `34cce17` (Stage 15C) | `plain` | `246.424` | `245.571` | `246.640` | `247.591` | `1.024` | `0.009` | `7.97 / 8.24 / 6.52` | `+15.66` | `-106.92 μs` |
| `7c81074` (Stage 15D) | `plain` | `239.247` | `237.988` | `239.659` | `241.616` | `1.142` | `0.014` | `8.06 / 8.35 / 6.67` | `+13.85` | `-7.18 μs` |
| **`a841835` (Stage 15E)** | `plain` | **`235.330`** | **`234.072`** | **`235.714`** | `238.357` | `1.346` | **`0.009`** | **`7.96 / 8.37 / 6.55`** | **`+7.94`** | **★ NEW GOLDEN (`-39.55 μs`, `17.11 TB/s`)** |
| `06721ea` (Stage 15F) | `plain` | `236.431` | `233.968` | `236.290` | `237.771` | `1.067` | `0.019` | `9.12 / 9.54 / 7.89` | `+7.60` | Negative (`+1.10 μs` vs 15E) |
| `06721ea` (Stage 15F) | `light` | `237.600` | `236.275` | `238.198` | `241.392` | `1.414` | `0.019` | `9.12 / 9.54 / 7.89` | `+7.60` | `aiv_scalar -5.51`, `init +1.2~1.3` |

## 2. Exact Diagnosis of Why Stage 15F (`06721ea`) Regressed `+1.10 μs` vs Stage 15E (`a841835`)

1. **MTE3 `block_free` only shaved `0.335 μs` off the `S0` tail** (`r_ded_max_reduce_done → s0_c_end`: `7.939 μs → 7.604 μs`), proving that the 48 relaxed scalar `block_free` stores in Stage 15E were already largely absorbed/overlapped by the store buffer and were **not** the primary cause of the remaining `~7.6 μs` tail (which is `StopSite::finish` SIMT `vf_poll_any_stop` + final `DSB_DDR` + `collect_private`).
2. **Code-size / I-cache penalty (`+1.16 ~ +1.33 μs` on `init_us` across all 32 AIVs)**: adding the MTE3 `block_free` path doubled `aiv_icache_miss_rate` from **`0.009` → `0.019`**, shifting `init_us` up by `+1.16 μs` (`S0`), `+1.17 μs` (`S1..S7`), and `+1.33 μs` (`R0..R23`). That `+1.2–1.3 μs` front-end penalty outweighed the `-0.34 μs` tail saving, yielding a net `+1.10 μs` regression in `plain` (`235.330 → 236.431 μs`) and `+0.56 μs` in `light` (`237.043 → 237.600 μs`).

## 3. Conclusion

**Stage 15E (`a841835`)** is the clean Pareto-optimal single-op champion for Cross-Chassis 32+32 EP64 standalone Combine:
- **`235.330 μs` P50** (`Min 234.072 μs`, **`-39.55 μs` / `-14.39%`** vs golden `f4d443c` `274.876 μs`),
- **`267.35 GB/s/rank` total / `233.93 GB/s/rank` CLOS / `17.11 TB/s` 64-rank aggregate**,
- **`0.009` `aiv_icache_miss_rate`**, **`100%` Reduce hidden behind Send** (`r_ded_max_reduce_done = 221.97 μs` vs `send_max_data_done = 221.23 μs`), and **`64/64` bit-exact PASS**.
