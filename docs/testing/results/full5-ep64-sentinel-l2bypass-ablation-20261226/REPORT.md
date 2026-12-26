# Full5 EP64 Sentinel SIMT Probe L2 Bypass (`NOTALLOC_KEEP`) 3-Way Ablation (2026-12-26)

## Verdict

**NO-GO for flipping default (keep `DEEP_GEMM_COMBINE_SENTINEL_PROBE_L2_BYPASS=0` / `16G 4f8f273` default); `NOTALLOC_KEEP` verified safe against L2 thrashing under 2 us backoff, but yields no net end-to-end gain.**

1. **Zero binary-size perturbation & bit-exact verification**:
   - Variant A (`4f8f273`), Variant B (`1c476ed`, `L2_BYPASS=1`, `10000u`), and Variant C (`1c476ed`, `L2_BYPASS=1`, `2000u`) all compile cleanly with **identical byte sizes**: `full5_distributed.o = 1,246,472 B` (**+0 B**), `full5_distributed_profiled.o = 1,666,128 B` (**+0 B**), `full5_distributed_host = 224,568 B` (reused).
   - All variants pass `64/64 x 2` `--verify 1` on both `--shared 0` and `--shared 1` with identical `global_max_rel = 0.003891`.
2. **Variant B (`NOTALLOC_KEEP` + 10 us backoff) vs Variant A (`asc_ldcg NORMAL_FV` + 10 us)**:
   - End-to-end latency is flat within noise (`--shared 0`: `all_ranks_mean +0.90 us`, `slowest_p50 +0.36 us`; `--shared 1` clean recheck: `all_ranks_mean +0.64 us`, `slowest_p50 -1.77 us`).
   - Under the already-quiet 10 us anchor-only backoff, `g_gmm2_mean` (`193.32 vs 193.62 us` on `s0`; `190.52 vs 190.27 us` on `s1`) confirms `asc_ldcg` is no longer a measurable L2 bottleneck for GMM2.
3. **Variant C (`NOTALLOC_KEEP` + 2 us backoff) vs Variant A**:
   - **Positive L2 isolation check**: Compressing pre-arrival backoff `5x` (`10 us -> 2 us`) with `NOTALLOC_KEEP` does **not** inflate `g_gmm2_mean` (`193.37 vs 193.32 us` on `s0`; `190.12 vs 190.52 us` on `s1`) or `G_end` (`720.55 vs 720.89 us` on `s1`), proving `NOTALLOC_KEEP` avoids 15U-style L2 contention.
   - **Marginal end-to-end effect**: `C_first_reduce` shifts earlier by only `-1.78..-2.58 us`, while Cold L2 `all_ranks_mean` stays flat (`+0.36 us` on `s0`, `-0.34 us` on `s1` clean recheck; `slowest_p50 +1.01 us` on `s0`, `-1.81 us` on `s1` clean recheck).

---

## Test Environment & Hygiene

- **Cluster Topology**: 8-host (64P) single-chassis cluster (1 complete 8-host physical chassis; note: prior 16-host cross-cabinet cluster expired prior to execution, so absolute network tail `C_data_done - G_end` reflects single-chassis 64P while chip-local L2 effects on `G_end`, `GMM2`, and `C_first_reduce` are directly comparable across A/B/C).
- **Hygiene**: `8/8` hosts verified `FREE` (zero foreign NPU processes) before and after every suite.
- **Common Config**: `--tokens 1024 --local-experts 6 --topk 6 --hidden 5120 --ng 32 --nw 16 --nd 32 --ns 16 --nc 0 --split32 1 --gmm-opt 737 --intra-node auto --combine-intra mesh --qp-ports auto --clock-align 1 --clock-align-mode each --cold-l2 1`.
- **Artifact Sizes (0-byte drift)**:
  - Variant A (`4f8f273`): `full5_distributed.o = 1,246,472 B` (`b4ffb21d...`), `full5_distributed_profiled.o = 1,666,128 B` (`847a6e84...`)
  - Variant B (`1c476ed`, `L2_BYPASS=1`, `10000u`): `1,246,472 B` (`26cfb558...`), `1,666,128 B` (`97682009...`)
  - Variant C (`1c476ed`, `L2_BYPASS=1`, `2000u`): `1,246,472 B` (`bd923e7b...`), `1,666,128 B` (`4ee941f3...`)

---

## Results: `--shared 0` (`F=0, B=68`)

### Cold L2 (20r formal, `--verify 1` 64/64x2 PASS, `global_max_rel = 0.003891`, 0 spikes)

| Variant | `all_ranks_mean` (us) | `slowest_p50` (us) | `slowest_mean` (us) | `slowest_min` (us) | `slowest_p95` (us) | `slowest_max` (us) |
|---|---:|---:|---:|---:|---:|---:|
| **A** (`asc_ldcg`, `10 us`) | **834.46** | **855.66** | 855.85 | 844.50 | 864.81 | 864.81 |
| **B** (`NOTALLOC_KEEP`, `10 us`) | 835.36 (+0.90) | 856.02 (+0.36) | 857.26 (+1.41) | 844.93 | 869.07 | 869.07 |
| **C** (`NOTALLOC_KEEP`, `2 us`) | 834.82 (+0.36) | 856.67 (+1.01) | 855.57 (-0.28) | 846.72 | 864.59 | 864.59 |

### Profile (8r Cold L2) & Ep10 64-Rank Breakdown (`--shared 0`)

| Metric (us) | Variant A | Variant B | Variant C | B - A | C - A |
|---|---:|---:|---:|---:|---:|
| **8r Bench `all_ranks_mean / slowest_p50`** | 834.58 / 855.99 | 836.86 / 857.23 | 835.99 / 857.41 | +2.28 / +1.24 | +1.41 / +1.42 |
| **Ep10 Cluster `mean / p50 / min / max`** | 830.14 / 829.28 / 805.07 / 849.50 | 834.38 / 833.22 / 815.90 / 854.75 | 839.30 / 838.59 / 817.67 / 861.05 | +4.24 / +3.94 | +9.16 / +9.31 |
| **`D_end` (`p50 / mean`)** | 227.09 / 227.24 | 232.28 / 233.12 | 229.82 / 229.84 | +5.19 / +5.88 | +2.73 / +2.60 |
| **`G_end` (`p50 / mean`)** | 667.67 / 668.11 | 668.34 / 669.27 | 668.80 / 669.98 | +0.67 / +1.16 | +1.13 / +1.87 |
| **`g_gmm2_mean` (`p50 / mean`)** | 193.21 / 193.32 | 194.04 / 193.62 | 193.19 / 193.37 | +0.83 / +0.30 | -0.02 / +0.05 |
| **`C_first_reduce` (`p50 / mean`)** | 655.99 / 652.48 | 656.08 / 656.37 | **653.44 / 650.70** | +0.09 / +3.89 | **-2.55 / -1.78** |
| **`C_data_done - G_end` (`p50 / mean`)** | 137.36 / 136.11 | 143.55 / 143.63 | 140.62 / 140.39 | +6.19 / +7.52 | +3.26 / +4.28 |
| **`rd - dd` (`p50 / mean`)** | 17.66 / 21.51 | 13.48 / 17.04 | 20.70 / 24.58 | -4.18 / -4.47 | +3.04 / +3.07 |
| **`C_end - G_end` (`p50 / mean`)** | 162.13 / 162.04 | 165.82 / 165.12 | 170.03 / 169.33 | +3.69 / +3.08 | +7.90 / +7.29 |
| **`c_end - rd` (`p50 / mean`)** | 4.37 / 4.42 | 4.40 / 4.45 | 4.36 / 4.36 | +0.03 / +0.03 | -0.01 / -0.06 |
| **`GMM2` block rank0 `ov_cfr / pre_cfr` mean** | 12.069 (n=41) / 13.187 (n=439) | 11.252 (n=38) / 13.149 (n=442) | 10.718 (n=17) / 13.346 (n=463) | -0.817 / -0.038 | -1.351 / +0.159 |
| **`GMM2` block rank0 `ov_wend / pre_wend` mean** | 12.036 (n=261) / 14.348 (n=219) | 11.771 (n=280) / 14.717 (n=200) | 12.508 (n=265) / 14.172 (n=215) | -0.265 / +0.369 | +0.472 / -0.176 |

---

## Results: `--shared 1` (`F=1, B=76`)

### Cold L2 (20r formal, clean recheck, `--verify 1` 64/64x2 PASS, `global_max_rel = 0.003891`, 0 spikes)

*(Note: An initial `--shared 1` Cold L2 pass hit transient 150 ms all-rank synchronized fabric/host bursts on B epochs 14-17 and C epochs 21-24 where `min_us` and `max_us` across all 64 ranks stayed within 37 us. A clean back-to-back 60-round recheck immediately afterward ran with `0/60` spikes and is reported below.)*

| Variant | `all_ranks_mean` (us) | `slowest_p50` (us) | `slowest_mean` (us) | `slowest_min` (us) | `slowest_p95` (us) | `slowest_max` (us) |
|---|---:|---:|---:|---:|---:|---:|
| **A** (`asc_ldcg`, `10 us`) | 836.23 | 858.59 | 858.12 | 847.67 | 868.89 | 874.49 |
| **B** (`NOTALLOC_KEEP`, `10 us`) | 836.87 (+0.64) | 856.82 (-1.77) | 858.55 (+0.43) | 847.67 | 872.08 | 873.36 |
| **C** (`NOTALLOC_KEEP`, `2 us`) | **835.89 (-0.34)** | **856.78 (-1.81)** | **857.19 (-0.93)** | **844.31** | **867.04** | **869.36** |

### Profile (8r Cold L2) & Ep10 64-Rank Breakdown (`--shared 1`)

| Metric (us) | Variant A | Variant B | Variant C | B - A | C - A |
|---|---:|---:|---:|---:|---:|
| **8r Bench `all_ranks_mean / slowest_p50`** | 834.79 / 852.88 | 840.00 / 861.47 | 834.97 / 856.43 | +5.21 / +8.59 | +0.18 / +3.55 |
| **Ep10 Cluster `mean / p50 / min / max`** | 827.68 / 827.97 / 807.34 / 847.49 | 834.46 / 834.29 / 811.52 / 852.69 | 835.73 / 835.81 / 815.95 / 853.94 | +6.78 / +6.32 | +8.05 / +7.84 |
| **`D_end` (`p50 / mean`)** | 232.35 / 232.63 | 233.70 / 233.77 | 231.00 / 230.95 | +1.35 / +1.14 | -1.35 / -1.68 |
| **`G_end` (`p50 / mean`)** | 720.55 / 720.89 | 725.19 / 724.94 | **720.36 / 720.55** | +4.64 / +4.05 | **-0.19 / -0.34** |
| **`g_gmm2_mean` (`p50 / mean`)** | 190.33 / 190.52 | 190.18 / 190.27 | **189.78 / 190.12** | -0.15 / -0.25 | **-0.55 / -0.40** |
| **`C_first_reduce` (`p50 / mean`)** | 727.05 / 725.40 | 728.93 / 727.76 | **724.47 / 723.18** | +1.88 / +2.36 | **-2.58 / -2.22** |
| **`C_data_done - G_end` (`p50 / mean`)** | 86.61 / 86.67 | 86.76 / 85.95 | 87.05 / 90.72 | +0.15 / -0.72 | +0.44 / +4.05 |
| **`rd - dd` (`p50 / mean`)** | 10.79 / 16.01 | 15.90 / 19.39 | 15.99 / 19.96 | +5.11 / +3.38 | +5.20 / +3.95 |
| **`C_end - G_end` (`p50 / mean`)** | 106.82 / 106.79 | 108.79 / 109.51 | 115.98 / 115.18 | +1.97 / +2.72 | +9.16 / +8.39 |
| **`c_end - rd` (`p50 / mean`)** | 4.09 / 4.11 | 4.11 / 4.17 | 4.37 / 4.50 | +0.02 / +0.06 | +0.28 / +0.39 |
| **`GMM2` block rank0 `ov_wend / pre_wend` mean** | 12.169 (n=292) / 13.788 (n=188) | 11.973 (n=280) / 13.425 (n=200) | 12.160 (n=299) / 13.823 (n=181) | -0.196 / -0.363 | -0.009 / +0.035 |

*(In `--shared 1`, all 480 GMM2 blocks complete before `C_first_reduce ~725 us`, so `ov_wend / pre_wend` splits across the entire sentinel pre-arrival probe window `~388..720 us`.)*
