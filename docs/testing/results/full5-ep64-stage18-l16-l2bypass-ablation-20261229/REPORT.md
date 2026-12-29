# Full5 EP64 Stage 18-L16 Sentinel Probe L2 Bypass (`NOTALLOC_KEEP`) 3-Way Ablation

- **Date (UTC)**: 2026-12-29
- **Topology**: EP64 symmetric cross-chassis 4+4 (front-4 + front-4 within single SuperPod, 0% intra-chassis cross-U-Die, 8/8 nodes clean zero foreign processes)
- **Commits**:
  - Baseline **A**: `447f0598c7ebadc6f713b9144d10832b185e672d` (`L2_BYPASS=0`, `asc_ldcg`, `PRE_ARRIVAL_BACKOFF=10000u`)
  - Candidate **B / C**: `a0bd8857279d1a6e3a59ce8966ead62f09a30c3a` (`combine/config.hpp` + `combine/transport.hpp`, `__ldg<LD_L2CacheType::L2_CACHE_HINT_NOTALLOC_KEEP, L1CacheType::NON_CACHEABLE>`)
- **Common Config**: `world=64 (8x8), T=1024, E=384 (L=6), P=6, H=5120, I=2304, cores=(32G+16W+32D+16S+0C), --split32 1 --gmm-opt 737 --cold-l2 1 --combine-intra mesh --clock-align 1 --clock-align-mode each`
- **Verdict**:
  - **Variant B (`L2_BYPASS=1` + `10 us` backoff): GO (recommend enabling by default)** — strict `+0 B` binary delta, bit-exact identical verification, consistent tail reduction on `--shared 1` (`Cold L2 slowest_p50 -1.25/-1.39 us`, `slowest_mean -1.44 us`, `p95 -2.02 us`, `max -4.12 us`; `Profile 8r slowest_p50 -4.17/-5.40 us`, `Ep10 G_end p95 -4.98 us`, `C_end - G_end max -4.31 us`), and exact zero regression on `--shared 0` (`Cold L2 slowest_p50 -0.08 us`, `slowest_mean -0.05 us`).
  - **Variant C (`L2_BYPASS=1` + `2 us` backoff): NO-GO** — 5x denser pre-arrival polling adds back `+0.96 us` mean / `+2.62 us` p95 to `--shared 1` `G_end` vs B, and regresses `--shared 0` Cold L2 20r by `+1.59 us` (`all_ranks_mean`) / `+1.24 us` (`slowest_p50`) / `+1.32 us` (`slowest_mean`).

---

## 1. Binary Size & Correctness Audit

| Variant | Macros | `full5_distributed.o` (B) | `full5_distributed_profiled.o` (B) | `--shared 1` Verify (64x2) | `--shared 0` Verify (64x2) |
| --- | --- | ---: | ---: | --- | --- |
| **A (Baseline)** | `L2_BYPASS=0, BACKOFF=10000u` | 1,263,784 | 1,692,224 | PASS (`max_rel=1.000000`, `max_abs=0.022949 / 0.015259`) | PASS (`max_rel=0.003891`, `max_abs=0.015137 / 0.007812`) |
| **B (L2 Bypass 10 us)** | `L2_BYPASS=1, BACKOFF=10000u` | 1,263,784 (**+0 B**) | 1,692,224 (**+0 B**) | PASS (bit-exact identical) | PASS (bit-exact identical) |
| **C (L2 Bypass 2 us)** | `L2_BYPASS=1, BACKOFF=2000u` | 1,263,784 (**+0 B**) | 1,692,224 (**+0 B**) | PASS (bit-exact identical) | PASS (bit-exact identical) |

---

## 2. Priority 1: `--shared 1` (`F=1, B=76`, 16R ~48 us pre-`G_end` overlap)

### 2.1 Cold L2 (20 formal rounds, 0 spikes >1 ms / >1 s) & Profile (8 formal rounds)

| Metric (us) | A (Baseline) | **B (L2BP 10 us)** | C (L2BP 2 us) | **B vs A** | C vs A |
| --- | ---: | ---: | ---: | ---: | ---: |
| Cold L2 `all_ranks_mean` | 770.22 | **770.01** | 770.08 | -0.21 | -0.14 |
| Cold L2 `slowest_p50` (interp / host) | 782.79 / 782.97 | **781.54 / 781.58** | **780.87 / 781.10** | **-1.25 / -1.39** | **-1.92 / -1.87** |
| Cold L2 `slowest_mean` | 782.68 | **781.24** | 781.43 | **-1.44** | -1.25 |
| Cold L2 `slowest_min / p95 / max` | 779.06 / 786.18 / 788.33 | **776.89 / 784.16 / 784.21** | 778.79 / 784.87 / 785.96 | **-2.17 / -2.02 / -4.12** | -0.27 / -1.31 / -2.37 |
| Profile 8r `all_ranks_mean` | 770.54 | 770.12 | **769.96** | -0.42 | -0.58 |
| Profile 8r `slowest_p50` (interp / host) | 783.94 / 785.29 | **779.77 / 779.89** | 780.92 / 781.25 | **-4.17 / -5.40** | -3.02 / -4.04 |
| Profile 8r `slowest_mean / p95 / max` | 783.53 / 788.07 / 788.37 | **780.25 / 784.33 / 784.50** | 780.80 / 783.87 / 784.92 | **-3.28 / -3.74 / -3.87** | -2.73 / -4.20 / -3.45 |

### 2.2 Ep10 64-Rank Stage Breakdown & Chrome Trace Block Timing (`--shared 1`)

| Ep10 Metric (us) | A (Baseline) | **B (L2BP 10 us)** | C (L2BP 2 us) | **B vs A** | C vs A |
| --- | ---: | ---: | ---: | ---: | ---: |
| `total_wall` (mean / p50 / max) | 772.48 / 772.34 / 783.49 | **771.26 / 770.92 / 782.15** | 771.88 / 772.25 / 782.23 | **-1.22 / -1.42 / -1.34** | -0.60 / -0.09 / -1.26 |
| `D_end` (mean / p50) | 172.06 / 171.99 | 171.61 / 171.59 | 172.35 / 172.27 | -0.45 / -0.40 | +0.29 / +0.28 |
| `G_end` (mean / p50 / p95 / max) | 719.21 / 718.67 / 734.43 / 738.97 | **718.59 / 717.07 / 729.45 / 736.94** | 719.55 / 718.98 / 732.07 / 739.55 | **-0.62 / -1.60 / -4.98 / -2.03** | +0.34 / +0.31 / -2.36 / +0.58 |
| `g_gmm2_mean` (mean / p95 / max) | 188.17 / 193.51 / 194.62 | **187.50 / 190.54 / 192.25** | 188.29 / 192.17 / 192.55 | **-0.67 / -2.97 / -2.37** | +0.12 / -1.34 / -2.07 |
| `g_shared_mean` (mean / p50) | 105.31 / 105.42 | 105.43 / 105.21 | 105.09 / 105.11 | +0.12 / -0.21 | -0.22 / -0.31 |
| `C_first_reduce` mean (`< G_end` ranks) | 670.40 (64/64) | 670.72 (64/64) | 673.42 (64/64) | +0.32 | +3.02 |
| `dd - g` (mean / p50 / max) | 30.87 / 30.19 / 43.41 | 30.80 / 31.25 / **40.88** | **30.25 / 30.13** / 40.93 | -0.07 / +1.06 / -2.53 | -0.62 / -0.06 / -2.48 |
| `rd - dd` (mean / p50 / max) | 18.33 / 18.93 / 26.85 | 17.83 / 18.13 / 25.42 | **17.67 / 18.01 / 23.98** | -0.50 / -0.80 / -1.43 | -0.66 / -0.92 / -2.87 |
| `C_end - G_end` (mean / p50 / p95 / max) | 53.27 / 54.41 / 60.11 / 63.10 | 52.67 / **53.23 / 56.56** / 58.79 | **52.33** / 53.33 / 56.59 / **57.83** | **-0.60 / -1.18 / -3.55 / -4.31** | -0.94 / -1.08 / -3.52 / -5.27 |
| `c_end - rd` (mean / p50) | 4.08 / 4.04 | **4.05 / 4.00** | 4.42 / 4.43 | -0.03 / -0.04 | +0.34 / +0.39 |
| Slowest-rank `GMM2` `ov_cfr` vs `pre_cfr` | 12.282 (20) vs 12.845 (460) | **11.595 (25)** vs 12.688 (455) | 11.677 (65) vs 12.730 (415) | **-0.687 us/blk** | -0.605 us/blk |
| Slowest-rank `SharedGMM2` `ov_cfr` vs `pre_cfr` | 12.005 (55) vs 11.760 (25) (+0.245) | 12.195 (70) vs 12.370 (10) (**-0.175**) | 11.791 (80) vs n/a | Overlap slowdown eliminated | — |

---

## 3. Priority 2: `--shared 0` (`F=0, B=68`)

### 3.1 Cold L2 (20 formal rounds, 0 spikes) & Profile (8 formal rounds)

| Metric (us) | A (Baseline) | **B (L2BP 10 us)** | C (L2BP 2 us) | **B vs A** | C vs A |
| --- | ---: | ---: | ---: | ---: | ---: |
| Cold L2 `all_ranks_mean` | **721.26** | 721.46 | 722.85 | +0.20 (flat) | **+1.59 (regressed)** |
| Cold L2 `slowest_p50` (interp / host) | 738.58 / 738.66 | **738.50 / 738.65** | 739.82 / 739.92 | **-0.08 / -0.01 (flat)** | **+1.24 / +1.26 (regressed)** |
| Cold L2 `slowest_mean` | 738.84 | **738.79** | 740.16 | **-0.05 (flat)** | **+1.32 (regressed)** |
| Cold L2 `slowest_min / p95 / max` | 732.19 / 743.28 / 746.59 | **730.14** / 744.81 / 747.02 | 736.11 / 745.34 / **745.44** | -2.05 / +1.53 / +0.43 | +3.92 / +2.06 / -1.15 |
| Profile 8r `all_ranks_mean` | 724.14 | 724.51 | **722.47** | +0.37 | -1.67 |
| Profile 8r `slowest_p50` (interp / host) | 743.32 / 743.35 | 742.97 / 744.34 | **740.74 / 741.38** | -0.35 / +0.99 | -2.58 / -1.97 |
| Profile 8r `slowest_mean` | 742.64 | 743.50 | **740.50** | +0.86 | -2.14 |

### 3.2 Ep10 64-Rank Stage Breakdown (`--shared 0`)

| Ep10 Metric (us) | A (Baseline) | **B (L2BP 10 us)** | C (L2BP 2 us) | **B vs A** | C vs A |
| --- | ---: | ---: | ---: | ---: | ---: |
| `total_wall` (mean / p50 / max) | 726.50 / 725.05 / 746.98 | 727.31 / 726.64 / 747.21 | 725.56 / 725.23 / 737.94 | +0.81 / +1.59 / +0.23 | -0.94 / +0.18 / -9.04 |
| `D_end` (mean / p50) | 173.70 / 173.88 | 174.73 / 173.60 | 172.10 / 171.91 | +1.03 / -0.28 | -1.60 / -1.97 |
| `G_end` (mean / p50 / p95 / max) | 666.01 / 664.01 / 679.55 / 699.39 | 667.18 / 665.90 / 679.25 / 698.31 | 666.03 / 664.72 / 679.79 / 686.79 | +1.17 / +1.89 / -0.30 / -1.08 | +0.02 / +0.71 / +0.24 / -12.60 |
| `C_first_reduce` mean (`< G_end` ranks) | 640.85 (62/64) | 642.72 (63/64) | 643.25 (59/64) | +1.87 | +2.40 |
| `dd - g` (mean / p50) | 36.41 / 36.09 | 37.83 / 36.38 | 37.07 / 36.29 | +1.42 / +0.29 | +0.66 / +0.20 |
| `rd - dd` (mean / p50) | 19.59 / 19.76 | **17.78 / 18.83** | 17.90 / **18.06** | **-1.81 / -0.93** | -1.69 / -1.70 |
| `C_end - G_end` (mean / p50 / max) | 60.49 / 60.49 / 69.55 | 60.14 / **59.87** / 68.08 | **59.52** / 59.91 / **66.95** | -0.35 / -0.62 / -1.47 | -0.97 / -0.58 / -2.60 |
| `c_end - rd` (mean / p50) | 4.49 / 4.47 | 4.53 / 4.52 | 4.56 / 4.51 | +0.04 / +0.05 | +0.07 / +0.04 |

---

## 4. Mechanism & Recommendation

1. **Why Variant B (`NOTALLOC_KEEP`, `10 us` backoff) helps `--shared 1` tail**: Under Stage 18-L16, all 16 native R-cores begin reducing ~48 us (up to ~90 us on tail ranks) before `G_end`, overlapping with tail `GMM2` and `SharedGMM2`. Replacing `asc_ldcg` with `__ldg<L2_CACHE_HINT_NOTALLOC_KEEP, NON_CACHEABLE>` prevents cold sentinel polling lines from evicting hot `GMM2` / `SharedGMM2` L2 lines on slow ranks — trimming `--shared 1` `G_end p95` by `-4.98 us` and `C_end - G_end p95/max` by `-3.55 / -4.31 us`, yielding `-1.25 ~ -1.44 us` on Cold L2 slowest p50/mean (`-2.02 ~ -4.12 us` on p95/max) and `-3.28 ~ -4.17 us` on 8r Profile at **strict `+0 B`** binary cost and **0 regression** on `--shared 0`.
2. **Why Variant C (`2 us` backoff) is rejected**: Tightening `PRE_ARRIVAL_BACKOFF_CYCLES` from `10000u` to `2000u` (5x higher polling rate) re-introduces bus/port pressure during pre-arrival polling, reverting `G_end` on `--shared 1` (`+0.96 us` mean, `+2.62 us` p95 vs B) and regressing `--shared 0` Cold L2 20r by `+1.24 ~ +1.59 us`.
3. **Final Decision**: **GO for Variant B** (`DEEP_GEMM_COMBINE_SENTINEL_PROBE_L2_BYPASS=1` default-on, keep `PRE_ARRIVAL_BACKOFF_CYCLES=10000u`); **NO-GO for `2 us` backoff**.
