# EP64 Combine & Full5 Validation: `combine-merge @ 777df12` vs `dev @ 8235b7f`

- **Date (UTC)**: 2026-12-29
- **Topology**: EP64 symmetric cross-chassis 4+4 (front-4 + front-4 within single SuperPod, 0% intra-chassis cross-U-Die, 8/8 nodes clean zero foreign processes)
- **Commits**:
  - Baseline (`dev`): `8235b7f544ece06d6b6c3377f6fe406d59127778`
  - Candidate (final): `777df1222f1d40a99b60960e87dd782603893f90` (`40cb3dc` cleanup + `faafabf` `<Out, RMS>` Reducer sink & extended sentinel + `777df12` `kCombineMaxUBBytes = 220 KiB` runtime `EE1017` fix)
- **Verdict**: **GO FOR PR** — massive `-7.9% ~ -34.4%` `.o` binary size reductions, 4/4 extended sentinel 64P smoke tests PASS (including `--topk 8 --fp32 --rms` and `--topk 10`), standalone MTE zero regression (`-0.55 us`), Full5 `--shared 1` improves `-1.49 / -1.70 us` to a new record **`766.51 / 777.77 us`**, and Full5 `--shared 0` is flat within noise. (Design note: standalone default `--intra-urma auto` resolves to `2/mesh` at `297.43 us` vs explicit `mte` `229.77 us`, `+67.7 us` on standalone without GMM/W contention.)

---

## 1. Binary Size Comparison (`777df12` vs `dev 8235b7f`, 0 compile/link errors)

| Artifact | `dev (8235b7f)` (B) | **`combine-merge (777df12)` (B)** | Delta |
| --- | ---: | ---: | ---: |
| `full5_distributed.o` | 1,263,784 | **1,164,496** | **-99,288 B (-7.86%)** |
| `full5_distributed_profiled.o` | 1,696,320 | **1,478,848** | **-217,472 B (-12.82%)** |
| `full5_distributed_host` | 224,456 | 224,576 | +120 B (+0.05%) |
| `combine.o (plain)` | 302,152 | **206,752** | **-95,400 B (-31.57%)** |
| `combine.o (light)` | 310,936 | **211,216** | **-99,720 B (-32.07%)** |
| `combine.o (full)` | 222,104 | **145,760** | **-76,344 B (-34.37%)** |
| `combine_distributed_host` | 149,624 | 150,008 | +384 B (+0.26%) |

---

## 2. 64P Extended Sentinel Functional Smoke Tests (`T=1024, L=6, H=5120, aivs=32`)

| Case | `faafabf` (before fix) | **`777df12` (220 KiB UB cap)** | Path |
| --- | --- | --- | --- |
| `--topk 6 --fp32 --rms` | PASS (64/64) | **PASS (64/64)** | Whole-row sentinel (192.5 KiB) |
| `--topk 8` (BF16) | PASS (64/64) | **PASS (64/64)** | Whole-row sentinel (192.0 KiB) |
| `--topk 8 --fp32 --rms` | FAIL (`EE1017 / ACL 107000`: `dynUBuf=238592 + 2048 > maxSmSize=229376`) | **PASS (64/64)** | Auto-sliced `q < H` fallback (`<= 220 KiB`) |
| `--topk 10` (BF16) | n/a | **PASS (64/64)** | Auto-sliced `q < H` fallback (`<= 220 KiB`) |

---

## 3. 64P Standalone Combine `plain` (`T=1024, L=6, P=6, H=5120, aivs=32, shared=0, qp_ports=auto`)

All runs: 10 warmup + 20 formal rounds, msprof hardware timing, 64/64 bit-exact, `perf_valid = 8/8`, `foreign_pids = 0`.

| Metric | `dev (8235b7f)` `--intra-urma 0` | **`777df12` `--intra-urma mte`** | `mte` vs `dev` | **`777df12` `--intra-urma auto` (`2/mesh`)** |
| --- | ---: | ---: | ---: | ---: |
| `all_ranks_mean / p50` (us) | 226.666 / 226.526 | **226.102 / 226.035** | **-0.564 / -0.491** | 290.147 / 290.018 |
| Rank mean `[min/p50/p95/max]` (us) | 225.06 / 226.72 / 227.62 / 228.40 | 224.69 / 226.13 / 227.50 / 227.89 | -0.59 (p50) | 288.20 / 290.08 / 292.06 / 293.19 |
| `slowest_p50 / mean` (us) | 230.322 / 230.358 | **229.768 / 230.108** | **-0.554 / -0.250** | 297.428 / 297.025 |
| `slowest_min / p95 / max / std` (us) | 229.18 / 231.79 / 232.42 / 0.92 | 228.58 / 231.91 / 232.87 / 1.17 | flat | 294.65 / 299.06 / 299.65 / 1.40 |
| Per-rank BW p50 (Total / CLOS, GB/s) | 273.16 / 239.01 | **273.82 / 239.59** | +0.24% | 211.53 / 185.09 |
| 64P Agg BW p50 (Total / CLOS, TB/s) | 17.48 / 15.30 | **17.52 / 15.33** | +0.23% | 13.54 / 11.85 |

---

## 4. 64P Full5 Five-Pool Regression (`--split32 1 --gmm-opt 737 --cold-l2 1 --combine-intra mesh`)

All runs: 0 spikes (`>1ms: 0`), 64/64x2 `--verify 1` PASS with bit-exact identical error (`--shared 1`: `max_rel=1.000000`, `max_abs=0.022949 / 0.015259`; `--shared 0`: `max_rel=0.003891`, `max_abs=0.015137 / 0.007812`).

| Scenario & Metric (us) | `dev (8235b7f)` | **`777df12`** | Delta (`777df12 - dev`) |
| --- | ---: | ---: | ---: |
| **`--shared 1` Cold L2 20r `all_ranks_mean`** | 768.00 | **766.51** | **-1.49 us** |
| **`--shared 1` Cold L2 20r `slowest_p50` (interp / host)** | 778.62 / 778.69 | **777.77 / 777.91** | **-0.85 / -0.78 us** |
| **`--shared 1` Cold L2 20r `slowest_mean / min / p95 / max`** | 779.61 / 776.73 / 783.02 / 788.57 | **777.91 / 774.19 / 780.43 / 782.27** | **-1.70 / -2.54 / -2.59 / -6.30 us** |
| **`--shared 1` Ep10 `total_wall` (mean / p50 / max)** | 772.96 / 772.58 / 784.41 | **771.92 / 772.28 / 782.22** | **-1.04 / -0.30 / -2.19 us** |
| **`--shared 1` Ep10 `W_end` / `G_end` / `C_end - G_end` (mean)** | 301.46 / 720.35 / 52.61 | 300.25 / **718.37** / 53.55 | -1.21 / -1.98 / +0.94 us |
| **`--shared 0` Cold L2 20r `all_ranks_mean`** | 721.49 | 722.04 | +0.55 us (+0.08%) |
| **`--shared 0` Cold L2 20r `slowest_p50` (interp / host)** | 737.29 / 737.47 | 738.93 / 740.57 | +1.64 / +3.10 us |
| **`--shared 0` Cold L2 20r `slowest_mean / min / p95 / max`** | 738.91 / 732.66 / 747.50 / 748.54 | 740.26 / 734.71 / 748.10 / 751.29 | +1.35 / +2.05 / +0.60 / +2.75 us |
| **`--shared 0` Ep10 `total_wall` (mean / p50 / max)** | 729.44 / 728.03 / 747.74 | 729.67 / 728.64 / **746.44** | +0.23 / +0.61 / -1.30 us |
| **`--shared 0` Ep10 `W_end` / `G_end` / `rd - dd` (mean)** | 297.80 / 669.37 / 20.00 | 297.32 / **668.33 / 19.15** | -0.48 / -1.04 / -0.85 us |
