# Cross-Cabinet 32+32 EP64 Standalone Combine Regression — Stage 15V (`17fe8c0`) vs `dev` (`a19867b`)

- **Date**: 2026-12-24
- **Purpose**: Pre-PR standalone 64P Combine regression gate (`w_end != epoch` standalone sentinel path) before merging Stage 15V into `codex/megamoe-pooled-dev`
- **Topology & Workload**: 8 nodes × 8 NPUs = **EP64** (`4 + 4` cross-cabinet), `--aivs 32` (`8 Send + 24 Reduce`), `T=1024, L=6 (E=384), P=6, H=5120, BF16, --shared 0, --intra-urma 0, --qp-ports auto, --clock-align 1 --clock-align-mode each`, `mode=plain` (`msprof --task-time=on --aicpu=off --ai-core=off`), `30` iterations (`10` warmup + `20` formal)
- **Baseline (`dev`)**: `origin/codex/megamoe-pooled-dev` @ `a19867b6422d3e3e974901774017b2ff28113fb4`
- **Gold Reference (`15E`)**: `a8418357cef5f420ac846be079c1683e05da19e1` (`235.330 μs` / `17.11 TB/s`)
- **Candidate (`15V`)**: `origin/combine-merge` @ `17fe8c047099a22d40a38ff67ee8b393d829172c`
- **Execution Hygiene**: Clean 8-node `4 + 4` cross-cabinet set, 1 Hz per-device occupancy monitor `performance_valid = true` on 8/8 nodes, **`foreign_pids_total = 0`** across both back-to-back runs, **64/64 bit-exact PASS × 30 iterations** on both builds.

---

## 1. Headline Results (Mean & Slowest-Rank Latency + Aggregate Bandwidth)

Stage 15V (`17fe8c0`) passes the standalone 64P Combine regression gate with **zero accuracy regression** and **exceeds the Stage 15E gold standard (`235.330 μs / 17.11 TB/s`)**:

| Metric (`plain`, 20 formal rounds × 64 ranks) | `dev` (`a19867b`) | Stage 15E Gold (`a841835`) | **`15V` (`17fe8c0`)** | `15V vs dev` | `15V vs 15E` |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Accuracy (all 30 rounds)** | 64/64 PASS | 64/64 PASS | **64/64 PASS** | PASS | PASS |
| **Occupancy (`performance_valid` / `foreign_pids`)** | `true` / `0` | `true` / `0` | **`true` / `0`** | Clean | Clean |
| **`all_ranks_mean` (1,280 rank-epochs)** | 270.837 μs | — | **229.203 μs** | **`-41.634 μs (-15.37%)`** | — |
| `all_ranks_p50` (1,280 rank-epochs) | 270.512 μs | — | **229.051 μs** | **`-41.461 μs (-15.33%)`** | — |
| Per-rank mean `[min / p50 / p95 / max]` | `269.530 / 270.433 / 273.314 / 273.701` | — | **`227.743 / 229.125 / 230.323 / 230.709`** | **`-42.992 μs max`** | — |
| **`slowest_p50` (20 epoch maxima)** | 274.311 μs | 235.330 μs | **232.597 μs** | **`-41.714 μs (-15.21%)`** | **`-2.733 μs (-1.16%)`** |
| **`slowest_mean`** | 274.856 μs | 235.714 μs | **232.805 μs** | **`-42.051 μs (-15.30%)`** | **`-2.909 μs (-1.23%)`** |
| **`slowest_min`** | 273.140 μs | 234.072 μs | **231.678 μs** | **`-41.462 μs (-15.18%)`** | **`-2.394 μs (-1.02%)`** |
| **`slowest_p95` / `max`** | `276.765 / 278.952 μs` | `238.357 / 238.994 μs` | **`233.897 / 234.748 μs`** | **`-42.868 / -44.204 μs`** | **`-4.460 / -4.246 μs`** |
| `slowest_stddev` | 1.331 μs | 1.346 μs | **0.800 μs** | `-0.531 μs` | `-0.546 μs` |
| **Effective BW per rank (Total / CLOS, P50)** | `229.35 / 200.69 GB/s` | `267.35 / 233.93 GB/s` | **`270.49 / 236.68 GB/s`** | **`+41.14 / +35.99 GB/s`** | **`+3.14 / +2.75 GB/s`** |
| **64-Rank Aggregate BW (`slowest_p50` / `all_ranks_mean`)** | `14.68 / 14.87 TB/s` | `17.11 TB/s` | **`17.31 / 17.57 TB/s`** | **`+2.63 / +2.70 TB/s`** | **`+0.20 TB/s`** |
| `first_us_max` / `setup_host_us_max` / `setup_device_us_max` | `832.7 / 788.9 / 107.1 μs` | — | `748.7 / 845.8 / 107.8 μs` | — | — |

---

## 2. Build Artifacts (SHA-256)

| Build | Commit | `combine.o` SHA-256 | `combine_distributed_host` SHA-256 |
| --- | --- | --- | --- |
| `15V` (`plain`) | `17fe8c047099a22d40a38ff67ee8b393d829172c` | `99b861b9606695d6d9e210e02ae538f762f71ce485d9e85a1bd7b190eddd80e8` | `1b9c8f6472c70a721b64ba2b8a7d89640802ca99e3f3271ac1fb4e49f86fba4a` |
| `dev` (`plain`) | `a19867b6422d3e3e974901774017b2ff28113fb4` | `4c239499b22d75772f70dc3712f958c676fb78f3f85e70b5db426f197da7e4d8` | `0d14f6d8dee88dd8cef9a132a0d79ced5d1c29a66a213bd2554467c77a252da4` |

---

## 3. Verdict

**GO FOR PR**: Stage 15V (`17fe8c0`) cleanly clears every pre-PR gate across both full5 pooled execution (`--shared 0`: `737.77 μs` slowest p50 / `727.33 μs` all-ranks mean; `--shared 1`: `795.88 μs` slowest p50 / `783.76 μs` Ep10 cluster mean) and standalone 64P Combine (`232.597 μs` slowest p50 / `229.203 μs` all-ranks mean / `17.31 TB/s` aggregate BW, `-41.714 μs` vs `dev`, `-2.733 μs` faster than Stage 15E gold, 64/64 × 30 bit-exact PASS, `0` foreign PIDs).
