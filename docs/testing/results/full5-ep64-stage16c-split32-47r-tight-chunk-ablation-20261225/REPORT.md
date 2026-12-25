# Full5 EP64 Stage 16C (`8aeeea3`: 47R Tight Watermark 4/8/12 + Tail Bounds [4, 16]) Back-to-Back Ablation vs Stage 16B (`82fcaff`)

- **Date**: 2026-12-25
- **Topology**: 8-node x 8-NPU = **64 ranks (EP64)**, cross-cabinet **4 + 4** (`SP=137`, 4 nodes Cabinet A + 4 nodes Cabinet B), CANN `9.2.2`, **100% clean (zero foreign processes on both `--shared 0` and `--shared 1`)**
- **Workload**: `T=1024, L=6, E=384, P=6, H=5120, I=2304`, `--split32 1 --gmm-opt 737 --cold-l2 1 --intra-node auto --qp-ports auto`, cores `32G+16W+32D+16S+0C` (`d_split=24:8, c_split=16:0`)
- **Candidate (`16C-47R`)**: `origin/combine-merge` @ `8aeeea3c5e0ba1e1f977362550dfbc6a0ac0b7c3` (`8aeeea3`, 1-file change `combine/engine.hpp`: `active > 32` pre-`data_done` watermark/chunk/cap `8/16/24 -> 4/8/12`, `tail_stream` bounds `[8,32] -> [4,16]`, refill `<=4`)
- **Baseline (`16B-47R`)**: `82fcaff5b1dfa8cd883e41fceed59431cd41c0ea` (`82fcaff`, pure 47R + O(1) atomic `reduce_done_count` + early `block_free`)

---

## 1. Executive Summary & Verdict: **NO-GO on 16C — LOCK Stage 16B (`82fcaff`)**

| Mode | Metric | `16B-47R` (`82fcaff`, Baseline) | `16C-47R` (`8aeeea3`, Candidate) | Delta (`16C - 16B`) | Notes |
|---|---|---:|---:|---:|---|
| **`--shared 0` (`F=0, B=68`)** | 64/64 2-epoch Verify | PASS (`0.003891`) | PASS (`0.003891`) | Identical | 100% clean |
| | **Cold L2 `all_ranks_mean`** (20r) | **`720.52 us`** | `728.46 us` | **`+7.94 us`** | 16B reproduces `720.40 -> 720.52` (`+0.12 us`)! |
| | **Cold L2 `slowest_p50`** (20r) | **`738.31 us`** | `742.37 us` | **`+4.06 us`** | `16B` mean `738.70` / min **`731.14`** vs `16C` `742.15 / 736.36` |
| | **Profile `all_ranks_mean` / `slowest_p50`** (8r) | **`722.35 / 736.81 us`** | `731.80 / 745.69 us` | **`+9.45 / +8.88 us`** | |
| | **Ep10 `Cluster Mean / p50`** | **`724.05 / 724.60 us`** | `734.21 / 734.25 us` | **`+10.16 / +9.65 us`** | `16B` Fastest **`711.46`**, Slowest **`737.46`** vs `16C` `725.23 / 743.02` |
| | **Ep10 `C_end - G_end`** (p50 / mean) | **`59.42 / 59.65 us`** | `68.49 / 68.71 us` | **`+9.07 / +9.06 us`** | `rd - dd` mean `20.66 -> 29.86` (**`+9.20 us`**) |
| | **Ep10 `C_end - red_done`** (p50 / mean) | `4.23 / 4.30 us` | `4.22 / 4.24 us` | `-0.01 / -0.06 us` | O(1) finish unchanged |
| **`--shared 1` (`F=1, B=76`)** | 64/64 2-epoch Verify | PASS (`0.003891`) | PASS (`0.003891`) | Identical | 100% clean |
| | **Cold L2 `all_ranks_mean`** (20r) | **`781.18 us`** | `790.69 us` | **`+9.51 us`** | 16B reproduces `781.68 -> 781.18` (even better!) |
| | **Cold L2 `slowest_p50`** (20r) | **`793.05 us`** | `801.22 us` | **`+8.17 us`** | `16B` mean `793.07` / min **`788.52`** (`iters p50 792.28`) vs `16C` `801.28 / 797.95` |
| | **Profile `all_ranks_mean` / `slowest_p50`** (8r) | **`782.23 / 793.45 us`** | `789.52 / 800.80 us` | **`+7.29 / +7.35 us`** | |
| | **Ep10 `Cluster Mean / p50`** | **`783.93 / 783.88 us`** | `792.88 / 791.81 us` | **`+8.95 / +7.93 us`** | `16B` Fastest **`767.15`**, Slowest **`798.20`** vs `16C` `783.77 / 810.63` |
| | **Ep10 `C_end - G_end`** (p50 / mean) | **`65.05 / 65.14 us`** | `74.28 / 74.06 us` | **`+9.23 / +8.92 us`** | `rd - dd` mean `29.60 -> 36.97` (**`+7.37 us`**) |
| | **Ep10 `C_end - red_done`** (p50 / mean) | `4.14 / 4.20 us` | `4.51 / 4.49 us` | `+0.37 / +0.29 us` | |

---

## 2. 48-Worker (`0..47`) Trace Proof: Alignment Improved, Per-Token Throughput Collapsed `2.0x–2.8x`

| Mode & Trace | `S` Toks (sum) / `us/tok` (p50) | `R` Toks (sum) / `us/tok` (p50) | `W` Toks (sum) / `us/tok` (p50) | Group End Alignment (`S / R / W`) |
|---|---|---|---|---|
| **`s0` `16B` Rank 0** | `188` / `1.382` | `500` / `1.644` | `336` / **`1.137`** | `714.2 / 712.4 / 710.5` |
| **`s0` `16C` Rank 0** | `251` / `1.856` | `490` / `2.547` | `283` / **`2.475`** (`2.2x` slower!) | `736.3 / 736.4 / 736.4` (`0.1 us` aligned, `+22 us` slower!) |
| **`s0` `16B` Slowest Rank 5** | `136` / **`1.044`** | `592` / `1.535` | `296` / **`0.908`** | `721.0 / 731.2 / 733.5` |
| **`s0` `16C` Slowest Rank 63** | `270` / `1.695` | `485` / `2.431` | `269` / **`2.547`** (`2.8x` slower!) | `739.1 / 739.1 / 738.8` (`0.3 us` aligned, `+5.6 us` slower!) |
| **`s1` `16B` Rank 0** | `172` / `1.931` | `464` / `1.784` | `388` / **`1.246`** | `770.7 / 770.4 / 772.8` |
| **`s1` `16C` Rank 0** | `287` / `1.970` | `427` / `2.321` | `310` / **`2.825`** (`2.3x` slower!) | `795.8 / 795.8 / 795.2` (`+23 us` slower!) |
| **`s1` `16B` Slowest Rank 28** | `186` / `2.269` | `436` / `2.117` | `402` / **`1.279`** | `794.0 / 794.1 / 793.4` (`0.7 us` aligned!) |
| **`s1` `16C` Slowest Rank 56** | `244` / `2.383` | `406` / `2.661` | `374` / **`2.527`** (`2.0x` slower!) | `805.4 / 805.6 / 806.1` (`+12 us` slower!) |

### Root-Cause Lesson (Why `16B` Is the Optimal Operating Point)
1. **`16C` achieved `0.1–0.7 us` `S/R/W` end alignment, yet regressed `+8 to +10 us` across BOTH modes** because shrinking the chunk/cap/watermark to `4/8/12` and `[4, 16]` broke the long unbroken 3-stage `zero_probe_stream` bursts, multiplying atomic cursor claims + `prepare_sentinel_meta` stalls + 47-core simultaneous HBM/UB contention (`W` throughput collapsed from **`0.91–1.28 us/tok`** in `16B` down to **`2.48–2.83 us/tok`** in `16C`!).
2. **Stage 16B (`82fcaff`) confirmed rock-solid, repeatable all-time records across two independent clean runs**:
   - `--shared 1`: Cold L2 `all_ranks_mean` **`781.18–781.68 us`** (`-4.0 to -4.5 us` vs `15V`), `slowest_p50` **`792.47–793.05 us`** (`min 788.34–788.52 us`), `C_end - G_end` **`65.14–65.60 us`** (`-8.0 to -8.5 us` vs `15V`).
   - `--shared 0`: Cold L2 `all_ranks_mean` **`720.40–720.52 us`** (`-6.4 us` vs `15V`), `slowest_p50` **`738.31–738.47 us`** (`min 731.14–732.26 us`), Ep10 `Cluster Mean` **`724.05–727.15 us`** (`Fastest 711.46 us`), `C_end - G_end` **`59.60–59.65 us`** (`-7.0 us` vs `15V`).
3. **Recommendation**: Drop `16C` (`8aeeea3`), **lock Stage 16B (`82fcaff`)**, run 64P standalone Combine regression if needed, and merge `16B` into `codex/megamoe-pooled-dev`.
