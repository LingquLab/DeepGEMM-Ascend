# EP64 Full5 P0 Early-Reduce (`e1c908e`) vs `dev` (`4179572`) Back-to-Back Ablation

- **Date (UTC)**: 2026-12-29
- **Candidate**: `origin/combine-merge @ e1c908eb0949806d34f044f62be5561274b54854` (P0: `S1..S15` enter `reduce_sentinel()` early without waiting for tail URMA/FullMesh CQE `data_done`, polling CQE via `poll_tail_send_finish()` between batches)
- **Baseline**: `origin/codex/megamoe-pooled-dev @ 4179572c8252c85a8a5e98f6e8cc4c8cf2c540e7` (0-diff identical to `d2b6a67`)
- **Topology & Config**: EP64 (8 nodes × 8 NPUs), single SuperPod cross-chassis 4+4, same-job back-to-back A/B, `--split32 1 --gmm-opt 737 --cold-l2 1 --combine-intra mesh --clock-align 1` (`T=1024, E=384, L=6, P=6, H=5120, I=2304, flags=0x1bc4`)
- **Verdict**: **HOLD / ITERATE** — `--shared 0` shows a clean **`-1.79 ~ -2.50 μs`** win, but `--shared 1` regresses **`+1.93 ~ +1.97 μs`** on slowest Cold L2 20r due to `+14.65 μs` delayed `data_done` (`dd - g`: `30.04 → 44.69 μs`).

---

## 1. Incremental Build & Binary Size

| Artifact | `dev (4179572)` | `P0 (e1c908e)` | Delta | SHA256 Prefix |
| --- | ---: | ---: | ---: | --- |
| `full5_distributed.o` | 1,164,496 B | 1,168,800 B | `+4,304 B (+0.37%)` | `1417a435aaeaf51a` |
| `full5_distributed_profiled.o` | 1,500,728 B | 1,513,880 B | `+13,152 B (+0.88%)` | `9fcc241bd2efceb7` |
| `full5_distributed_host` | 224,728 B | 224,728 B | `+0 B (0.00%)` | `e39556503720d33c` |

---

## 2. `--shared 1` (`F=1, B=76`) Back-to-Back Results — REGRESSION (`+1.93 ~ +1.97 μs`)

- **Accuracy (`--verify 1`, 64/64×2)**: Both PASS, bit-exact match (`epoch=1 max_rel=1.000000 max_abs=0.022949`, `epoch=2 max_rel=1.000000 max_abs=0.015259`).
- **Spikes**: 0 spikes > 1 ms across all runs; cluster 100% idle before and after.

### 2.1 Cold L2 20r (`--profile 0`)

| Metric (μs) | `dev (4179572)` | `P0 (e1c908e)` | Delta (`P0 - dev`) |
| --- | ---: | ---: | ---: |
| `all_ranks_mean` | 766.33 | 766.87 | `+0.54` |
| `slowest_min` | 773.89 | 774.51 | `+0.62` |
| `slowest_p50` (per-iter / host) | 776.34 / 776.59 | 778.31 / 778.50 | **`+1.97 / +1.91`** |
| `slowest_mean` | 776.74 | 778.67 | **`+1.93`** |
| `slowest_p95` | 780.11 | 781.31 | `+1.20` |
| `slowest_max` | 782.22 | 783.05 | `+0.83` |

### 2.2 `--profile 1` 8r & Ep10 64-Rank Breakdown

- 8r wall (μs): `dev` `all_ranks_mean=769.21, slowest_p50=777.30 (host 777.65), slowest_mean=780.15` vs `P0` `all_ranks_mean=768.04, slowest_p50=776.05 (host 776.28), slowest_mean=778.51`.

| Ep10 64-Rank Metric (μs) | `dev` mean / p50 / p95 / max | `P0` mean / p50 / p95 / max | Mean Delta |
| --- | --- | --- | ---: |
| `total_wall` | 782.22 / 781.61 / 789.47 / 797.61 | 782.69 / 782.11 / 791.12 / 793.26 | `+0.47` |
| `d_end` | 174.51 / 174.44 / 177.72 / 179.12 | 176.99 / 176.74 / 181.01 / 184.15 | `+2.48` |
| `w_end` | 301.39 / 301.19 / 307.99 / 310.68 | 301.73 / 301.89 / 306.93 / 309.70 | `+0.34` |
| `g_end` | 716.76 / 716.58 / 724.40 / 736.24 | 716.11 / 715.88 / 724.61 / 731.53 | `-0.65` |
| `c_first_reduce` | 673.44 / 677.24 / 690.26 / 699.83 | 674.65 / 675.39 / 688.62 / 690.72 | `+1.21` |
| **`dd - g_end`** | **30.04 / 30.63 / 32.08 / 44.49** | **44.69 / 44.03 / 53.04 / 54.25** | **`+14.65`** |
| **`rd - dd`** | **30.17 / 30.47 / 33.48 / 36.58** | **16.29 / 16.10 / 29.09 / 33.76** | **`-13.88`** |
| **`c_end - g_end`** | **65.46 / 65.26 / 69.01 / 69.64** | **66.57 / 66.46 / 71.05 / 72.32** | **`+1.11`** |
| `c_end - rd` | 5.26 / 5.17 / 5.97 / 7.58 | 5.59 / 5.64 / 6.22 / 6.74 | `+0.33` |

### 2.3 Combine Fine-Grained Trace Audit (`s1`)

All 4 traces: **0 overflow** (`max_ev_tid = 56..61 / 512`), **0 negative durations**, **0 Perfetto overlaps**, exact `1024 C_ReduceHit`, `0 C_ReduceMiss`, `16 C_NotifyReady`.

| Trace | `S1..S15` first hit rel `g_end` (p50/min/max μs) | `S1..S15` hits pre-`dd` / total | `C_TailWait` (n, mean μs) | `C_CEndWait` (μs) |
| --- | --- | --- | --- | ---: |
| `dev` rank0 | `28.3 / 25.8 / 42.1` | `19 / 112` | `0, 0` | 37.31 |
| `dev` slowest rank21 | `27.7 / 21.7 / 33.2` | `0 / 88` | `0, 0` | 37.21 |
| `P0` rank0 | `26.8 / 23.8 / none(999)` | `92 / 92` | `1, 1.51` | 38.69 |
| `P0` slowest rank34 | `26.4 / 24.1 / none(999)` | `1 / 64` | `0, 0` | 35.25 |

---

## 3. `--shared 0` (`F=0, B=68`) Back-to-Back Results — CLEAR WIN (`-1.79 ~ -2.50 μs`)

- **Accuracy (`--verify 1`, 64/64×2)**: Both PASS, bit-exact match (`epoch=1 max_rel=0.003891 max_abs=0.015137`, `epoch=2 max_rel=0.003891 max_abs=0.007812`).
- **Spikes**: 0 spikes > 1 ms across `p0_s0_cold`, `dev_s0_cold`, `p0_s0_prof`. (`dev_s0_prof` was cleanly skipped by the pre-run foreign-occupancy safety gate after `p0_s0_prof` completed; identical-code `d2b6a67_s0_prof` is listed for Ep10 reference.)

### 3.1 Cold L2 20r (`--profile 0`)

| Metric (μs) | `dev (4179572)` | `P0 (e1c908e)` | Delta (`P0 - dev`) |
| --- | ---: | ---: | ---: |
| `all_ranks_mean` | 721.81 | 721.04 | **`-0.77`** |
| `slowest_min` | 731.36 | 731.13 | `-0.23` |
| `slowest_p50` (per-iter / host) | 738.38 / 738.49 | 735.88 / 736.61 | **`-2.50 / -1.88`** |
| `slowest_mean` | 738.67 | 736.88 | **`-1.79`** |
| `slowest_p95` | 744.19 | 742.93 | **`-1.26`** |
| `slowest_max` | 747.27 | 744.71 | **`-2.56`** |

### 3.2 `--profile 1` Ep10 64-Rank Breakdown & Trace Audit (`s0`)

- `P0` 8r wall (μs): `all_ranks_mean=726.70, slowest_p50=742.63 (host 744.56), slowest_mean=746.84` (0 spikes).
- `P0` Ep10 64-rank (μs): `total_wall mean/p50/max = 735.39 / 735.05 / 754.92` (vs `d2b6a67` ref `736.38 / 734.82 / 757.90`), `g_end mean = 668.62`, `dd - g = 49.79` (p50 `49.91`), `rd - dd = 11.04` (p50 `10.62`), **`c_end - g_end = 66.77` (p50 `66.69`) vs `d2b6a67` ref `68.46` (p50 `67.73`) → `-1.69 μs`**, `c_end - rd = 5.95`.
- Trace Audit (`P0 s0` rank0 & slowest rank41): **0 overflow** (`max_ev_tid = 47 / 56`), **0 negative durations**, **0 Perfetto overlaps**, exact `1024 C_ReduceHit`, `1 / 0 C_ReduceMiss`, `16 C_NotifyReady`, `C_TailWait = 16 (mean 3.00 / 1.13 μs)`.
- **`S1..S15` early reduce on `s0`**:
  - `S1..S15` first hit rel `g_end` (p50 / min / max): `26.5 / 22.3 / 32.5 μs` (rank0) and **`24.1 / 22.8 / 25.7 μs`** (slowest rank41).
  - **`S1..S15` hits pre-`dd` / total: `240 / 240` (100%) on both rank0 and slowest rank41!**

---

## 4. Root-Cause Diagnosis & Next-Step Recommendations

1. **Why `--shared 0` wins (`-1.79 ~ -2.50 μs`)**: Without `C_SendShared` / `C_DrainMte` tail after `G_end`, `S1..S15` reach `!push.active && io.mte_idle()` promptly and immediately reduce **240 / 240** tokens before `dd`, cutting `rd - dd` to `11.04 μs` and `c_end - g_end` by `-1.69 μs`.
2. **Why `--shared 1` regresses (`+1.93 ~ +1.97 μs`)**:
   - `C_SendShared` + `C_DrainMte` already occupies `S1..S15` around `G_end`, so entering `reduce_sentinel()` early only advances `S1..S15` first hit by `~1.3–1.5 μs` (`26.4` vs `27.7 μs`).
   - Meanwhile, polling `poll_tail_send_finish()` only **between batches** delays `data_done` by **`+14.65 μs`** (`dd - g`: `30.04 → 44.69 μs`). That keeps `R16..R31`, `W32..W47`, and `S1..S15` in probed mode longer, delays `S0`'s `all_data_done` / `block_free` release, and increases `c_end - rd` by `+0.33 μs`, outweighing the tiny head-start.
3. **Recommended Fixes before Merge**:
   - **Per-token tail CQE polling (or decoupled zero-probe trigger)**: Call `poll_tail_send_finish()` inside the per-token loop (not only between chunks) so `data_done` is published promptly without `+15 μs` lag; optionally decouple `zero_probe` / `W` wake from `S1..S15` `data_done`.
   - **Higher-leverage tail target**: Wake `W32..W47` (16 borrowed Pool-W cores idle since `W_end ≈ 300 μs`) near `G_end` instead of `G_end + 21~28 μs`, and tighten tail chunk size so no single worker serializes 18–24 tokens at the tail.
