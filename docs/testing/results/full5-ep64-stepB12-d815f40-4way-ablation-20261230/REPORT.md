# Full5 EP64 `--shared 1` Step B1 + B2 Four-Way Pure Ablation (`d815f40`)

## 1. Test Scope & Verdict

- **Candidate**: `codex/megamoe-pooled-wgs-v2-c1 @ d815f401975ec66fcf171aa517eb97bd112c318b` (rebased onto `codex/megamoe-pooled-dev @ 9b1b14e`, containing Step A3 + Step C1 + Step C1-Tail locked baseline + toggleable Step B1 `--early-w-reduce 0/1` and Step B2 `--send-early-reduce 0/1`).
- **Topology & Config**: EP64 (`8x8` symmetric cross-chassis 4+4 in a single SuperPod), `--tokens 1024 --local-experts 6 --topk 6 --shared 1 --hidden 5120 --intermediate 2304 --split32 1 --gmm-opt 3187397091 --w-rotate 8 --send-order flat --cold-l2 1 --combine-intra mesh --clock-align 1`. All 4 groups executed back-to-back on the exact same clean 8-node set (`post_clean = true`), using identical compiled binaries (`full5_distributed.o = 1,338,472 B`, `full5_distributed_profiled.o = 1,699,832 B`, `full5_distributed_host = 225,024 B`).
- **Verdict**:
  - **Step B1 (`--early-w-reduce 1`)**: **GO** (`-2.84 us` `all_ranks_mean`, `-4.93 us` `slowest_mean`, `-9.73 us` `slowest_p95` standalone).
  - **Step B2 (`--send-early-reduce 1`, per-token polled P0)**: **NEUTRAL standalone** (`+0.80 / -0.07 us`, zero `dd` lag), **STRONG GO when paired with B1** (unlocks super-linear synergy).
  - **B1 + B2 Combined (`1/1`)**: **STRONG GO** — pushes Cold L2 20r to **`all_ranks_mean = 686.64 us` / `slowest_p50 = 694.10 us` / `slowest_mean = 693.80 us` / `slowest_p95 = 696.47 us`** (`-5.40 / -7.34 / -7.76 / -13.72 us` vs `0/0` locked baseline; **`-17.56 us` `all_ranks_mean` vs PR #29 `10e5e78`**) and cuts Ep10 Combine exposed tail `c_end - g_end` to **`47.24 us`** (first time below `50 us`!).

---

## 2. Cold L2 20-Round 4-Way Pure Ablation (0 Glitches Across All 4 Runs)

| Group | `flags` | B1 / B2 | Verify (64/64x2) | `iter_max` Range (us) | `all_ranks_mean` | `slowest_p50` | `slowest_mean` | `slowest_p95` | Delta vs `0/0` (`all / p50 / sl_mean / p95`) |
|---|---|---|---|---|---:|---:|---:|---:|---|
| **Group 0 (`0/0`)** | `0x2539c4` | `0 / 0` | *(baseline)* | `695.43..710.19` | `692.04` | `701.44` | `701.56` | `710.19` | baseline |
| **Group 1 (`1/0`, B1)** | `0x2579c4` | `1 / 0` | **PASS** (bit-exact) | `692.47..700.46` | **`689.20`** | **`696.58`** | **`696.63`** | **`700.46`** | **`-2.84 / -4.86 / -4.93 / -9.73`** |
| **Group 2 (`0/1`, B2)** | `0x25b9c4` | `0 / 1` | **PASS** (bit-exact) | `697.81..706.17` | `692.84` | `700.99` | `701.49` | `706.17` | `+0.80 / -0.45 / -0.07 / -4.02` |
| **Group 3 (`1/1`, B1+B2)** | `0x25f9c4` | **`1 / 1`** | **PASS** (bit-exact) | **`690.69..696.47`** | **`686.64`** | **`694.10`** | **`693.80`** | **`696.47`** | **`-5.40 / -7.34 / -7.76 / -13.72`** |

All 3 verified groups (`g1`, `g2`, `g3`) matched `dev` bit-for-bit on `64/64 x 2` epochs (`ep1 max_abs = 0.022949`, `ep2 max_abs = 0.015259`, `max_rel = 1.000000`).

---

## 3. Ep10 64-Rank Breakdown & Profile 8r

*(Note: `g3_prof` had 7/8 clean rounds including Ep10 with `slowest_p50 = 694.51 us` and 1 non-Ep10 round affected by an external 34s cluster jitter; Ep10 itself is 100% clean across all 64 ranks.)*

| Metric (Ep10, 64 ranks, us) | `6961c98` (`0/0` ref) | **Group 1 (`1/0` B1)** | **Group 2 (`0/1` B2)** | **Group 3 (`1/1` B1+B2)** |
|---|---:|---:|---:|---:|
| `Profile 8r slowest_p50` | `703.38` | `696.91` | `700.79` | **`694.51`** |
| `wall` (`mean / max`) | `703.80 / 714.05` | `698.76 / 705.94` | `701.73 / 711.19` | **`693.83 / 704.35`** |
| `d_end` (`mean`) | `170.92` | `169.15` | `170.60` | `169.99` |
| `w_end` (`mean`) | `481.78` | `481.83` | `479.59` | `480.92` |
| `g_end` (`mean / max`) | `646.01 / 658.4` | `645.57 / 659.94` | `643.46 / 657.07` | `646.59 / 658.18` |
| `c_first_reduce` (`mean`) | `~631` | `615.08` | `618.68` | **`613.53`** |
| **`dd - g_end`** (`mean / p50 / max`) | `30.98 / 31.3 / 44.3` | `29.11 / 29.60 / 41.26` | `32.34 / 32.60 / 48.16` | **`29.69 / 29.99 / 40.11`** |
| **`rd - dd`** (`mean / p50 / max`) | `22.21 / — / 33.8` | `21.16 / 21.52 / 26.11` | `23.08 / 23.32 / 35.97` | **`14.75 / 15.48 / 26.27`** |
| **`c_end - rd`** (`mean / max`) | `2.70 / 3.4` | `2.92 / 3.40` | `2.86 / 3.41` | **`2.80 / 3.05`** |
| **`c_end - g_end` (exposed tail)** (`mean / p50 / max`) | `55.89 / — / 66.2` | `53.18 / 53.61 / 66.76` | `58.27 / 59.36 / 63.07` | **`47.24 / 48.29 / 60.19`** |

---

## 4. Trace Audit & Super-Linear Synergy Root Cause

All 6 pulled Chrome traces (`g1`, `g2`, `g3` x `{rank0, slowest}`) passed structural integrity checks cleanly:
- `ov_arg = 0`, `neg = 0`, `c_overlaps = 0` (Combine `C_*` spans), `C_SendShared = 0`, `C_DrainMte p50 = 1.92..2.17 us`, `SharedGMM2 sum32 = 26.8..27.2 us` (zero contention with Pool G Fixpipe BF16 atomic writes).

| Trace (`rank0` / `slowest`) | `W32..W47` first rel `g_end` (`min / p50`) | `S1..S15` first rel `g_end` (`min / p50`) | `C_TailWait` (`mean / p50`) | Pre-`dd` tokens (`S + R + W = Total / 1024`) |
|---|---|---|---|---|
| **G1 (`1/0` B1)** `rank0` | `-38.23 / -29.20 us` | `+21.11 / +27.01 us` | `12.53 / 13.84 us` | `45 + 329 + 406 = 780 / 1024 (76.2%)` |
| **G1 (`1/0` B1)** `rank45` | `-34.28 / -29.81 us` | `+11.24 / +16.09 us` | `10.37 / 9.93 us` | `138 + 340 + 440 = 918 / 1024 (89.6%)` |
| **G2 (`0/1` B2)** `rank0` | `+22.31 / +24.50 us` | `-0.50 / +3.28 us` | `2.88 / 0.72 us` | `222 + 420 + 151 = 793 / 1024 (77.4%)` |
| **G2 (`0/1` B2)** `rank55` | `+18.90 / +21.13 us` | `-4.64 / -0.21 us` | `2.01 / 0.79 us` | `131 + 301 + 0 = 432 / 1024 (42.2%)` |
| **G3 (`1/1` B1+B2)** `rank0` | **`-40.15 / -33.69 us`** | **`-8.02 / -4.51 us`** | **`3.23 / 0.71 us`** | **`208 + 335 + 431 = 974 / 1024 (95.1%)`** |
| **G3 (`1/1` B1+B2)** `rank31` | **`-26.30 / -21.15 us`** | **`-6.89 / -2.13 us`** | **`2.85 / 1.00 us`** | **`158 + 279 + 370 = 807 / 1024 (78.8%)`** |

**Why B1 + B2 is super-linear (`-7.76 us` combined vs `-4.93` + `-0.07` individually)**:
1. **Per-token `poll_tail_send_finish()` completely fixes the old P0 `+14.7 us` `dd` regression**: `dd - g_end` stays flat at `29.69 us` in G3 (`C_TailWait p50` cut from `13.84 -> 0.71 us`), with minimal `C_ReduceMiss` (`7 / 0`).
2. **All 47 reducers (`16 W + 16 R + 15 S`) join before `g_end` in G3**: In pure B1, `S1..S15` still wait `~13 us` in `C_TailWait` leaving ~244 post-`dd` tokens; in pure B2, `W32..W47` stay asleep until `g_end + ~21 us` leaving ~592 tokens on the slowest rank. Turning both on eliminates both bottlenecks simultaneously, raising pre-`dd` completion to **95.1% (rank0) / 78.8% (slowest)** and slashing `rd - dd` from **`22.21 -> 14.75 us`** (`-7.46 us`), cutting total Ep10 Combine exposure to **`47.24 us`**.

## 5. Recommendation

- **Default ON for both Step B1 and Step B2** (`--early-w-reduce 1 --send-early-reduce 1`, keeping CLI toggles for ablation), locking in **`686.64 us` `all_ranks_mean` / `693.80 us` `slowest_mean` / `696.47 us` `slowest_p95`**.
- Proceed to `--shared 0` and 64P single-operator regression gates before PR merge (or stack Step B3 3-stage in-place UB if further `rd - dd` reduction is targeted).
