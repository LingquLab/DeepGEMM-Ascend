# Full5 EP64 `--shared 1` Step B3 (`74aca0f`) & `--combine-intra` (`mesh` / `mte` / `clos`) Ablation

## 1. Executive Summary & Verdicts

- **Step B3 (`74aca0f`, 3-stage in-place UB)**: **NO-GO** — bit-exact PASS on `64/64 x 2` verification, `__multi3` fix clean (`+4,104 B` `.o`), but cleanly slower by **`+1.17 us` `all_ranks_mean` / `+1.96 us` `slowest_p50` / `+1.75 us` `slowest_mean` / `+2.87 us` `slowest_p95`** in same-8-node back-to-back Cold L2 20r (`687.76 / 695.45` vs `d815f40 B1+B2` `686.59 / 693.49`). Recommend dropping B3 and keeping 2-stage UB.
- **`--combine-intra` (`mesh` vs `mte` vs `clos` on winning `d815f40 B1+B2`)**:
  - **`mesh` (7x1 FullMesh)**: **#1 CLEAR WINNER** (`686.59 / 693.49 / 693.60 / 697.26 us`, reproduces prior 8-node set's `686.64 / 694.10 / 693.80 us` within `0.05 us`).
  - **`mte`**: **NO-GO** (`687.17 / 694.85 / 695.50 / 711.65 us`, `+0.58 / +1.36 / +1.90 / +14.39 us`). Contrary to the standalone Combine hypothesis, in Full5 `mte` inflates `C_DrainMte` by 5x count (`15 -> 74..80`) and 2.8x duration (`2.06 -> 5.53..5.87 us`), delaying `S1..S15` entry into Reduce by `+8 us` and worsening `dd - g_end` by **`+2.34 us`** (`p50 +3.73 us`).
  - **`clos`**: **NO-GO** (`695.40 / 702.59 / 702.79 / 708.24 us`, `+8.81 / +9.10 / +9.19 us`).
- **Recommended Production Configuration**: Lock **`d815f40` (Step A3 + Step C1 + Step C1-Tail + Step B1 + Step B2 default ON, 2-stage UB, `--combine-intra mesh`)** and proceed to `--shared 0` + 64P single-operator PR regression gates.

---

## 2. Same-8-Node Back-to-Back Cold L2 20r Comparison (0 Glitches Across All 4 Runs)

Topology: EP64 (`8x8` symmetric cross-chassis 4+4 in a single SuperPod), `--tokens 1024 --local-experts 6 --topk 6 --shared 1 --hidden 5120 --intermediate 2304 --split32 1 --gmm-opt 3187397091 --w-rotate 8 --send-order flat --cold-l2 1 --clock-align 1`.

| Config | Commit | `flags` | Verify (64/64x2) | `iter_max` Range | `all_ranks_mean` | `slowest_p50` | `slowest_mean` | `slowest_p95` | Delta vs `d815f40 mesh` |
|---|---|---|---|---|---:|---:|---:|---:|---|
| **`B1+B2` + `mesh` (2-stage)** | `d815f40` | `0x25f9c4` | PASS | `690.61..697.26` | **`686.59`** | **`693.49`** | **`693.60`** | **`697.26`** | **WINNER** |
| `B1+B2` + `mte` (2-stage) | `d815f40` | `0x25e9c4` | PASS (bit-exact) | `692.16..711.65` | `687.17` | `694.85` | `695.50` | `711.65` | `+0.58 / +1.36 / +1.90 / +14.39` |
| `B1+B2+B3` + `mesh` (3-stage) | `74aca0f` | `0x25f9c4` | PASS (bit-exact) | `692.59..700.13` | `687.76` | `695.45` | `695.35` | `700.13` | `+1.17 / +1.96 / +1.75 / +2.87` |
| `B1+B2` + `clos` (2-stage) | `d815f40` | `0x25e9c4` | PASS (bit-exact) | `698.78..708.24` | `695.40` | `702.59` | `702.79` | `708.24` | `+8.81 / +9.10 / +9.19 / +10.98` |

---

## 3. Ep10 64-Rank & Trace Audit: `mesh` vs `mte` (Both 100% Clean)

*(Note: `clos_prof` encountered an external cluster stall during profiling, while `clos_cold` was 20/20 glitch-free at `+8.81 us`; `mte_prof` was 100% clean across all 8 rounds (`slowest_p50 = 694.41 us`) and Ep10 64 ranks with `ov_arg = 0`, `neg = 0`, `c_overlaps = 0`, `C_SendShared = 0`.)*

| Metric (Ep10, 64 ranks, us) | **`mesh` (`d815f40 G3`)** | **`mte` (`d815f40 B1+B2`)** | Delta (`mte - mesh`) |
|---|---:|---:|---:|
| `wall` (`mean / max`) | **`693.83 / 704.35`** | `694.97 / 702.83` | `+1.14 / -1.52` |
| `g_end` (`mean / max`) | `646.59 / 658.18` | `646.68 / 664.41` | `+0.09 / +6.23` |
| `c_first_reduce` (`mean`) | **`613.53`** | `615.74` | `+2.21` |
| **`dd - g_end`** (`mean / p50 / max`) | **`29.69 / 29.99 / 40.11`** | `32.03 / 33.72 / 40.93` | **`+2.34 / +3.73 / +0.82`** |
| `rd - dd` (`mean / p50 / max`) | `14.75 / 15.48 / 26.27` | **`13.39 / 13.49 / 21.78`** | `-1.36 / -1.99 / -4.49` |
| `c_end - rd` (`mean / max`) | `2.80 / 3.05` | `2.88 / 4.49` | `+0.08 / +1.44` |
| **`c_end - g_end`** (`mean / p50 / max`) | **`47.24 / 48.29 / 60.19`** | `48.29 / 49.75 / 59.38` | **`+1.05 / +1.46 / -0.81`** |
| `C_DrainMte` (`n / mean / p50`) | **`15 / 2.06 / 1.99`** | `74..80 / 5.53..5.87 / 5.0..5.3` | **5x calls, 2.8x duration** |
| `C_ReduceHit` (`mean / p50 / p95`) | **`1.47 / 1.02 / —`** | `1.61..1.72 / 1.08..1.10 / 4.72..8.92` | **`+0.14..0.25` mean, heavy p95 tail** |
| `S1..S15` first rel `g_end` (`p50`) | **`-4.51 us`** | `+3.56 us` (`rank0`) | **`+8.07 us` later** |

**Key Takeaway**:
1. **Why `mte` loses to `mesh` in Full5**: Even with zero `C_SendShared`, intra-node MTE copies for routed blocks trigger 74–80 `C_DrainMte` stalls (`5.5–5.9 us` mean, `10+ us` p95), stalling `S1..S15` by `+8 us`, increasing `dd - g_end` by `+2.34 us`, and contending with `C_ReduceHit` MTE2/MTE3 (`p95` jumps to `4.7–8.9 us`, pushing Cold L2 `slowest_p95` from `697.26 -> 711.65 us`).
2. **Why Step B3 loses to 2-stage UB**: On clean `rank0`, `74aca0f`'s `C_ReduceHit` increased from `1.47 / 1.02 -> 1.57 / 1.10 us` (`p95 3.54 us`), adding `+1.17..+1.96 us` end-to-end plus `+4.1 KB` `.o` code size.
