# EP64 `--shared 1` Option B (`cf1ad54`) Ablation: Dispatch Contiguous `return_id` + Combine Coalesced WQE

- **Date (UTC)**: 2026-12-30
- **Candidate**: `origin/codex/megamoe-pooled-combine-coalesce @ cf1ad545837060c356b42a01272d6a29c0ca4778`
- **Baseline**: `origin/codex/megamoe-pooled-dev @ 3f82a0d` (PR #31 merged; clean `front8` baseline `685.92 / 692.38 us`)
- **Build Size**: `full5_distributed.o = 1,342,760 B` (`+4,112 B / +4.0 KB` vs `3f82a0d`), `full5_distributed_profiled.o = 1,708,216 B` (`+4.0 KB`), `full5_distributed_host = 224,864 B`.
- **Accuracy (`--verify 1`, 64/64 x 2)**: Group 1 (`--combine-coalesce 1`, `flags=0x425f9c4`) **100% bit-exact PASS** (`335,544,320` elems, `ep1 max_abs=0.022949`, `ep2 max_abs=0.015259`).
- **Verdict**: **NO-GO** — across BOTH `front8` and `back8` symmetric 8-node halves (all 16 nodes idle pre/post), `--combine-coalesce 1` is consistently **`+1.5 ~ +2.3 us` slower than `--combine-coalesce 0`** and **`+3.3 ~ +5.4 us` slower than `dev 3f82a0d`**, with minimal `dd - g_end` gain (`-1.41 us`, still `+2.30 us` above `dev`). In addition, all 4 Cold L2 runs of `cf1ad54` (both `cc=1` and `cc=0`) exhibited sporadic 2.5–54.7 ms spikes despite all 16 local nodes being idle.

---

## 1. End-to-End Cold L2 20r & Profile 8r Summary (`--shared 1`)

| Topology & Run | Group (`flags`) | `slowest_p50` (us) | Raw `slowest_mean` / `p95` (us) | Clean-iter Range / Mean (aux) | Delta p50 vs `G0` / `dev` |
| --- | --- | ---: | ---: | --- | --- |
| `front8` **`dev 3f82a0d`** (0/20 spikes) | Baseline (`0x25f9c4`) | **692.38** | **692.81 / 695.36** (`all=685.92`) | `690.12..695.36` (20/20 clean) | — / Baseline |
| `front8` `g1_cc1_cold` | `coalesce=1` (`0x425f9c4`) | 696.00 | 818.11 / 1931.03 (`all=808.21`) | min `693.51` (1-2 spikes) | **`+2.32` / `+3.62`** |
| `front8` `g0_cc0_cold` | `coalesce=0` (`0x25f9c4`) | 693.68 | 874.05 / 2504.08 (`all=865.53`) | min `692.29` (1-2 spikes) | — / `+1.30` |
| `front8` `g1_cc1_prof` (**0/8 spikes**) | `coalesce=1` (`0x425f9c4`) | **695.66** | **697.06 / 709.34** (`all=689.57`) | `693.03..709.34` (8/8 clean) | `+0.87` vs G0 prof |
| `front8` `g0_cc0_prof` (1/8 spike) | `coalesce=0` (`0x25f9c4`) | 694.79 | 918.99 / 2486.96 (`all=910.50`) | min `692.12` | — |
| `back8` `g1_cc1_cold2` (2/20 spikes) | `coalesce=1` (`0x425f9c4`) | 697.76 | 3497.26 / 54687.76 | 18/20 clean: `695.09..703.77`, aux mean `697.59` | **`+2.26` / `+5.38`** |
| `back8` `g0_cc0_cold2` (2/20 spikes) | `coalesce=0` (`0x25f9c4`) | 695.50 | 2632.03 / 37382.44 | 18/20 clean: `692.29..710.54`, aux mean `695.86` | — / `+3.12` |

> **Spike note**: On both `front8` and `back8` (`all16_quiet_pre=true`, `paired_busy_pre=false`, `paired_busy_post=false`, `post_clean=true`), `cf1ad54` hit 1–2 multi-millisecond spikes (1.9–54.7 ms) in every 20-iter run for BOTH `coalesce=1` and `coalesce=0`. Even setting those spikes aside, `p50`, `min`, clean-18 auxiliary mean, and 0-glitch `g1_cc1_prof` + Ep10 all unanimously show `coalesce=1` slower than both `coalesce=0` and `dev 3f82a0d`.

---

## 2. Clean Ep10 64-Rank Breakdown (0 Glitches on Both Groups, us)

| Metric (us) | `dev` ref | Group 0 (`coalesce=0`) min / p50 / mean / p95 / max | Group 1 (`coalesce=1`) min / p50 / mean / p95 / max | `G1 - G0` (mean / p50) |
| --- | --- | --- | --- | --- |
| `total_wall` | `694.4` | `689.84 / 694.87 / 694.99 / 700.04 / 701.52` | `689.29 / 696.27 / 696.47 / 701.15 / 707.44` | **`+1.48 / +1.40`** |
| **`d_end`** | `~170` | `168.96 / 170.85 / 171.08 / 173.38 / 175.54` | **`166.33 / 168.90 / 169.20 / 171.94 / 173.29`** | **`-1.88 / -1.95`** (zero Dispatch regression) |
| `g_end` | `647.1` | `637.89 / 645.62 / 645.71 / 654.89 / 658.71` | `637.96 / 647.17 / 647.51 / 658.33 / 661.98` | `+1.80 / +1.55` |
| **`dd - g_end`** | **`29.69 / p50 29.99`** | `17.05 / 33.56 / 33.40 / 42.12 / 43.96` | **`11.58 / 33.38 / 31.99 / 41.25 / 45.60`** | **`-1.41 / -0.18`** (still `+2.30` above `dev`) |
| `rd - dd` | `14.75` | `4.62 / 13.77 / 13.21 / 17.85 / 18.38` | `7.21 / 14.22 / 14.32 / 20.47 / 24.71` | `+1.11 / +0.45` |
| `c_end - rd` | `2.80` | `2.44 / 2.65 / 2.66 / 2.95 / 3.17` | `2.46 / 2.65 / 2.65 / 2.92 / 3.01` | `-0.01 / 0.00` |
| **`c_end - g_end`** | **`47.24`** | `35.99 / 49.64 / 49.28 / 57.00 / 58.43` | **`31.98 / 49.97 / 48.96 / 56.84 / 60.85`** | **`-0.32 / +0.33`** |

---

## 3. Combine Trace Audit (`C_SendBatch` FM vs Non-FM, 0 Overflow / 0 Overlap)

| Trace & Core Slice | Group 0 (`coalesce=0`) n / mean / p50 / p95 / max | Group 1 (`coalesce=1`) n / mean / p50 / p95 / max | `G1 - G0` |
| --- | --- | --- | --- |
| `rank0` All Send | `283 / 4.74 / 3.79 / 9.78 / 15.33` | `327 / 4.46 / 3.63 / 9.85 / 15.69` | `-0.28 / -0.16` |
| `rank0` FM (`w=8..14`) | `121 / 6.09 / 4.76 / 14.63 / 15.33` | `139 / 5.70 / 4.80 / 14.23 / 15.69` | `-0.39 / +0.04` |
| `rank0` Non-FM | `162 / 3.72 / 3.08 / 9.30 / 9.78` | `188 / 3.54 / 3.04 / 8.63 / 10.50` | `-0.18 / -0.04` |
| `slowest` All Send | `274 / 4.92 / 3.73 / 10.25 / 15.59` | `319 / 4.51 / 3.64 / 10.55 / 17.68` | `-0.41 / -0.09` |
| `slowest` FM (`w=8..14`) | `109 / 6.62 / 5.28 / 15.02 / 15.59` | `136 / 5.81 / 4.73 / 13.87 / 17.68` | `-0.81 / -0.55` |
| `slowest` Non-FM | `165 / 3.79 / 2.97 / 9.69 / 10.25` | `183 / 3.53 / 2.96 / 7.53 / 11.63` | `-0.26 / -0.01` |
| `C_DrainMte` (`rank0 / slowest`) | `2.18 / 1.79 us` | `2.10 / 1.68 us` | `-0.08 / -0.11` |

### Physical Conclusion
- Coalescing genuinely shaved `-0.39 ~ -0.81 us` off FM `C_SendBatch` and let `S1..S15` finish posting tail WQEs `~5–6 us` earlier (`rel_g_p50`: `+2.5/+0.95 -> -3.57/-2.33 us`), **yet `dd` only moved `-1.41 us`** (leaving `~35 us` of pure in-flight CLOS network drain) while `g_end` drifted `+1.80 us` and `rd - dd` rose `+1.11 us`.
- This confirms that 10 KiB vs coalesced 40–80 KiB WQEs achieve virtually identical effective concurrent CLOS egress bandwidth in Full5 — **Combine's egress path is already at its physical concurrent ceiling**, and further `10+ us` gains must come from `g_end (646 us)` / `Pool W` rather than Combine TX WQE packaging.
- **Trace Archive**: Saved to green-local `saved_traces_20261230_optB_cf1ad54` (`6` files, `343,648 B`, sha256 `1cd5369a342dac8a`).
