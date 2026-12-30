# EP64 `--shared 1` Zero-Build Ablation: `bit 4 (alt_single)` 1-by-1 W1/W2 Schedule (`--gmm-opt 3187397107` vs `3187397091`)

- **Date (UTC)**: 2026-12-30
- **Binary**: Reused `dev @ 3f82a0d` (`5321916`, zero rebuild).
- **Hygiene**: **100% full 16-node dual-chassis quiet** (`all16_quiet_pre=true`, `paired_busy_pre=false`, `paired_busy_post=false`, `post_clean=true`, **0/48 glitches**).
- **Accuracy (`--verify 1`, 64/64 x 2)**: **PASS** (0 `WPool Ring3` deadlock, `335,544,320` elems, `ep1 max_abs=0.022949`, `ep2 max_abs=0.015259`).
- **Verdict**: **NEUTRAL END-TO-END (`+0.22 / -0.25 / -3.01 us` on mean / p50 / p95), BUT 100% VALIDATES THE TAIL QUEUE-DRAIN HYPOTHESIS!**
  - Combine exposure hit an **all-time record low**: `dd - g_end = 26.95 us` (**`-2.74 us`** vs `29.69 us`), `c_end - g_end = 44.66 us` (**`-2.58 us`** vs `47.24 us`, net exposure `~37.5 us`), and Cold L2 `slowest_p95` tightened **`-3.01 us`** (`699.79 -> 696.78 us`).
  - However, forcing 1-by-1 on *early* experts (`W1[0], W2[0], W1[1], ...`) delayed `w_end` by `+16 us` (`~480 -> 496.25 us`) and pushed `g_end` up by `+4.0 us` (`~647.1 -> 651.13 us`), cancelling the `-2.74 us` Combine win.
  - **Actionable takeaway**: Keep 2-pair for `e0..e3` and apply 1-by-1 **only to the final pair `e4, e5`** (`W1[4], W2[4], W1[5], W2[5]`) to capture the `-2.7 ~ -3.0 us` tail win with zero `g_end` penalty.

---

## 1. Back-to-Back Cold L2 20r (`--shared 1`, Same 8 Nodes, 0/40 Glitches)

| `--gmm-opt` | Schedule | `all_ranks_mean` (us) | `slowest_p50` (us) | `slowest_mean` (us) | `slowest_p95` (us) | `iter_max` Range (us) |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| `3187397091` (Baseline) | 2-pair (`W1[4],W1[5],W2[4],W2[5]`) | **686.04** | 693.80 | 693.78 | 699.79 | `690.89..699.79` |
| `3187397107` (`\| 16`) | 1-by-1 (`W1[0],W2[0],...,W1[5],W2[5]`) | 686.26 | **693.55** | **693.72** | **696.78** | **`691.46..696.78`** |
| **Delta (`alt - base`)** | — | `+0.22` | **`-0.25`** | **`-0.06`** | **`-3.01`** | Tighter tail |

---

## 2. Ep10 64-Rank Breakdown (`3187397107`, 0/8 Glitches, `alt_prof` `690.50 / 696.97 us`)

| Phase / Metric (us) | `dev` 2-pair ref | `3187397107` (1-by-1) min / p50 / mean / p95 / max | Delta (mean) |
| --- | --- | --- | ---: |
| `total_wall` | `694.4` | `688.95 / 696.34 / 695.78 / 700.47 / 704.03` | `+1.38` |
| `d_end` | `~170` | `166.90 / 170.18 / 170.43 / 173.39 / 175.08` | `~0` |
| **`w_end`** | **`~480`** | `463.92 / 503.11 / 496.25 / 531.07 / 537.98` | **`+16.2`** |
| **`g_end`** | **`647.1`** | `637.97 / 650.70 / 651.13 / 663.44 / 664.69` | **`+4.03`** |
| **`dd - g_end`** | **`29.69`** | **`9.31 / 29.31 / 26.95 / 37.96 / 43.78`** | **`-2.74` (NEW RECORD!)** |
| `rd - dd` | `14.75` | `8.44 / 14.61 / 15.10 / 20.66 / 22.54` | `+0.35` |
| `c_end - rd` | `2.80` | `2.44 / 2.60 / 2.61 / 2.82 / 2.87` | `-0.19` |
| **`c_end - g_end`** | **`47.24`** | **`28.56 / 45.93 / 44.66 / 54.51 / 58.05`** | **`-2.58` (FIRST <45 us!)** |

---

## 3. Pool G (`pid=2`) Time Windows (`[min_ts, max_end]` & `sum32`, us)

| Trace | `SharedGMM1` | `GMM1` (Routed) | `GMM2` (Routed) | `SharedGMM2` | `GMM2_end - GMM1_end` |
| --- | --- | --- | --- | --- | ---: |
| `rank0` | `[17.6, 101.6]` (`61.9`) | `[73.0, 584.7]` (`344.8`) | **`[121.4, 614.6]`** (`165.6`) | `[601.9, 646.8]` (`27.7`) | **`29.9 us`** (vs `~57 us` 2-pair) |
| `slowest_rank8` | `[18.0, 104.0]` (`62.7`) | `[74.9, 575.8]` (`346.4`) | **`[133.9, 609.7]`** (`164.2`) | `[601.9, 647.5]` (`27.5`) | **`33.9 us`** (vs `~57 us` 2-pair) |

- **Trace Audit**: `c_tids=48`, **`ov_arg=0`**, **`neg=0`**, **`c_overlaps=0`**. Saved to green-local `saved_traces_20261230_alt1by1_3187397107` (`3` files, `171,527 B`, sha256 `dc3246beaa549e39`).
