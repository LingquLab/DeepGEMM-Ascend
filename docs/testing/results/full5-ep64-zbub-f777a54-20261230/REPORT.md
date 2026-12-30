# EP64 Full5 `--shared 1` Zero-Bubble `min_lvl>=2` + `push_tiles` GMM2 Cut-In (`f777a54`) — NO-GO

- **Branch / Commit**: `codex/megamoe-pooled-w-tail-alt @ f777a54570d3a10d650e115ce18a3ead6c711029` (base `3f82a0d`, 1-file delta over `cf4242c`)
- **Changed Files (SHA256 verified)**:
  - `deep_gemm/include/deep_gemm/megamoe_pooled/weights/engine.hpp`: `4266afc2fc7b072d9fca3e86440cd765028a56957628daf6b178b189adc0ab8f`
  - `deep_gemm/include/deep_gemm/megamoe_pooled/gmm/gmm_scheduler.hpp`: `e32354dbafdf08fe017f9cba86237a9e915540c51a06dbdc408b2e4af2f2d2f3`
- **Binary Size**: `full5_distributed.o = 1,342,744 B` (`+0 B` vs `cf4242c`), `full5_distributed_profiled.o = 1,704,104 B` (`+0 B`).
- **Verification**: Both Mode 1 (`3187405795`) and Mode 2 (`3187406307`) `--verify 1` 64/64 x 2 epochs **bit-exact PASS** (`ep1 max_abs=0.022949`, `ep2 max_abs=0.015259`).

## 1. Cold L2 20r & Profile 8r Summary (same 8-node cluster, `--shared 1`, `flags=0x25f9c4`)

| Group | `--gmm-opt` | Cold L2 `all_mean / p50 / p95` (us) | Profile 8r `all_mean / p50` (us) | Status |
|---|---|---:|---:|---|
| **Group 0 (Base)** | `3187397091` | **`687.53 / 694.59 / 698.29`** | `688.04 / 694.53` *(cf4242c)* | 0-glitch baseline |
| Mode 1 (`\| 8192 \| 512`) | `3187405795` | `894.45 / 916.15 / 932.52` | `906.46 / 927.82` | 0-glitch, **`+207 / +222 us`** ❌ |
| Mode 3 (`\| 8192 \| 512 \| 1024`) | `3187406819` | `895.56 / 917.95 / 935.43` | — | 0-glitch, **`+208 / +223 us`** ❌ |
| Mode 2 (`\| 8192 \| 1024`) | `3187406307` | `7152.68 / 7275.83 / 15669.07` *(glitch)* | `906.02 / 926.25` *(0-glitch!)* | Same **`+218 us`** regression ❌ |

## 2. Ep10 64-Rank & Trace Root-Cause Breakdown (0 overflow, 0 neg, 0 overlaps)

| Metric (us) | `g0_base` (`3187397091`) | `m1_zbub` (`3187405795`) | `m2_e5` (`3187406307`) |
|---|---:|---:|---:|
| Ep10 **`w_end`** (64r mean / max) | `482.75 / 529.21` | **`631.04 / 699.02` (`+148.3`!!)** | **`629.90 / 699.86` (`+147.2`!!)** |
| Ep10 **`g_end`** (64r mean / max) | `645.81 / 662.47` | **`883.32 / 919.13` (`+237.5`!!)** | **`885.99 / 930.67` (`+240.2`!!)** |
| Ep10 `dd - g_end` (mean / p50) | `31.26 / 32.30` | **`-1.41 / -1.34`** | **`-2.15 / -0.88`** |
| Ep10 `c_end - g_end` (mean / p50) | `48.46 / 48.56` | `26.26 / 21.06` | `27.18 / 24.27` |
| Trace 32-AIC sum (`rank0 / slowest`) | `601.0 / 600.3` | **`586.4 / 588.9` (`-14.6 us`!)** | **`590.5 / 589.3` (`-10.5 us`!)** |
| Trace AIC bubble (`g_end - sum32`) | `~43 us` | **`~294–330 us`!!** | **`~294–341 us`!!** |
| Trace `GMM2` last-50us (`rank0 / slowest`) | `26.5% / 25.2%` | `8.3% / 11.0%` | `13.8% / 4.4%` |
| Trace `last C_SendBatch - GMM2_end` | `+27.54 / +24.11` | `+26.35 / +24.28` | `+20.49 / +24.00` |

## 3. Smoking-Gun Root Cause
- All 3 modes (`m1`, `m2`, `m3`) share `eager_gmm2 = true`, activating:
  1. `g1_full = eager_gmm2 && (min_lvl >= 2u)` (halts staging new `GMM1` jobs whenever every AIC has `>= 2` queued tiles);
  2. `pick_from_dom` cutting `Routed GMM2` ahead of in-progress `GMM1` jobs at `cq` + `gmm2_only` at `target_lvl >= 2`.
- **What went wrong**: Cutting `GMM2` ahead of partially-dispatched `GMM1` jobs prevents those `GMM1` blocks from finishing and releasing their `W1` weight slots (and blocks `cq` head-of-line advancement). Consequently, the Weights engine stalls on Ring3 backpressure (**`w_end` explodes `+148 us` from `482.8 -> 631.0 us`**), starving AICs of subsequent weights and blowing up **`g_end` by `+238 us` (`645.8 -> 883.3 us`, `~300 us` AIC bubble)** even though pure 32-AIC Cube compute was `-14.6 us` faster.
- **Takeaway**: Never preempt an already-started `GMM1` job inside `push_tiles` (`pick_from_dom`) or block `GMM1` with `g1_full = (min_lvl >= 2)` before `W1` slots can drain! Any `GMM2` prioritization must happen strictly at **block-staging granularity** (between whole `GMM1` and `GMM2` blocks, never starving an active `W1` expert's tail blocks).
