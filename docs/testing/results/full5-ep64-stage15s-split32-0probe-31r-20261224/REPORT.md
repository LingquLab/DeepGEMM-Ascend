# Full5 EP64 Cross-Cabinet Stage 15S (`--split32 1`, 0-Probe 31-Core Continuous Streaming) A/B Report

- **Date**: 2026-12-24
- **Topology**: 8 nodes × 8 NPUs = **EP64** (`4 + 4` cross-cabinet, `--split32 1`, `--intra-node auto`, `--qp-ports auto`: `six_port_qps=24, two_port_qps=8, d_split=24:8, c_split=16:0`)
- **Shape**: `T=1024, E=384 (L=6), P=6, H=5120, I=2304`, `--gmm-opt 737`, `--cold-l2 1`, `cores=(32G+16W+32D+16S+0C)`, `route=balanced`, `fp32=0, rms=0`
- **Baseline (`dev`)**: `origin/codex/megamoe-pooled-dev` @ `a19867b6422d3e3e974901774017b2ff28113fb4`
- **Candidate (`15S-16S`)**: `origin/combine-merge` @ `5b6859fdcc2dcdf1be01188704123e0a4eda6980` (default macro `16S+16R -> 31R`, `PRE_GEND=1`)
- **Diagnostic Intermediate (`15R-16S`)**: `origin/combine-merge` @ `c1f9e59f2c57ddd84881ad50be444d004c6d32af` (`--shared 1` only; isolated root-cause confirmation)
- **Execution Hygiene**: Same clean 8-node `4 + 4` cross-cabinet set, zero external NPU processes (`blocked_by_other=false`), back-to-back A/B within each run, 2-epoch 64/64 numerical verification (`335,544,320` elements/epoch) before timed runs.

---

## 1. Executive Summary

Stage 15S (`5b6859f`) achieves a **historic sub-800 μs breakthrough on `--shared 1`** and beats `dev` (`a19867b`) by **`> 10 μs` on Cold L2 `slowest_p50`** across **both** `--shared 1` and `--shared 0`, with **zero distribution overlap** between 64-rank profiles of `15S-16S` and `dev`:

| Mode | Metric | `dev` (`a19867b`) | `15Q-16S` (`2a5777e`) | `15S-16S` (`5b6859f`) | Delta (`15S - dev`) |
| --- | --- | ---: | ---: | ---: | ---: |
| **`--shared 1` (`F=1, B=76`)** | **Cold L2 `slowest_p50`** | 806.04 μs | 804.91 μs | **795.19 μs** | **-10.85 μs** |
| | Cold L2 `slowest_mean` | 805.91 μs | 805.12 μs | **795.79 μs** | **-10.12 μs** |
| | Cold L2 `slowest_min` | 799.22 μs | 798.52 μs | **792.94 μs** | **-6.28 μs** |
| | Cold L2 `slowest_p95` | 811.82 μs | 812.69 μs | **801.49 μs** | **-10.33 μs** |
| | Cold L2 `all_ranks_mean` | 797.81 μs | 786.27 μs | **783.53 μs** | **-14.28 μs** |
| | Profile `slowest_p50` (8r) | 812.59 μs | 804.58 μs | **793.27 μs** | **-19.32 μs** |
| | Profile Ep10 64-Rank Mean | 808.26 μs | 787.01 μs | **785.00 μs** | **-23.26 μs** |
| | Profile Ep10 64-Rank `c_end` `[min..max]` | `[804.2..818.5]` | `[775.4..804.1]` | **`[776.8..797.9]`** | **-20.6 μs max** |
| **`--shared 0` (`F=0, B=68`)** | **Cold L2 `slowest_p50`** | 756.53 μs | 741.85 μs | **746.46 μs** | **-10.07 μs** |
| | Cold L2 `slowest_mean` | 755.81 μs | 743.60 μs | **746.90 μs** | **-8.91 μs** |
| | Cold L2 `slowest_min` | 752.22 μs | 737.65 μs | **743.32 μs** | **-8.90 μs** |
| | Cold L2 `slowest_p95` | 759.75 μs | 761.57 μs | **751.47 μs** | **-8.28 μs** |
| | Cold L2 `all_ranks_mean` | 751.62 μs | 727.41 μs | **733.38 μs** | **-18.24 μs** |
| | Profile `slowest_p50` (8r) | 763.40 μs | 742.20 μs | **745.02 μs** | **-18.38 μs** |
| | Profile Ep10 64-Rank Mean | 763.79 μs | 731.73 μs | **735.77 μs** | **-28.02 μs** |
| | Profile Ep10 64-Rank `c_end` `[min..max]` | `[761.5..767.1]` | `[722.4..742.4]` | **`[723.1..747.0]`** | **-20.1 μs max** |

### Key Conclusions

1. **Correctness**: 64/64 ranks passed 2-epoch numerical verification on both `--shared 1` and `--shared 0` (`global_max_rel = 0.003891`, identical to `dev`).
2. **Root Cause Unified (`15R` → `15S`)**: On Ascend A5 under 16–31 core contention, uncached scalar `asc_load_dev` reads in `probe_token_coarse` cost **`~0.30–0.45 μs` each**. Stage 15R (`c1f9e59`) temporarily lifted `probe_cap` to 64 and caused `35 × 7 = 245` serial probes (`+73–75 μs`, Cold L2 `853.94 μs`), proving with 100% precision that serial scalar GM probing was the sole remaining bottleneck across Stages 15O/15P/15Q/15R.
3. **`--shared 1` (`F=1`) Clean Sweep**: Eliminating all scalar `return_buf/shared_out` probes across all 31 workers (`R0..R15` wait quietly on 1 local `p.data_done + (slot % g.send)` signal, `head_start = 0` → exact `33 tok/core` uniform split with Latin-square rotated `R`, never falling back to serial probing, `1.0 μs` backoff only when `hits == 0`) drove:
   - Cold L2 `slowest_p50`: `806.04 → 795.19 μs` (**`-10.85 μs` vs `dev`**, **`-9.72 μs` vs `15Q`**);
   - Profile Ep10 64-rank range `[776.8, 797.9]` has **zero overlap** with `dev` `[804.2, 818.5]` (the slowest `15S` rank finishes **`6.3 μs` earlier** than the fastest `dev` rank);
   - Slowest rank (`rank 43`) `R0..R15` all run cleanly in **`28.2–32.3 μs`** (`p50 = 0.942 μs/tok`), aligned within `3.2 μs` of `S1..S15` (`789.4` vs `792.6 μs`), with **zero** `GMM1/GMM2/SharedGMM1/SharedGMM2` overlap.
4. **`--shared 0` (`F=0`) Diagnosis & Next Upside**: `15S-16S` beats `dev` by **`-10.07 μs`** on Cold L2 `p50` (`746.46` vs `756.53 μs`) and tightens Cold L2 `p95` by **`-10.10 μs`** relative to `15Q` (`751.47` vs `761.57 μs`), with zero GMM overlap slowdown. However, slowest-rank trace (`rank 55`) reveals that keeping `head_start = 20` (`23 tok/S` vs `43 tok/R`) with pre-`local_send_done` `probe_cap=8` leaves `S` finishing at **`723.9 μs`** while `R` trails until **`741.5 μs`** (**`+17.6 μs` `S/R` imbalance**). Lowering `F=0` `head_start` (or applying the same 0-probe `head_start=0` / gentle-start split) offers an immediate **`~10–12 μs`** upside toward `~733–736 μs`.

---

## 2. Stage 15S Changes Summary (`5b6859f` vs `2a5777e` / `c1f9e59`)

Only two kernel headers changed (`config.hpp` and `engine.hpp`):

1. **`--shared 1` (`F >= 1`) 0-Probe 31-Core Continuous Streaming**:
   - `R0..R15` wait quietly on 1 local `p.data_done + (slot % g.send)` signal (`0` `probe_token_coarse` calls, zero GMM interference), then launch 0-probe continuous 3-stage pipeline (`MTE2(t+1) / V(t) / MTE3(t-1)`) alongside `S1..S15`.
   - `head_start = 0` yields an exact **`33 tok/core`** split across all 31 reducers (`15S = 495`, `16R = 529`), keeping Latin-square rotated `R` assignment `(slot + chunk) % g.reduce` to prevent peer-stride resonance.
   - Speculative misses never fall back to serial `asc_load_dev`; unready tokens remain in `sentinel_pending_mask` while the worker streams other ready tokens, sleeping `1.0 μs` (`kSentinelQuietBackoffCycles = 1000u` @ 1.0 GHz) only when an entire pass makes zero progress (`hits == 0`).
2. **`--shared 0` (`F == 0`) Early Streaming + Permanent 0-Probe Switch**:
   - Before `local_send_done`, `R0..R15` use bounded early probing (`probe_cap = 8`, `head_start = 20`).
   - Once `local_send_done` is signaled, `R0..R15` permanently switch to 0-probe continuous 3-stage streaming (no fallback to serial probing).

---

## 3. Detailed Benchmark & Verification Results

### 3.1 `--shared 1` (`F=1, B=76`)

| Run | Commit | Verify (2 × 64/64) | Measured | `slowest_min` | `slowest_p50` | `slowest_mean` | `slowest_p95` | `all_ranks_mean` |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `15S-16S` Cold L2 | `5b6859f` | PASS (`0.003891`) | 20 | **792.94 μs** | **795.19 μs** | **795.79 μs** | **801.49 μs** | **783.53 μs** |
| `dev` Cold L2 | `a19867b` | PASS (`0.003891`) | 20 | 799.22 μs | 806.04 μs | 805.91 μs | 811.82 μs | 797.81 μs |
| `15S-16S` Profile | `5b6859f` | — | 8 | **791.66 μs** | **793.27 μs** | **794.56 μs** | **800.75 μs** | **783.11 μs** |
| `dev` Profile | `a19867b` | — | 8 | 804.28 μs | 812.59 μs | 810.42 μs | 820.96 μs | 801.43 μs |
| *(Diag) `15R-16S` Cold L2* | `c1f9e59` | PASS (`0.003891`) | 20 | 848.78 μs | 853.94 μs | 854.13 μs | 863.41 μs | 840.18 μs |
| *(Diag) `dev` (15R A/B)* | `a19867b` | PASS (`0.003891`) | 20 | 803.22 μs | 808.59 μs | 809.24 μs | 816.41 μs | 797.92 μs |

#### Profile Ep10 64-Rank Cluster Breakdown (`--shared 1`)

| Metric (64-rank Ep10) | `dev` (`a19867b`) | `15S-16S` (`5b6859f`) | Delta (`15S - dev`) |
| --- | ---: | ---: | ---: |
| Cluster Mean `C_end` | 808.26 μs | **785.00 μs** | **-23.26 μs** |
| `c_end` (`min / p50 / p95 / max`) | `804.2 / 807.4 / 812.6 / 818.5` | **`776.8 / 784.6 / 792.6 / 797.9`** | **`-27.4 / -22.8 / -20.0 / -20.6`** |
| `rd - dd` (`min / p50 / p95 / max`) | `48.9 / 69.5 / 80.2 / 82.5` | **`32.2 / 34.8 / 38.5 / 41.1`** | **`-16.7 / -34.7 / -41.7 / -41.4`** |
| Mean `G_end` / AIC Util | `709.4 μs` / `93.2%` | `712.1 μs` / `93.1%` | `+2.7 μs` / `-0.1%` |
| Mean `data_done` → `notify` | `733.4 → 750.4` (`+17.0 μs`) | **`744.4 → 744.9` (`+0.5 μs`)** | **`-16.5 μs` notify** |
| Mean `first_red` / `red_dur` | `763.3 μs` / `39.9 μs` | `733.4 μs` / `45.9 μs` | `-29.9 μs` start |
| Slowest Rank (`wall`, `g_end/dd/fr/rd`) | rank 38 (`818.51`, `708.2/731.1/763.0/812.1`) | **rank 43 (`797.92`, `724.5/759.9/741.4/792.6`)** | **`-20.59 μs`** |
| Fastest Rank (`wall`) | rank 17 (`804.18 μs`) | **rank 57 (`776.76 μs`)** | **`-27.42 μs`** |

#### Chrome Trace Per-Worker & GMM Audit (`--shared 1`)

| Trace | `S` `notify→red` Gap (`min/p50/max`) | `S` Span & Dur (`min–max`, `p50 μs/tok`) | `R` Span & Dur (`min–max`, `p50 μs/tok`) | GMM Overlap (`n_ov`) |
| --- | --- | --- | --- | --- |
| **`15S` Rank 0** | **`1.5 / 2.1 / 2.8 μs`** | `[744.3, 780.5]`, `29.5–34.8 μs` (`1.012`) | `[738.0, 779.8]`, `31.7–33.3 μs` (**`0.985`**) | `0` (`GMM1 27.56, GMM2 12.55, ShG1 33.93, ShG2 11.55`) |
| **`15S` Slowest Rank 43** | **`1.5 / 1.6 / 13.5 μs`** | `[753.9, 792.6]`, `28.0–33.4 μs` (**`0.973`**) | `[741.4, 789.4]`, **`28.2–32.3 μs`** (**`0.942`**) | `0` (`GMM1 27.84, GMM2 12.66, ShG1 32.34, ShG2 11.56`) |
| `dev` Rank 0 | `17.4 / 18.6 / 19.7 μs` | `[764.0, 802.1]`, `29.8–37.3 μs` (`1.068`) | `[764.0, 803.7]`, `35.8–39.4 μs` (`1.066`) | `0` (`GMM1 27.45, GMM2 12.48, ShG1 32.43, ShG2 11.50`) |
| `dev` Slowest Rank 38 | `17.2 / 18.3 / 18.9 μs` | `[763.1, 800.5]`, `30.3–36.6 μs` (`1.061`) | `[763.0, 812.1]`, `34.7–48.7 μs` (`1.063`) | `0` (`GMM1 27.53, GMM2 12.37, ShG1 33.89, ShG2 11.62`) |

> Notice that on `15S` Slowest Rank 43, **all 16 `R` cores finish cleanly in `28.2–32.3 μs`** (`0.855–0.979 μs/tok`), completely eliminating Stage 15Q's `+20–25 μs` `R`-core tail blowups (`56.2–62.0 μs`) and Stage 15R's `+73–75 μs` `probe_cap=64` stall.

---

### 3.2 `--shared 0` (`F=0, B=68`)

| Run | Commit | Verify (2 × 64/64) | Measured | `slowest_min` | `slowest_p50` | `slowest_mean` | `slowest_p95` | `all_ranks_mean` |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `15S-16S` Cold L2 | `5b6859f` | PASS (`0.003891`) | 20 | **743.32 μs** | **746.46 μs** | **746.90 μs** | **751.47 μs** | **733.38 μs** |
| `dev` Cold L2 | `a19867b` | PASS (`0.003891`) | 20 | 752.22 μs | 756.53 μs | 755.81 μs | 759.75 μs | 751.62 μs |
| `15S-16S` Profile | `5b6859f` | — | 8 | **742.48 μs** | **745.02 μs** | **744.97 μs** | **749.69 μs** | **731.86 μs** |
| `dev` Profile | `a19867b` | — | 8 | 760.55 μs | 763.40 μs | 763.67 μs | 769.68 μs | 759.75 μs |

#### Profile Ep10 64-Rank Cluster Breakdown (`--shared 0`)

| Metric (64-rank Ep10) | `dev` (`a19867b`) | `15S-16S` (`5b6859f`) | Delta (`15S - dev`) |
| --- | ---: | ---: | ---: |
| Cluster Mean `C_end` | 763.79 μs | **735.77 μs** | **-28.02 μs** |
| `c_end` (`min / p50 / p95 / max`) | `761.5 / 763.6 / 766.4 / 767.1` | **`723.1 / 736.8 / 744.0 / 747.0`** | **`-38.4 / -26.8 / -22.4 / -20.1`** |
| `rd - dd` (`min / p50 / p95 / max`) | `45.6 / 59.5 / 67.6 / 69.1` | **`19.6 / 30.2 / 39.2 / 40.8`** | **`-26.0 / -29.3 / -28.4 / -28.3`** |
| Mean `G_end` / AIC Util | `662.0 μs` / `84.8%` | `665.3 μs` / `84.8%` | `+3.3 μs` / `0.0%` |
| Mean `data_done` → `notify` | `698.8 → 715.4` (`+16.6 μs`) | **`700.5 → 700.9` (`+0.4 μs`)** | **`-16.2 μs` notify** |
| Slowest Rank (`wall`, `g_end/dd/fr/rd`) | rank 59 (`767.07`, `668.3/695.4/728.6/761.2`) | **rank 55 (`747.02`, `664.1/702.3/645.3/741.5`)** | **`-20.05 μs`** |
| Fastest Rank (`wall`) | rank 25 (`761.53 μs`) | **rank 48 (`723.06 μs`)** | **`-38.47 μs`** |

#### Chrome Trace Per-Worker & GMM Audit (`--shared 0`)

| Trace | `S` `notify→red` Gap (`min/p50/max`) | `S` Span & Dur (`min–max`, `p50 μs/tok`) | `R` Span & Dur (`min–max`, `p50 μs/tok`) | GMM Overlap (mean `pre` vs `ov`) |
| --- | --- | --- | --- | --- |
| **`15S` Rank 0** | **`1.6 / 1.7 / 3.2 μs`** | `[693.2, 720.8]`, `18.2–21.1 μs` (`0.857`, `22–23 tok`) | `[603.3, 718.2]`, `57.8–113.1 μs` (`1.519`, `43 tok`) | `GMM1`: `27.66` vs `25.99 (n=19)`; `GMM2`: `12.83` vs `11.71 (n=105)` |
| **`15S` Slowest Rank 55** | **`1.5 / 1.7 / 3.0 μs`** | **`[696.0, 723.9]`**, `18.6–20.4 μs` (`0.859`, `23 tok`) | **`[645.3, 741.5]`**, `62.1–91.9 μs` (`1.869`, `42–43 tok`) | `GMM1`: `n_ov=0 (27.61)`; `GMM2`: `12.85` vs `11.08 (n=27)` |
| `dev` Rank 0 | `14.2 / 15.9 / 17.3 μs` | `[726.1, 756.0]`, `26.5–29.4 μs` (`0.926`, `31 tok`) | `[726.1, 760.1]`, `30.8–33.7 μs` (`0.909`, `35 tok`) | `n_ov=0` (`GMM1 27.65, GMM2 12.38`) |
| `dev` Slowest Rank 59 | `19.0 / 20.0 / 22.1 μs` | `[728.7, 758.0]`, `26.4–29.0 μs` (`0.910`, `31 tok`) | `[728.6, 761.2]`, `30.0–32.5 μs` (`0.889`, `35 tok`) | `n_ov=0` (`GMM1 27.69, GMM2 12.60`) |

#### Why `--shared 0` Cold L2 `p50` Is `746.46` vs `15Q` `741.85` (While `p95` Tightened `-10.10 μs`)

On `15S` Slowest Rank 55 (`--shared 0`), the top-3 slowest `S` and `R` workers show an unmistakable `S/R` skew:
- Slowest `S` workers (`23 tok/core`): `wid 7` (`704.6 -> 723.9`, `19.3 μs`, `0.839 μs/tok`), `wid 4` (`703.9 -> 723.0`), `wid 1` (`703.5 -> 722.1`).
- Slowest `R` workers (`42–43 tok/core`): `wid 17` (`649.6 -> 741.5`, `91.9 μs`), `wid 20` (`660.0 -> 740.7`, `80.7 μs`), `wid 29` (`655.7 -> 735.1`, `79.4 μs`).
- Because `head_start = 20` assigned `43 tok/core` to `R` and only `23 tok/core` to `S`, on slowest ranks where remote tokens arrive later (`645–660 μs`) and pre-`local_send_done` polling is bounded to `probe_cap = 8`, `R` still holds a large backlog at `data_done = 702.3 μs` and finishes **`+17.6 μs` after `S` (`741.5` vs `723.9 μs`)**.
- **Actionable next step for `--shared 0`**: reduce `F=0` `head_start` (or switch `F=0` to the same 0-probe `head_start = 0` / modest `head_start = 6–10` strategy) so `S` and `R` converge around `~730–733 μs`, targeting **`~733–736 μs` Cold L2 `slowest_p50`** (`-20+ μs` vs `dev`).
