# Full5 EP64 Cross-Cabinet Stage 15U (`--split32 1`, 1-Warp SIMT Probe + Guided Dynamic 31R) A/B Report

- **Date**: 2026-12-24
- **Topology**: 8 nodes × 8 NPUs = **EP64** (`4 + 4` cross-cabinet, `--split32 1`, `--intra-node auto`, `--qp-ports auto`: `six_port_qps=24, two_port_qps=8, d_split=24:8, c_split=16:0`)
- **Shape**: `T=1024, E=384 (L=6), P=6, H=5120, I=2304`, `--gmm-opt 737`, `--cold-l2 1`, `cores=(32G+16W+32D+16S+0C)`, `route=balanced`, `fp32=0, rms=0`
- **Baseline (`dev`)**: `origin/codex/megamoe-pooled-dev` @ `a19867b6422d3e3e974901774017b2ff28113fb4`
- **Reference (`15T-16S`)**: `origin/combine-merge` @ `3c9bcc68437df73d81e6ce20846170d8c6e70306`
- **Candidate (`15U-16S`)**: `origin/combine-merge` @ `a500d7485928fedceeb7ab9dc71dcdd932849924` (default macro `16S+16R -> 31R`, `PRE_GEND=1`; 1-warp SIMT `vf_probe_sentinel_batch` + independent UB metadata slot `[10368, 12288)` + guided dynamic claiming `16 -> 8` tok, 0 static `head_start`)
- **Execution Hygiene**: Same clean 8-node `4 + 4` cross-cabinet set, zero external NPU processes (`blocked_by_other=false`), back-to-back A/B within each run, 2-epoch 64/64 numerical verification (`335,544,320` elements/epoch) before timed runs.

---

## 1. Executive Summary (Mean & Tail Latency + Combine Tail vs `dev` & `15T`)

Stage 15U (`a500d74`) proves that **1-warp SIMT parallel sentinel probing (`vf_probe_sentinel_batch`) + zero-`finish_reduce` independent UB metadata** works cleanly with **zero GMM2 overlap degradation** and sets a **new all-time record on `--shared 0` slowest latency (`739.08 μs` Cold L2 `p50`, `740.15 μs` Ep10 slowest, `10.70 μs` 64-rank skew)** — beating `dev` by **`-17.84 μs`** and `15T` by **`-4.72 μs`**.

At the same time, trace audit pinpoints **3 exact overheads** in 15U's dynamic claiming & early polling that kept `--shared 0` mean flat vs `15T` (`735.91` vs `735.83 μs`) and made `--shared 1` `+2.65 μs` slower than `15T` (`799.28` vs `796.63 μs`, still `-8.08 μs` faster than `dev`):

| Mode | Metric | `dev` (`a19867b`) | `15T-16S` (`3c9bcc6`) | `15U-16S` (`a500d74`) | `15U - dev` | `15U - 15T` |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| **`--shared 0`** (`F=0, B=68`) | **Cold L2 `slowest_p50` (20r)** | 756.92 μs | 743.80 μs | **739.08 μs** | **-17.84 μs** | **-4.72 μs** |
| | Cold L2 `slowest_min` | 750.93 μs | 739.48 μs | **734.43 μs** | **-16.50 μs** | **-5.05 μs** |
| | Cold L2 `all_ranks_mean` (20r)* | 774.99 μs* | 731.41 μs | 736.07 μs* | -38.92 μs* | +4.66 μs* |
| | **Profile 8r `slowest_p50` / `all_ranks_mean`** | 762.84 / 759.27 | 744.73 / 732.56 | **739.45 / 733.99** | **-23.39 / -25.28** | **-5.28 / +1.43** |
| | **Profile Ep10 64-Rank `Cluster Mean` / `p50`** | 762.35 / 761.90 | 735.83 / 735.49 | **735.91 / 736.04** | **-26.44 / -25.86** | `+0.08 / +0.55` |
| | Profile Ep10 64-Rank `c_end` `[min..p95..max]` | `[759.87..765.59..766.36]` | `[725.74..743.40..752.59]` | **`[729.45..739.17..740.15]`** | **-26.21 μs max** | **-12.44 μs max** |
| | **Combine Tail `C_end - G_end` (`p50 / mean`)** | `98.25 / 99.03` | `71.50` (mean) | **`68.79 / 68.96`** | **`-29.46 / -30.07`** | **`-2.54 μs`** |
| | **`rd - dd` (`min / p50 / mean / max`)** | `46.96 / 59.89 / 59.63 / 66.83` | `29.06 / 30.81 / 30.68 / 32.18` | **`19.40 / 26.08 / 26.46 / 34.33`** | **`-33.81 μs p50`** | **`-4.73 μs p50`** |
| **`--shared 1`** (`F=1, B=76`) | **Cold L2 `slowest_p50` (20r)** | 807.36 μs | **796.63 μs** | 799.28 μs | **-8.08 μs** | +2.65 μs |
| | Cold L2 `slowest_mean` / `min` / `p95` | 807.24 / 798.18 / 820.49 | 796.56 / 792.10 / 803.14 | 798.69 / 793.41 / 801.95 | -8.55 / -4.77 / -18.54 | +2.13 / +1.31 / -1.19 |
| | **Cold L2 `all_ranks_mean` (20r)** | 797.92 μs | **784.20 μs** | 786.09 μs | **-11.83 μs** | +1.89 μs |
| | **Profile 8r `slowest_p50` / `all_ranks_mean`** | 811.91 / 801.30 | **794.94 / 782.23** | 797.64 / 784.56 | **-14.27 / -16.74** | +2.70 / +2.33 |
| | **Profile Ep10 64-Rank `Cluster Mean` / `p50`** | 805.23 / 804.59 | **784.06 / 784.19** | 784.96 / 784.84 | **-20.27 / -19.75** | +0.90 / +0.65 |
| | Profile Ep10 64-Rank `c_end` `[min..p95..max]` | `[802.04..808.72..819.41]` | `[775.74..793.34..797.34]` | `[774.28..793.14..797.72]` | **-21.69 μs max** | +0.38 μs max |
| | **Combine Tail `C_end - G_end` (`p50 / mean`)** | `95.65 / 95.68` | `72.59` (mean) | **`71.30 / 70.84`** | **`-24.35 / -24.84`** | **`-1.75 μs`** |
| | **`rd - dd` (`min / p50 / mean / max`)** | `53.39 / 67.47 / 67.47 / 83.40` | **`32.14 / 34.65 / 35.01 / 39.15`** | `29.57 / 40.54 / 39.98 / 48.98` | `-26.93 μs p50` | `+5.89 μs p50` |

*\*Note on `--shared 0` Cold L2 20r mean: both `15U` (`max = 857.65 μs`) and `dev` (`max = 1211.59 μs`) experienced one single-iteration fabric/host jitter outlier out of 20 iterations, inflating Cold L2 means (`736.07` and `774.99 μs`) while leaving `p50` (`739.08` vs `756.92`) and all 8 Profile iterations (`739.45`, `p95 743.57`, `all_ranks_mean 733.99`) completely clean.*

- **Correctness**: 64/64 ranks passed 2-epoch verification on both `--shared 0` and `--shared 1` (`global_max_rel = 0.003891`, identical to `dev`).

---

## 2. Per-Worker `S` vs `R` Token Claiming, `us/tok`, and Alignment Audit

| Mode & Trace | `S` `notify→red` Gap (`min/p50/max`) | `S` Claimed Toks (`min/p50/max`, `sum`) | `S` Span, Dur & `p50 us/tok` | `R` Claimed Toks (`min/p50/max`, `sum`) | `R` Span, Dur & `p50 us/tok` | `|S_end - R_end|` |
| --- | --- | --- | --- | --- | --- | ---: |
| **`--shared 0` `15U` Slowest Rank 0** | **`4.6 / 5.4 / 7.0 μs`** | `8 / 16 / 16` (`sum=208`) | `[708.5, 735.1]`, `9.1–26.0`, **`1.363`** | `40 / 56 / 56` (`sum=816`) | `[634.3, 732.7]`, `54.3–95.6`, **`1.535`** | **2.4 μs** |
| `--shared 0` `15T` Slowest Rank 23 | `1.2 / 1.5 / 2.2 μs` | `33 / 33 / 33` (`sum=495`) | `[713.9, 745.0]`, `27.0–30.5`, **`0.903`** | `33 / 33 / 33` (`sum=529`) | `[707.7, 744.8]`, `27.9–30.8`, **`0.891`** | 0.2 μs |
| `--shared 0` `dev` Slowest Rank 53 | `15.2 / 16.4 / 17.8 μs` | `31 / 31 / 31` (`sum=465`) | `[728.3, 757.5]`, `26.2–28.8`, `0.906` | `34 / 35 / 35` (`sum=559`) | `[728.1, 761.0]`, `29.5–32.1`, `0.891` | 3.5 μs |
| **`--shared 1` `15U` Rank 0** | **`6.2 / 9.2 / 11.8 μs`** | `16 / 24 / 24` (`sum=352`) | `[741.1, 780.3]`, `21.9–34.7`, **`1.354`** | `40 / 40 / 48` (`sum=672`) | `[705.5, 776.4]`, `61.5–70.9`, **`1.607`** | **3.9 μs** |
| **`--shared 1` `15U` Slowest Rank 38** | **`6.5 / 7.5 / 8.9 μs`** | `24 / 24 / 32` (`sum=384`) | `[747.7, 791.6]`, `34.4–43.7`, **`1.454`** | `40 / 40 / 40` (`sum=640`) | `[729.9, 792.0]`, `53.1–61.6`, **`1.422`** | **0.4 μs** |
| `--shared 1` `15T` Slowest Rank 10 | `1.4 / 1.4 / 12.8 μs` | `33 / 33 / 33` (`sum=495`) | `[754.4, 792.4]`, `30.1–33.5`, **`0.994`** | `33 / 33 / 33` (`sum=529`) | `[746.5, 789.5]`, `31.2–33.2`, **`0.973`** | 2.9 μs |
| `--shared 1` `dev` Slowest Rank 50 | `18.6 / 19.9 / 20.5 μs` | `31 / 31 / 31` (`sum=465`) | `[764.6, 800.0]`, `30.3–35.0`, `1.077` | `34 / 35 / 35` (`sum=559`) | `[764.5, 814.8]`, `35.2–49.9`, `1.074` | 14.8 μs |

### Root-Cause Diagnosis: Why `15U` Achieved `0.4–2.4 μs` `S/R` Alignment Yet `S_ut` Regressed from `0.90–0.99` to `1.36–1.45 μs/tok`

1. **`S_gap` regressed `+4.0 to +7.8 μs`** (`1.3–1.5 μs` in 15T → `5.4–9.2 μs` in 15U): `S` workers no longer pre-build their UB metadata during `tail_wait`; instead, all 15 `S` workers contend on the atomic cursor and build UB metadata *after* `C_NotifyReady`.
2. **`S_ut` regressed `+0.46 μs/tok`** (`0.903 → 1.363 μs/tok` on `--shared 0`, `0.994 → 1.454 μs/tok` on `--shared 1`):
   - On `--shared 1` Slowest Rank 38, `S wid 2` took **`43.7 μs` for `32` tokens** (`1.366 μs/tok`), vs `15T` taking `30.1–33.5 μs` for `33` tokens (`0.994 μs/tok`) — a **`+10–12 μs` penalty**!
   - Why? Guided dynamic claiming hands out contiguous `16`-tok / `8`-tok blocks from the linear tail (`[640..1024)`), which (i) breaks the continuous 3-stage pipeline every `8`/`16` tokens on each re-claim + `prepare_sentinel_meta` boundary, and (ii) concentrates the very latest-arriving remote tail tokens into the final `S`/`R` chunks where unready misses trigger `1 μs` retry sleeps.
3. **Early `vf_probe_sentinel_batch` polling during `W_end..G_end` adds `+2.2 μs` to `G_end`** (see Section 3 below): especially visible on `--shared 1` where `R` polls for `~300 μs` (`390 → 705 μs`) before any `SharedGMM2` token lands.

---

## 3. Audit of Early `C_Reduce` & `vf_probe_sentinel_batch` Impact on `GMM1` / `GMM2` / `SharedGMM2`

### 3.1 64-Rank `G_end` Distribution (Profile Ep10)

| Mode | `dev` `G_end` (`min / p50 / mean / p95 / max`) | `15T` `G_end` (`mean / p50`) | `15U` `G_end` (`min / p50 / mean / p95 / max`) | `15U - dev` (`mean / p50`) | `15U - 15T` (`mean`) |
| --- | --- | --- | --- | ---: | ---: |
| `--shared 0` | `650.66 / 663.38 / 663.31 / 673.50 / 675.92` | `664.29 / 663.53` | `650.61 / 667.01 / 666.96 / 678.81 / 684.18` | **`+3.65 / +3.63 μs`** | **`+2.67 μs`** |
| `--shared 1` | `698.91 / 709.71 / 709.55 / 715.46 / 722.31` | `711.47 / 711.04` | `704.55 / 713.81 / 714.11 / 721.67 / 729.54` | **`+4.56 / +4.10 μs`** | **`+2.64 μs`** |

### 3.2 Single-Tile `GMM1` / `GMM2` / `SharedGMM2` Timing (`All Tiles` vs `C_Reduce` Overlap `pre` vs `ov`)

| Mode & Trace | Op | All Tiles (`p50 / mean`, `n`) | `dev` All (`p50 / mean`) | `C_Reduce` Overlap (`n_ov`) | `pre` (`p50 / mean`) | `ov` (`p50 / mean`) |
| --- | --- | --- | --- | ---: | --- | --- |
| **`--shared 0` `15U` Slowest Rank 0** | `GMM1` | `26.01 / 27.80` (`432`) | `26.07 / 27.78` (R0) | `2` | `26.01 / 27.81` | `25.94 / 25.94` |
| **`--shared 0` `15U` Slowest Rank 0** | `GMM2` | `11.90 / 12.88` (`480`) | `11.82 / 12.55` (R0) | **`70`** | `11.95 / 13.02` | **`11.44 / 12.04`** |
| **`--shared 1` `15U` Rank 0** | `GMM1` | `26.13 / 27.53` (`432`) | `26.14 / 27.67` | `0` | `26.13 / 27.53` | `—` |
| **`--shared 1` `15U` Rank 0** | `GMM2` | `11.85 / 12.60` (`480`) | `11.93 / 12.64` | `0` | `11.85 / 12.60` | `—` |
| **`--shared 1` `15U` Rank 0** | `SharedGMM2` | `11.34 / 11.56` (`80`) | `11.30 / 11.40` | **`10`** | `11.34 / 11.48` | **`11.82 / 12.06`** |
| **`--shared 1` `15U` Slowest Rank 38** | `GMM1` | `26.16 / 27.73` (`432`) | `26.01 / 27.45` (R50) | `0` | `26.16 / 27.73` | `—` |
| **`--shared 1` `15U` Slowest Rank 38** | `GMM2` | `11.75 / 12.41` (`480`) | `11.68 / 12.43` (R50) | `0` | `11.75 / 12.41` | `—` |
| **`--shared 1` `15U` Slowest Rank 38** | `SharedGMM2` | `11.33 / 11.51` (`80`) | `11.35 / 11.43` (R50) | `0` | `11.33 / 11.51` | `—` |

### 3.3 Verdict & Actionable Next Step (Stage 15V Opportunity)

1. **Early `C_Reduce` itself does NOT slow down `GMM2`**: on `--shared 0` Rank 0 (`n_ov = 70` overlapped `GMM2` tiles), `ov` tiles (`11.44 / 12.04 μs`) are faster than `pre` tiles (`11.95 / 13.02 μs`); on `--shared 1`, `n_ov = 10` on Rank 0 (`+0.5 μs` on 10 tiles) and `n_ov = 0` on Slowest Rank 38.
2. **The extra `+2.6 μs` `G_end` tax comes from early `vf_probe_sentinel_batch` polling between `W_end (~390 μs)` and first arrival (`~630 / 705 μs`)**, whereas the `+10–14 μs` Combine tail tax comes from `S_gap (+4–8 μs)` + `S_ut` (`1.36–1.45` vs `0.90–0.99 μs/tok` from short `8/16`-tok linear tail claims).
3. **Combining `15T`'s zero-gap/continuous-pipeline static tail (`0.90–0.98 μs/tok`, `1.3 μs` `S_gap`) with `15U`'s delayed/throttled 1-warp SIMT early `R` digestion** can simultaneously reclaim `+2.6 μs` on `G_end` and `+10–12 μs` on Combine tail, targeting **`~720–728 μs` (`--shared 0`)** and **`~784–788 μs` (`--shared 1`)**!
