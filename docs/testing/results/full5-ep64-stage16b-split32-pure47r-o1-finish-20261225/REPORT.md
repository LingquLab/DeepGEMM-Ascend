# Full5 EP64 Stage 16B (`82fcaff`: Pure 47R Borrowed `16W` + O(1) Atomic `reduce_done_count` + Early `block_free`) Back-to-Back A/B Report

- **Date**: 2026-12-25
- **Topology**: 8-node x 8-NPU = **64 ranks (EP64)**, cross-cabinet **4 + 4** (`SP=137`, 4 nodes Cabinet A + 4 nodes Cabinet B), CANN `9.2.2`
- **Workload**: `T=1024, L=6, E=384, P=6, H=5120, I=2304`, `--split32 1 --gmm-opt 737 --cold-l2 1 --intra-node auto --qp-ports auto`, cores `32G+16W+32D+16S+0C` (`d_split=24:8, c_split=16:0`)
- **Candidate (`16B-47R`)**: `origin/combine-merge` @ `82fcaff5b1dfa8cd883e41fceed59431cd41c0ea` (`82fcaff`, zero GMM2 changes)
  - Retains `--split32 1` borrowed `16W` (`32..47`) post-`G_end` (`31R -> 47R`), reverts Stage 16A lazy-CQE skip on `S1..S15` (restoring `15V` `tail_wait` pre-claim + immediate `data_done`).
  - Adds `PrivateLayout::reduce_done_count` (`O(1)` 1-load atomic completion check on `S0` replacing 47 serial loads) and pre-writes `block_free[0..slots-1]` at `all_data_done` (25–30 us before `red_done`).
- **Baseline (`15V / new dev`)**: `17fe8c047099a22d40a38ff67ee8b393d829172c` (merged into `origin/codex/megamoe-pooled-dev` @ `a4ddef3`, PR #24; `15S + 16R = 31R`)

---

## 1. Executive Summary & Verdict: **GO (All-Time Records on BOTH `--shared 1` and `--shared 0`)**

| Mode | Metric | `15V` (Baseline, 31R) | `16B-47R` (Candidate, 47R) | Delta (`16B - 15V`) | Notes |
|---|---|---:|---:|---:|---|
| **`--shared 1` (`F=1, B=76`)** | 64/64 2-epoch Verify | PASS (`0.003891`) | PASS (`0.003891`) | Identical | 335,544,320 elems x 2 epochs |
| | **Cold L2 `all_ranks_mean`** (20r) | `785.70 us` | **`781.68 us`** | **`-4.02 us`** | **All-time best** (clean run) |
| | **Cold L2 `slowest_p50`** (20r) | `797.25 us` | **`792.47 us`** | **`-4.78 us`** | **All-time best**; mean `793.26` (`-3.71`), **min `788.34` (`-5.12`, first sub-790 us!)** |
| | **Profile Ep10 `Cluster Mean / p50`** | `785.76 / 785.99 us` | **`783.03 / 781.82 us`** | **`-2.73 / -4.17 us`** | Min `770.88` (`-5.22`), Max `800.79` (`-5.01`, vs `15V 805.80`) |
| | **Ep10 `C_end - G_end`** (p50 / mean / max) | `74.29 / 73.64 / 78.57 us` | **`65.60 / 65.60 / 73.80 us`** | **`-8.69 / -8.04 / -4.77 us`** | **Massive `-8.04 us` Combine tail cut!** |
| | **Ep10 `rd - dd`** (p50 / mean) | `38.63 / 38.51 us` | **`29.80 / 29.96 us`** | **`-8.83 / -8.55 us`** | |
| | **Ep10 `C_end - red_done`** (p50 / mean / max) | `5.94 / 5.96 / 7.28 us` | **`4.10 / 4.12 / 4.82 us`** | **`-1.84 / -1.84 / -2.46 us`** | Inside Combine `red_done -> c_end`: **`1.6–1.7 us`** (vs `16A 7.4 us`!) |
| **`--shared 0` (`F=0, B=68`)** | 64/64 2-epoch Verify | PASS (`0.003891`) | PASS (`0.003891`) | Identical | 100% clean, zero foreign processes |
| | **Cold L2 `all_ranks_mean`** (20r) | `726.85 us` | **`720.40 us`** | **`-6.45 us`** | **All-time best (`~720 us`!)** |
| | **Cold L2 `slowest_p50`** (20r) | `739.67 us` | **`738.47 us`** | **`-1.20 us`** | Mean `737.74` (`-1.50`), min `732.26` (`-1.38`), `iters p50 = 737.62` |
| | **Profile Ep10 `Cluster Mean / p50`** | `731.80 / 731.66 us` | **`727.15 / 726.16 us`** | **`-4.65 / -5.50 us`** | **All-time best**; Min `717.41` (`-6.39`), Max `739.88` (`-5.23` vs `15V 745.11`), Skew `22.47` |
| | **Ep10 `C_end - G_end`** (p50 / mean / p95) | `67.25 / 66.61 / 74.85 us` | **`59.36 / 59.60 / 63.75 us`** | **`-7.89 / -7.01 / -11.10 us`** | **First sub-60 us Combine tail!** |
| | **Ep10 `rd - dd`** (p50 / mean) | `26.02 / 25.96 us` | **`20.83 / 20.31 us`** | **`-5.19 / -5.65 us`** | |
| | **Ep10 `C_end - red_done`** (p50 / mean / max) | `5.95 / 5.91 / 7.26 us` | **`4.16 / 4.21 / 4.94 us`** | **`-1.79 / -1.70 / -2.32 us`** | Inside Combine `red_done -> c_end`: **`1.7–1.8 us`** (vs `15V 3.6–4.8 us`, `16A 6.5 us`) |

*(Note: In `--shared 1`, Cold L2 20r for both `16B` and `15V` and `16B` Profile 8r completed completely clean; an external job started only during the final `15V` Profile run causing one non-Ep10 spike, while Ep10 itself remained normal at `785.76 us` matching prior clean `15V` runs `785.95 us`. In `--shared 0`, all 4 runs were 100% clean with zero external processes; `16B` Profile 8r had one transient non-Ep10 host-jitter outlier at `1512 us` while Ep10 was completely clean `717.41..739.88 us` and Cold L2 20r was completely clean `732.26..747.71 us`.)*

---

## 2. 48-Worker (`0..47`) Trace Audit

### 2.1 `--shared 1` (`F=1, B=76`, Ep10)

| Trace | `S0` `dd / nd` | `S (1..15)` `fr - dd` (min/p50/max) | `S` Toks (sum) / `us/tok` (p50) | `R (16..31)` Toks (sum) / `us/tok` (p50) | `W (32..47)` Toks (sum) / `us/tok` (p50) | Group End Alignment (`S / R / W`) |
|---|---|---|---|---|---|---|
| **`16B` Rank 0** (`max_tid=47`) | `748.1 / 748.5` | `5.0 / 10.1 / 12.6` | `156` (`8..12`) / `1.150` | `508` (`20..36`) / `1.553` | `360` (`16..24`) / **`1.042`** | `776.6 / 780.2 / 783.3` |
| **`16B` Slowest Rank 35** (`max_tid=47`) | `754.6 / 756.4` | `6.8 / 13.0 / 17.1` | `192` (`12..16`) / `2.492` | `400` (`20..32`) / `1.929` | `432` (`24..28`) / **`1.364`** | **`796.9` (`wid 6`) / `791.2` / `791.0`** |
| `15V` Rank 0 (`max_tid=31`) | `742.8 / 743.2` | `1.6 / 1.7 / 2.8` | `381` (`21..29`) / `1.271` | `643` (`32..54`) / `1.408` | — (`0`) | `780.4 / 781.3 / —` |
| `15V` Slowest Rank 39 (`max_tid=31`) | `754.1 / 754.7` | `1.6 / 1.8 / 2.6` | `436` (`21..34`) / `1.273` | `588` (`33..40`) / `1.561` | — (`0`) | `800.5 / 798.8 / —` |

- **GMM Audit (`16B` Rank 35)**: `n_ov = 0` on all 4 ops (`GMM1 27.97`, `GMM2 12.85`, `ShG1 35.54`, `ShG2 11.40` — identical to `15V` `28.06 / 12.84 / 36.31 / 11.50`).

### 2.2 `--shared 0` (`F=0, B=68`, Ep10)

| Trace | `S0` `dd / nd` | `S (1..15)` `fr - dd` (min/p50/max) | `S` Toks (sum) / `us/tok` (p50) | `R (16..31)` Toks (sum) / `us/tok` (p50) | `W (32..47)` Toks (sum) / `us/tok` (p50) | Group End Alignment (`S / R / W`) |
|---|---|---|---|---|---|---|
| **`16B` Rank 0** (`max_tid=47`) | `698.3 / 699.3` | **`1.5 / 1.7 / 1.9`** | `126` (`4..10`) / **`1.056`** | `550` (`32..48`) / `1.492` | `348` (`12..24`) / **`0.917`** | **`716.9` / `722.4` / `729.7`** (`W` +12.8 us after `S`!) |
| **`16B` Slowest Rank 19** (`max_tid=47`) | `705.0 / 705.8` | **`1.6 / 1.8 / 2.1`** | `138` (`9..12`) / **`1.044`** | `544` (`16..48`) / `1.519` | `342` (`8..24`) / **`0.892`** | **`722.1` / `733.0` / `735.7`** (`W` +13.6 us after `S`!) |
| `15V` Rank 0 (`max_tid=31`) | `697.8 / 698.2` | `1.5 / 1.6 / 2.6` | `304` (`14..31`) / `1.269` | `720` (`32..60`) / `1.437` | — (`0`) | `725.9 / 725.3 / —` |
| `15V` Slowest Rank 37 (`max_tid=31`) | `715.7 / 716.2` | `1.8 / 3.5 / 6.8` | `222` (`12..16`) / `1.420` | `802` (`40..56`) / `1.506` | — (`0`) | `737.6 / 737.8 / —` |

- **GMM Audit (`16B` zero slowdown)**:
  - Rank 0: `GMM1 n_ov=0 (27.69)`, `GMM2 n_ov=20 (ov 11.50 vs pre 12.65)`.
  - Rank 19: `GMM1 n_ov=0 (27.58)`, `GMM2 n_ov=23 (ov 11.63 vs pre 12.87)`.

---

## 3. Key Verification Results & Bonus Stage 16C Optimization Headroom

1. **O(1) `reduce_done_count` + Early `block_free` Works Exactly As Designed**:
   - Inside Combine, `red_done -> c_end` dropped to **`1.6–1.8 us`** on both modes (`s1` & `s0`), driving 64-rank `wall - red_done` down to **`4.10–4.16 us` p50 / `4.82–4.94 us` max** (saving `-1.8 us` p50 / `-2.4 us` max vs `15V`, and `-3.4 us` p50 / `-6.1 us` max vs `16A`).
2. **Bonus Stage 16C Discovery (`~5–8 us` Additional Tail Headroom Visible in 48-Worker Trace!)**:
   - **On `--shared 0`**, `S1..S15` restored textbook `fr - dd = 1.6–1.8 us`, **but finished `12.8–13.6 us` BEFORE `W32..W47`** (`Rank 0`: `S 716.9` vs `W 729.7`; `Rank 19`: `S 722.1` vs `W 735.7`)! Why? Because `W32..W47` and `R16..R31` grabbed oversized `16..24`-token chunks (`W` took `24` tok/core, `R` took up to `48` tok/core) and drained the atomic cursor *before* `S1..S15` (which only got `9` tok/core) could pull a second chunk, leaving `15` `S` cores idle for `13.6 us` while `W/R` finished their oversized chunks!
   - **On `--shared 1`**, `W` grabbed `360–432` mid-queue tokens right after `G_end`, pushing the latest-finishing `S` core (`Rank 35 wid 6`) onto the very last `12`-token chunk (`[1012..1023]`) whose remote packets arrived `15.8 us` after local `data_done`, causing `wid 6` alone to stick out `+5.7 us` (`796.9` vs `791.2 / 791.0` for all other 46 workers!).
   - **Actionable Stage 16C Idea**: Tighten chunk sizing for 47R (`1024 / 47 ≈ 21.8 tok/core` total!), e.g., cap `R/W` post-`G_end` chunk size to `8–12` tokens (or shrink `fine_thresh` / `max_tail_chunk` proportionally when `active >= 40`) so `W` never starves `S` on `--shared 0` (`13.6 us` gap!) and the final tail chunk on `--shared 1` is `4` tokens instead of `12` (`wid 6` `+5.7 us` outlier!).
