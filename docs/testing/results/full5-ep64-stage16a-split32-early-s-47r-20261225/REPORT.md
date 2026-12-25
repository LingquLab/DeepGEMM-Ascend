# Full5 EP64 Stage 16A (`a6673b5`: Early `S` Reduce + `--split32 1` Borrowed `16W -> 47R`) Back-to-Back A/B Report

- **Date**: 2026-12-25
- **Topology**: 8-node x 8-NPU = **64 ranks (EP64)**, cross-cabinet **4 + 4** (`SP=137`, 4 nodes in Cabinet A + 4 nodes in Cabinet B), CANN `9.2.2`
- **Workload**: `T=1024, L=6, E=384, P=6, H=5120, I=2304`, `--split32 1 --gmm-opt 737 --cold-l2 1 --intra-node auto --qp-ports auto`, cores `32G+16W+32D+16S+0C` (`d_split=24:8, c_split=16:0`)
- **Candidate (`16A-47R`)**: `origin/combine-merge` @ `a6673b5b40d502d8ab4dc987b1ee3c5ddcc44546` (`a6673b5`, zero GMM2 changes)
  - Feature ①: `S1..S15` skip URMA CQE `tail_wait` after ringing last doorbell and enter `reduce_sentinel()` early, lazily calling `poll_early_send_cqe()` every 8 tokens / between batches.
  - Feature ②: `--split32 1` borrows 16 idle `Pool W` AIVs (`32..47`) after `G_end` (`31R -> 47R`: `15S + 16R + 16W`, zero bank-clearing on `16W`, `1 us` quiet wait until `g_end == epoch`).
- **Baseline (`15V / new dev`)**: `17fe8c047099a22d40a38ff67ee8b393d829172c` (merged into `origin/codex/megamoe-pooled-dev` @ `a4ddef3`, PR #24; `15S + 16R = 31R`)

---

## 1. Executive Summary & Verdict

| Mode | Metric | `15V` (Baseline, 31R) | `16A-47R` (Candidate, 47R) | Delta (`16A - 15V`) | Notes |
|---|---|---:|---:|---:|---|
| **`--shared 1` (`F=1, B=76`)** | 64/64 2-epoch Verify | PASS (`0.003891`) | PASS (`0.003891`) | Identical | 335,544,320 elems x 2 epochs |
| | **Cold L2 `all_ranks_mean`** (20r) | `786.02 us` | **`783.75 us`** | **`-2.27 us`** | **New all-time best** |
| | **Cold L2 `slowest_p50`** (20r) | `796.69 us` | **`795.51 us`** | **`-1.18 us`** | Mean `795.80` (`-0.88`), Min `791.53` (`-1.26`), p95 `802.31` (`+2.19`) |
| | **Profile 64-Rank Mean** (Ep10) | `785.95 us` | **`782.11 us`** | **`-3.84 us`** | 64-rank p50 `781.59` (`-3.89`), Min `772.13` (`-5.93`), Max `796.73` (`-1.87`) |
| | **Profile `all_ranks_mean`** (8r) | `784.52 us` | **`780.38 us`** | **`-4.14 us`** | Profile `slowest_p50`: `794.28` vs `796.61` (`-2.33 us`) |
| | **Ep10 `C_end - G_end`** (p50 / mean / max) | `73.43 / 72.71 / 81.80 us` | **`70.40 / 70.03 / 75.76 us`** | **`-3.03 / -2.68 / -6.04 us`** | `rd - dd` p50 `30.61` vs `37.99` (**`-7.38 us`**) |
| | **Ep10 `G_end`** (p50 / mean / max) | `713.33 / 713.24 / 727.73 us` | **`711.73 / 712.08 / 723.49 us`** | **`-1.60 / -1.16 / -4.24 us`** | Zero GMM interference (`n_ov=0`) |
| **`--shared 0` (`F=0, B=68`)** | 64/64 2-epoch Verify | PASS (`0.003891`) | PASS (`0.003891`) | Identical | 100% clean, zero foreign processes |
| | **Cold L2 `all_ranks_mean`** (20r) | `727.05 us` | **`725.25 us`** | **`-1.80 us`** | **New all-time best** |
| | **Cold L2 `slowest_p50`** (20r) | **`737.71 us`** | `745.00 us` | **`+7.29 us`** | Mean `743.59` (`+4.95`), Min `736.14` (`+3.44`), p95 `749.56` (`+3.65`) |
| | **Profile 64-Rank Mean** (Ep10) | `731.47 us` | **`727.80 us`** | **`-3.67 us`** | **New all-time best**; p50 `726.96` (`-3.98`), Min `718.69` (`-6.79`), Max `749.06` (`+9.53`) |
| | **Profile `all_ranks_mean`** (8r) | `728.90 us` | **`726.17 us`** | **`-2.73 us`** | Profile `slowest_p50`: `742.48` vs `741.02` (`+1.46 us`) |
| | **Ep10 `C_end - G_end`** (p50 / mean / max) | `67.38 / 65.84 / 74.85 us` | **`63.98 / 62.98 / 69.42 us`** | **`-3.40 / -2.86 / -5.43 us`** | `rd - dd` p50 `16.78` vs `26.29` (**`-9.51 us`**) |
| | **Ep10 `G_end`** (p50 / mean / max) | `663.26 / 665.63 / 687.98 us` | `662.81 / 664.82 / 698.85 us` | `-0.45 / -0.81 / +10.87 us` | Zero GMM slowdown (`GMM2 ov 11.85` vs `pre 12.74`) |
| | **Ep10 `C_end - red_done`** (p50 / mean / p95 / max) | **`5.88 / 5.95 / 6.96 / 7.37 us`** | `7.54 / 7.62 / 10.57 / 11.03 us` | **`+1.66 / +1.67 / +3.61 / +3.66 us`** | **48-worker barrier/finish regression** |

**Verdict: NO-GO for direct merge (split & fix in Stage 16B).**
- **Feature ② (`16W` borrowed 47R tail) is a decisive win**: drives all-time record 64-rank means on **both** modes (`--shared 1` Cluster Mean **`782.11 us` / `-3.84 us`**, Cold L2 `all_ranks_mean` **`783.75 us` / `-2.27 us`**; `--shared 0` Cluster Mean **`727.80 us` / `-3.67 us`**, Cold L2 `all_ranks_mean` **`725.25 us` / `-1.80 us`**) with **zero GMM interference**, `W32..W47` absorbing `360–412` tokens (`35–40%` of total) at **`0.942–0.963 us/tok`** (`s0`) and **`1.175–1.307 us/tok`** (`s1`).
- **Feature ① (`S` skip CQE `tail_wait`) + 48-worker finish wait caused the `--shared 0` slowest-rank tail regression (`+7.29 us` Cold L2 p50, Skew `14.05 -> 30.38 us`)** and capped `--shared 1` slowest-rank gain to `-1.18 us` despite `-3.84 us` cluster mean gain.

---

## 2. 48-Worker (`0..47`) Trace Deep Dive & Root Cause

### 2.1 `--shared 1` (`F=1, B=76`) — `16A-47R` vs `15V` (Ep10)

| Trace | `S0` `dd / nd` | `S (1..15)` `fr - dd` (min/p50/max) | `S` Toks (min/p50/max/sum) | `S` `us/tok` (p50) | `R (16..31)` Toks (sum) / `us/tok` (p50) | `W (32..47)` Toks (sum) / `us/tok` (p50) | Group End Alignment (`S / R / W`) |
|---|---|---|---|---:|---|---|---|
| **`16A` Rank 0** (`max_tid=47`) | `738.3 / 739.7` | **`+5.9 / +19.5 / +25.1`** | `8 / 12 / 16` (`164`) | `1.663` | `468` (`24..32`) / `1.675` | **`392` (`20..28`) / `1.175`** | `777.5 / 775.1 / 776.0` |
| **`16A` Slowest Rank 7** (`max_tid=47`) | `744.5 / 744.9` | **`+0.6 / +16.9 / +42.3`** | `4 / 12 / 18` (`187`) | `1.317` | `425` (`20..32`) / `2.100` | **`412` (`24..28`) / `1.307`** | `786.1 / 787.0 / 786.0` |
| `15V` Rank 0 (`max_tid=31`) | `737.6 / 739.2` | `+1.6 / +1.8 / +10.5` | `23 / 26 / 29` (`390`) | `1.462` | `634` (`34..51`) / `1.479` | — (`0`) | `777.6 / 778.0 / —` |
| `15V` Slowest Rank 43 (`max_tid=31`) | `741.8 / 742.5` | `+1.7 / +1.7 / +2.5` | `24 / 28 / 32` (`419`) | `1.389` | `605` (`36..41`) / `1.575` | — (`0`) | `791.0 / 791.0 / —` |

- **Cluster Means (`16A` vs `15V`)**: `D_end 170.3 vs 169.8`, `W_end 393.0 vs 394.1`, `G_end 712.1 vs 713.2` (`-1.1 us`), `data_done 743.6 vs 742.4` (`+1.2 us`), `first_red 710.0 vs 706.9`, `red_dur 63.9 vs 73.1` (**`-9.2 us`**), `C_end 782.1 vs 786.0` (`-3.9 us`).
- **GMM Interference (`n_ov = 0` on all 4 ops)**:
  - `16A` Rank 0: `GMM1 27.81`, `GMM2 12.74`, `ShG1 33.06`, `ShG2 11.41` (vs `15V` `27.72 / 12.50 / 32.60 / 11.47`).
  - `16A` Rank 7: `GMM1 27.77`, `GMM2 12.74`, `ShG1 34.45`, `ShG2 11.33` (vs `15V` Rank 43 `27.80 / 12.72 / 34.25 / 11.46`).

### 2.2 `--shared 0` (`F=0, B=68`) — `16A-47R` vs `15V` (Ep10)

| Trace | `S0` `dd / nd` | `S (1..15)` `dd_range` | `S` `fr - dd` (min/p50/max) | `S` Toks (sum) / `us/tok` (p50) | `R (16..31)` Toks (sum) / `us/tok` (p50) | `W (32..47)` Toks (sum) / `us/tok` (p50) | Group End Alignment (`S / R / W`) |
|---|---|---|---|---|---|---|---|
| **`16A` Rank 0** (`max_tid=47`) | `693.0 / 693.7` | **`[687.0, 706.0]`** | **`-13.3 / -9.1 / +11.7`** | `184` (`8..17`) / `1.694` | `480` (`20..36`) / `1.922` | **`360` (`12..24`) / `0.942`** | `710.6 / 710.8 / 713.4` |
| **`16A` Slowest Rank 42** (`max_tid=47`) | `719.0 / 719.7` | `[717.6, 724.1]` | **`+0.9 / +8.5 / +12.0`** | `120` (`8..8`) / `0.925` | `716` (`32..52`) / `1.528` | **`188` (`8..16`) / `0.963`** | `740.0 / 735.5 / 740.2` |
| `15V` Rank 0 (`max_tid=31`) | `698.3 / 699.1` | `[698.4, 702.4]` | `+1.5 / +1.8 / +4.2` | `279` (`14..22`) / `1.253` | `745` (`32..56`) / `1.464` | — (`0`) | `728.3 / 727.4 / —` |
| `15V` Slowest Rank 36 (`max_tid=31`) | `708.8 / 709.3` | `[706.7, 712.5]` | `+1.6 / +1.7 / +6.8` | `248` (`12..18`) / `1.275` | `776` (`40..60`) / `1.402` | — (`0`) | `734.7 / 733.8 / —` |

- **Cluster Means (`16A` vs `15V`)**: `D_end 171.9 vs 172.1`, `W_end 390.3 vs 391.4`, `G_end 664.8 vs 665.6` (`-0.8 us`), **`data_done 703.6 vs 698.7` (`+4.9 us`!)**, `first_red 639.4 vs 644.0`, `red_dur 80.7 vs 81.5`, `C_end 727.8 vs 731.5` (`-3.7 us`).
- **GMM Interference (Zero slowdown)**:
  - `16A` Rank 0: `GMM1 n_ov=1 (26.63 vs pre 27.81)`, `GMM2 n_ov=69 (ov 11.85 vs pre 12.74)`.
  - `16A` Rank 42: `GMM1 n_ov=5 (25.37 vs pre 27.72)`, `GMM2 n_ov=30 (ov 12.07 vs pre 13.26)`.

---

## 3. Root-Cause Diagnosis & Stage 16B Action Plan

Three specific findings explain why 64-rank mean dropped **`-3.7 to -3.8 us`** while slowest-rank tail regressed on `--shared 0` (`+7.29 us` Cold L2 p50) and left `~3–4 us` on the table on `--shared 1`:

1. **Lazy CQE polling (`Feature ①`) delays `S` `data_done` and traps `S1..S15` in probe/backoff stalls**:
   - On `--shared 0` Rank 0, `S1..S15` did start reducing `-9.1 to -13.3 us` before `data_done`, **but** deferring CQE drain pushed `S`'s `data_done` out to **`706.0 us`** (`+13.0 us` behind `S0`'s `693.0 us`), inflating 64-rank mean `data_done` by **`+4.9 us`** (`703.6` vs `698.7`).
   - On `--shared 1` (`Rank 0` `fr - dd = +19.5 us` p50; `Rank 7` `fr - dd = +16.9 / +42.3 us`, e.g. `wid 9` `dd=739.6 -> fr=781.9`, only 4 tokens!) and `--shared 0` Slowest `Rank 42` (`fr - dd = +8.5 / +12.0 us`, `dd=724.1 -> fr=732.6`, only 8 tokens/core!), entering `reduce_sentinel()` before `data_done` caused `S1..S15` to enter the pre-arrival / probe backoff path (`10 us` / `1 us` sleeps) instead of running `15V`'s clean `1.7 us` `data_done -> zero_probe_stream` handoff.
2. **48-worker finish / exit barrier (`C_end - red_done`) regressed `+1.67 us` mean / `+3.66 us` max**:
   - `--shared 0` 64-rank `c_end - rd`: `16A` **`7.54 / 7.62 / 10.57 / 11.03 us`** (p50/mean/p95/max) vs `15V` **`5.88 / 5.95 / 6.96 / 7.37 us`**.
   - Slowest rank `red_done -> c_end`: `16A` `7.4 us` (`s1` rank 7) and `6.5 us` (`s0` rank 42) vs `15V` `5.5 us` (`s1` rank 43) and `2.7 us` (`s0` rank 36).
   - Likely caused by `S0` polling 48 worker done-flags + deferred `poll_early_send_cqe()` draining after `reduce_done` + `Pool W` return/epilogue sync across 48 AIVs.
3. **High-Leverage Stage 16B Plan**:
   - **Ablation / Isolation**: Keep **Feature ② (`16W -> 47R`) ONLY** and **revert Feature ①** (restore `15V`'s clean `tail_wait` pre-claim + immediate `data_done` + `1.7 us` `zero_probe_stream` transition on `S1..S15`) so remote peers see `data_done` promptly and `S1..S15` never stall `+8..42 us` in probe backoff.
   - **Trim `C_end - red_done` back to `<= 4–5 us`**: remove extra epilogue/finish polling overhead across the 48 Combine workers (and verify `Pool W` exit does not delay `c_end`).
   - **Expected Stage 16B Target**: combine `16A`'s `-3.7 to -4.1 us` 64-rank mean gain with `15V`'s tight tail (`Skew ~14–18 us`) → **`--shared 1 < 790–792 us` (`mean ~780 us`)** and **`--shared 0 ~732–735 us` (`mean ~722–725 us`)**.
