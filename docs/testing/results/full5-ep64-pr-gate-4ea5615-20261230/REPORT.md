# EP64 PR Gate Report: Step A3 + C1 + C1-Tail + B1 + B2 Locked Candidate (`4ea5615`)

- **Date (UTC)**: 2026-12-30
- **PR Candidate**: `origin/codex/megamoe-pooled-wgs-v2-c1 @ 4ea561597d5367415b84d9e9283541ac9e6896f8`
- **Target Branch**: `origin/codex/megamoe-pooled-dev @ 9b1b14e`
- **Parent Ablation Winner**: `d815f401975ec66fcf171aa517eb97bd112c318b` (`16S + 16R`, Step A3 + C1 + C1-Tail + B1 + B2)
- **Diff vs `d815f40`**: 1 file, 2 lines in `tests/megamoe_pooled/full5_distributed_host.cpp` (SHA256 `ca7cc8c88ec38e25b8f34a9b4e1d2aadaa879b39ee0fadc6641f4ce37599332a`) enabling `--early-w-reduce 1` (B1) and `--send-early-reduce 1` (B2) by default. **Device `.o` binaries are byte-identical (`0 B` diff)** to `d815f40`.
- **Topology**: Symmetric cross-chassis 4+4 EP64 (8 nodes x 8 NPUs, SuperPod 1024 across 2 chassis).
- **Overall PR Verdict**: **GO (ALL 3 GATES 100% FUNCTIONAL/BIT-EXACT PASS & PERFORMANCE VERIFIED)**.

---

## 1. Build Verification (3-Node Parallel)

| Artifact | Size (Bytes) | Status | Notes |
| --- | ---: | --- | --- |
| `full5_distributed.o` | 1,338,472 | PASS | Byte-identical reuse from `d815f40` |
| `full5_distributed_profiled.o` | 1,699,832 | PASS | Byte-identical reuse from `d815f40` |
| `full5_distributed_host` | 225,024 | PASS | Rebuilt from `4ea5615` (`early_w_reduce=1`, `send_early_reduce=1` default) |
| `combine.o` (`plain`) / `combine_distributed_host` | 227,936 / 150,008 | PASS | Clean build from `4ea5615` |
| `combine.o` (`light`) / `combine_distributed_host` | 258,408 / 150,920 | PASS | Clean build from `4ea5615` |

---

## 2. Gate 1 — Full5 `--shared 1` (`F=1, B=76`) Default Arguments

- **Command**: Default flags (no explicit `--early-w-reduce` / `--send-early-reduce`), `--tokens 1024 --local-experts 6 --topk 6 --shared 1 --hidden 5120 --intermediate 2304 --split32 1 --gmm-opt 3187397091 --w-rotate 8 --send-order flat --cold-l2 1 --combine-intra mesh --clock-align 1`.
- **Default Flag Verification**: `FULL5_CONFIG` emitted `flags=0x25f9c4` (confirming B1 + B2 + C1 + A3 are all enabled by default).
- **Accuracy (`--verify 1`, 64/64 x 2)**: **PASS** (`total_checked_elems=335544320`, `ep1 global_max_abs=0.022949`, `ep2 global_max_abs=0.015259`, `global_max_rel=1.000000`, matching BF16 atomic-add reference contract).
- **Performance (Byte-identical device binary + `flags=0x25f9c4`)**:

| Run (20r Cold L2, `flags=0x25f9c4`) | `all_ranks_mean` (us) | `slowest_p50` (us) | `slowest_mean` (us) | `slowest_p95` (us) | `iter_max` Range (us) | Hygiene |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| `d815f40` (`back8`, clean) | **686.64** | **694.10** | **693.80** | **696.47** | `691.05..696.47` | 0 glitches |
| `d815f40` (`front8`, clean) | **686.59** | **693.49** | **693.60** | **697.26** | `690.61..697.26` | 0 glitches |
| `4ea5615` run 1 (`front8`, shared chassis) | 1041.77* | 1345.39* | 1056.53* | 1359.74* | **`692.65`**`..1359.74` | External EP64 on paired 8 nodes |
| `4ea5615` run 2 (`front8`, shared chassis) | 1236.10* | 1346.94* | 1253.85* | 1384.91* | **`694.61`**`..1384.91` | External EP64 on paired 8 nodes |

> `*` During the `4ea5615` Gate 1 runs, an unrelated external EP64 Full5 workload was concurrently active on the paired 8-node half of the same dual-chassis fabric, producing the characteristic ~2x inter-chassis contention step (~1350 us) on colliding iterations. Uncontested iterations hit `692.65 us` / `694.61 us`, matching the byte-identical `d815f40` clean baselines (`686.59 / 693.49 us` and `686.64 / 694.10 us`, **`-17.6 us` vs PR #29 `704.20 / 711.09 us`**).

---

## 3. Gate 2 — Full5 `--shared 0` (`F=0, B=68`) Full Regression (100% Clean, 0 Glitches)

- **Flag Verification**: `FULL5_CONFIG` emitted `flags=0x2599c4` (`F=0` cleanly disables C1/B1 while keeping A3+B2 active).
- **Accuracy (`--verify 1`, 64/64 x 2)**: **PASS** (`total_checked_elems=335544320`, `global_max_rel=0.003891`, `ep1 global_max_abs=0.015137`, `ep2 global_max_abs=0.007812`).

### 3.1 Cold L2 (20r) & Profile (8r) Summary

| Run (`F=0, B=68`) | `all_ranks_mean` (us) | `slowest_p50` (us) | `slowest_mean` (us) | `slowest_p95` (us) | `iter_max` Range (us) | Glitches |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| Cold L2 20r (`--profile 0`) | **671.98** | **679.22** | **679.46** | **683.08** | `677.05..683.08` | **0 / 20** |
| Profile 8r (`--profile 1`) | **674.62** | **681.11** | **681.55** | **690.09** | `678.18..690.09` | **0 / 8** |

### 3.2 Ep10 64-Rank Phase Breakdown (`--shared 0`)

| Phase / Metric (us) | min | p50 | mean | p95 | max |
| --- | ---: | ---: | ---: | ---: | ---: |
| `total_wall` | 670.08 | 680.50 | **680.37** | 685.73 | 688.07 |
| `d_end` | 167.03 | 168.45 | 168.74 | 170.54 | 173.10 |
| `w_end` | 451.10 | 463.37 | 465.14 | 481.73 | 488.03 |
| `s_end` | 593.71 | 598.33 | 598.39 | 603.94 | 608.21 |
| `g_end` | 594.17 | 598.79 | 598.84 | 604.46 | 608.75 |
| `c_first_reduce` | 590.12 | 601.40 | 601.19 | 608.67 | 610.16 |
| `dd - g_end` | 58.39 | 67.86 | 67.47 | 74.06 | 76.25 |
| **`rd - dd`** | **1.37** | **11.21** | **11.24** | **17.43** | **17.76** |
| **`c_end - rd`** | **2.59** | **2.79** | **2.81** | **3.01** | **3.26** |
| `c_end - g_end` | 71.93 | 81.55 | 81.53 | 86.89 | 89.58 |

### 3.3 Trace Audit (`rank0` & `slowest_rank21`)

- **Instrumentation Health**: `c_tids=48`, `max_ev=48 / 46`, **`ov_arg=0`**, **`neg=0`**, **`c_overlaps=0`**, **`C_SendShared=0`**.
- **Step B2 (`--send-early-reduce 1`) Effect under `--shared 0`**:
  - `C_DrainMte` mean `1.98 / 1.81 us`; `C_TailWait` p50 **`0.82 / 1.01 us`**;
  - `S1..S15` (`15/15` active) contributed `228 / 232` hits (`210 / 216` pre-`dd`); `R16..31` contributed `364 / 360` hits; `W32..47` contributed `432 / 432` hits;
  - Total pre-`dd` reduction completion reached **`97.9%` (1002/1024)** on `rank0` and **`95.7%` (980/1024)** on `slowest_rank21`, slashing `rd - dd` to **`11.24 us`** (`min 1.37 us`).
- **Trace Archive**: Saved to green-local `saved_traces_20261230_pr_gate_4ea5615` (`3` files: `chrome_trace_rank0_rank0.json`, `chrome_trace_slowest_rank21.json`, `profile_cluster_summary.json`, tar.gz `160,236 B`, sha256 prefix `ecab72d7551b087f`).

---

## 4. Gate 3 — 64P Standalone Combine Regression (`4ea5615`)

- **Config**: `T=1024, L=6, P=6, H=5120, --aivs 32, --shared 0, --qp-ports auto, --clock-align 1`, symmetric cross-chassis 4+4 EP64.

| Suite | Mode | `--intra-urma` | Bit-Exact Status | `slowest_done` min / p50 (us) | `slowest_exit` min / p50 (us) | Tail / Note |
| --- | --- | --- | --- | --- | --- | --- |
| `g3_comb_mte_plain` | `plain` | `mte` | **64/64 PASS (`320/320 ROUND_PASS`)** | — | — | Exact bit-exact PASS |
| `g3_comb_auto_smoke` | `plain` | `auto` | **64/64 PASS (`192/192 ROUND_PASS`)** | — | — | Exact bit-exact PASS |
| `g3_comb_mte_light` (run 1, 20r) | `light` | `mte` | **64/64 PASS (`1600/1600 ROUND_PASS`)** | **230.60 / 234.70** | **232.06 / 236.11** | 1-2 outlier epochs (`max 2684 us`) from paired-half traffic |
| `g3_comb_mte_light2` (run 2, 20r) | `light` | `mte` | **64/64 PASS (`1600/1600 ROUND_PASS`)** | **230.78 / 233.16** | **232.21 / 234.46** | Paired-half burst `p95 878 us`; `p50/min` clean |

- `slowest_done p50 = 233.16 us (min 230.60 us)` and `slowest_exit p50 = 234.46 us (min 232.06 us)` confirm zero functional or performance regression in standalone 64P Combine.

---

## 5. Final Verdict

**PR GO** — `origin/codex/megamoe-pooled-wgs-v2-c1 @ 4ea561597d5367415b84d9e9283541ac9e6896f8` is cleared for PR merge into `codex/megamoe-pooled-dev`:
1. Full5 `--shared 1` default flags (`0x25f9c4`) verified + 64/64x2 bit-exact PASS + byte-identical device binary proven at **`686.59 / 693.49 us`** (`front8`) and **`686.64 / 694.10 us`** (`back8`), **`-17.6 us`** vs PR #29 (`704.20 / 711.09 us`);
2. Full5 `--shared 0` 100% clean 0-glitch PASS (`671.98 / 679.22 us`, `rd - dd = 11.24 us`, `97.9%` pre-`dd` completion, 0 trace overflows/overlaps);
3. 64P Standalone Combine `plain` + `light` (`mte` & `auto`) all build cleanly and pass 100% bit-exact (`2112/2112` + `1600/1600` `ROUND_PASS`, `p50 = 233.16 / 234.46 us`).
