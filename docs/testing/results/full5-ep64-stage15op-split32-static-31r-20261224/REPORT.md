# Full 5-Pool EP64 Stage 15O & Stage 15P (`--split32 1`, Static Weighted 31R Sentinel) Report

## 1. Scope & Commits
- **Topology**: 8-node (4+4 cross-chassis) EP64 (`world=64`), `--split32 1 --gmm-opt 737 --cold-l2 1 --shared 1` (`T=1024, L=6, P=6, F=1, H=5120, I=2304, B=76`, `32G+16W+32D+16S+0C`, `intra_node=auto`, `qp_ports=auto`).
- **Environment note**: A noisy chassis-0 node that caused periodic ~2.7 ms `rank 31` stalls in earlier runs was replaced with a healthy node on the same chassis (`no0` clean 8-node set, zero external NPU contention). `--shared 0` was cancelled prior to cluster release per user instruction; all `--shared 1` Cold L2 + 96-core Profile + Chrome Trace artifacts were collected cleanly.
- **Commits**:
  - **Baseline (`dev`)**: `origin/codex/megamoe-pooled-dev` @ `a19867b6422d3e3e974901774017b2ff28113fb4` (`16S+16R`, `RankReady` barrier -> `31R`).
  - **Stage 15O (`15O-16S`, `15O-8S`)**: `origin/combine-merge` @ `9380119e6ca89cec1908ee36105f115c5c7e30f0` (static one-shot weighted split: `R` takes interleaved prefix `[0, split)`, `S` takes contiguous suffix `[split, 1024)`, `head_start=10`).
  - **Stage 15P (`15P-16S`, `15P-8S`)**: `origin/combine-merge` @ `63924c378d68e259acc8f816e9a27610202db65a` (flipped S/R split: `S` takes contiguous prefix `[0, s_total)`, `R` takes interleaved suffix `[s_total, 1024)`, `head_start=8`).

## 2. Correctness (64/64 x 2-Epoch Verification)
All evaluated variants (`dev`, `15O-16S`, `15O-8S`, `15P-16S`, `15P-8S`) passed 64/64 rank 2-epoch verification (`335,544,320` checked elements per epoch, `global_max_rel = 0.003891`, bit-exact parity with `dev`).

## 3. Clean 8-Node `--shared 1` Cold L2 Results (20 Measured Iterations)

| Variant | Commit | Split (`S` / `R`) | Cold L2 `p50` (us) | `mean` (us) | `min` (us) | `p95` (us) | `all_ranks_mean` (us) | Delta vs `dev` `p50` |
|---|---|---|---:|---:|---:|---:|---:|---:|
| **`dev` (base)** | `a19867b` | barrier -> `15S` (31) + `16R` (35) | **805.79** | **805.42** | **797.08** | **813.89** | **797.20** | — |
| **`15P-16S`** | `63924c3` | `15S:[0,433)` (28–29) + `16R:[433,1024)` (36–37) | 813.45 | 813.76 | 808.54 | 818.30 | 801.59 | +7.66 us (-1.37 vs `15O-16S`) |
| **`15O-16S`** | `9380119` | `16R:[0,606)` (37–38) + `15S:[606,1024)` (27–28) | 814.82 | — | 809.56 | 817.34 | 802.62 | +9.03 us |
| **`15P-8S`** | `63924c3` | `7S:[0,187)` (26–27) + `24R:[187,1024)` (34–35) | 823.79 | 823.45 | 818.85 | 827.75 | 810.70 | +18.00 us (-0.78 vs `15O-8S`) |
| **`15O-8S`** | `9380119` | `24R:[0,847)` (35–36) + `7S:[847,1024)` (25–26) | 824.57 | — | 820.45 | 827.21 | 811.41 | +18.78 us |

## 4. 64-Rank Cluster Profile & Per-Worker Chrome Trace Diagnosis (Epoch 10)

### 4.1 64-Rank Distribution (`min / median / max`, us)

| Metric (64 ranks, us) | `dev` (`a19867b`) | `15O-16S` (`9380119`) | `15P-16S` (`63924c3`) | `15P-8S` (`63924c3`) |
|---|---|---|---|---|
| `G_end` | 701.6 / 710.1 / 716.5 | 703.2 / 711.3 / 723.1 | 699.9 / 710.4 / 720.7 | 700.1 / 712.1 / 722.9 |
| `C_data_done` | 721.7 / 732.9 / 747.6 | 728.4 / 737.1 / 749.1 | 722.9 / 735.1 / 749.2 | 732.1 / 746.2 / 755.4 |
| `C_first_reduce` | 758.9 / 760.8 / 764.2 | 681.8 / 707.0 / 744.1 | 708.3 / 723.3 / 741.1 | 679.9 / 720.9 / 746.6 |
| `C_reduce_done` | 797.5 / 800.4 / **804.6** | 788.6 / 797.4 / 812.1 | **786.1** / **797.1** / 812.1 | 792.2 / 805.5 / 816.1 |
| `C_end` | 802.6 / 805.4 / **809.0** | 794.9 / 803.3 / 817.1 | **792.4** / **802.6** / 817.2 | 797.8 / 810.5 / 821.8 |
| `red_done - data_done` | **50.9** / 67.5 / 77.9 | 53.9 / 61.4 / 65.4 | 54.1 / **62.7** / 65.0 | 51.7 / 60.6 / 66.4 |

### 4.2 Rank-0 Per-Worker `S` vs `R` Spans (`chrome_trace_rank0_rank0.json`)

| Variant | `S` `C_SendData` end (us) | `S` `C_NotifyReady` end (us) | `S` `C_Reduce` span (dur / toks) | `R` `C_Reduce` span (dur / toks) | `S` stall (`notify_end -> S_start`) |
|---|---:|---:|---|---|---:|
| `dev` (`a19867b`) | 726.0–730.2 | 745.2–747.5 | `[762.4..798.7]` (31.0–36.3 us / 31) | `[762.4..801.7]` (34.7–38.9 us / 35) | waits for `all_ready` (~762.4 us) |
| `15O-16S` (`9380119`) | 730.6–738.6 | 731.9–738.9 | `[761.7..799.1]` (30.9–36.4 us / 28) | `[718.8..770.0]` (41.3–44.1 us / 38) | **+24.6 to +30.7 us** |
| `15P-16S` (`63924c3`) | 728.0–732.8 | 728.5–733.2 | `[758.4..796.0]` (32.6–36.6 us / 29) | `[734.0..780.4]` (39.3–42.1 us / 37) | **+28.2 to +30.6 us** |
| `15P-8S` (`63924c3`) | 732.4–735.2 | 732.8–735.7 | `[762.5..799.2]` (31.2–34.7 us / 27) | `[730.6..777.3]` (39.2–41.9 us / 35) | **+29.7 to +31.1 us** |

## 5. Key Conclusions & Next Optimization Targets
1. **Sentinel already beats `dev` on fastest and median ranks, but loses on the slowest rank**: `15P-16S` beat `dev` on fastest rank (`792.4` vs `802.6`, `-10.2 us`) and median rank (`802.6` vs `805.4`, `-2.8 us`), yet lost on slowest rank (`817.2` vs `809.0`, `+8.2 us`) and Cold L2 `slowest_p50` (`813.45` vs `805.79`, `+7.66 us`).
2. **Root cause #1 — Unexplained ~28–30 us stall on `S1..S(send-1)` after `C_NotifyReady` on every rank**:
   - Flipping `S` from suffix `[606, 1024)` (`15O`) to prefix `[0, 433)` (`15P`) did **not** eliminate `S`'s ~28–30 us stall (`728.6 -> 759.1 us` on `S1`, even though `S1` owns rank-0-local `token 0` whose 6 routed rows and `shared_out[0]` are all produced locally on rank 0 before `732.8 us`!).
   - Across all 64 ranks, `red_done - data_done` stays locked near a constant `~62.7 us` (`~28 us` stall + `~35 us` reduce) on fastest (`rank 9`: `722.9 -> 786.1`), middle (`rank 0`: `732.8 -> 796.0`), and slowest (`rank 46`: `749.2 -> 812.1`) ranks alike. By contrast, `dev`'s barrier aligns fast ranks to the slowest rank so the slowest rank only pays `red_done - data_done = 50.9 us` (`747.6 -> 804.6`).
   - Eliminating this ~28 us `S` stall would pull the slowest rank from `812.1` down toward `~784 us` (`C_end < 790 us`).
3. **Root cause #2 — Sentinel per-token Reduce is ~12–15% slower than `dev` (`1.19–1.22` vs `1.06 us/tok`)**:
   - Extra `140` `asc_max(b16)` instructions + `asc_reduce_max` + status store in `vf_combine_reduce_sentinel_512b_tail`;
   - Per-token `wait<PIPE_V, PIPE_S>` + `DSB_UB` + scalar status check before `MTE3` writeback in `reduce_sentinel_commit`;
   - 8-token `run_sentinel_batch` pipeline flush (`kSentinelBatchLimit = 8`) + uncached GM scalar `probe_token_coarse` reads.
4. **Root cause #3 — `8S` underperforms `16S` by ~10 us on `--shared 1`**: `15P-8S` `C_data_done` mean is `745.3 us` vs `15P-16S` `736.3 us` (`+9.0 us`), confirming 8 send workers/QPs are send-bandwidth bound when `F=1`.
5. **Recommended next steps**:
   - Instrument/isolate the exact `~28–30 us` gap between `C_NotifyReady` and `first_reduce` on `S1..S15` in sentinel mode;
   - Evaluate a hybrid path (sentinel early streaming on `R`, switching to zero-sentinel `vf_combine_reduce` once `all_ready` arrives to recover `1.06 us/tok`);
   - On `dev` (`805.79 us` clean baseline), target the 64-rank `G_end` skew (`17.7 us`) and `G_end -> C_data_done` tail (`30 us`), which reduce wall-time 1:1.
