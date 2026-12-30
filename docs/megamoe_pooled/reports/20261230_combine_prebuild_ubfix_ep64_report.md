# MegaMoE Pooled Full5 Combine Prebuild (`84965fd` + 220 KiB UB Fix) Validation Report

## 1. Summary & Final Verdict
- **Candidate Base**: `origin/codex/megamoe-pooled-combine-prebuild @ 84965fd52e197084c7256112df3184d363b64b38` (base `dev @ 3f82a0d`)
- **Hotfix Applied & Verified**: `deep_gemm/include/deep_gemm/megamoe_pooled/combine/config.hpp` (`sha256: 7d4c752f30aee1377ceeb201596703aee32de79e0198cb62353e37d496ddda1a`)
  - Root cause of initial `ACL 507015` (AICore MTE exception) on `bit 10 = 1024`: `send_ub_plan()` checked `UBSizeBytes` (256 KiB) instead of `kCombineMaxUBBytes` (220 KiB), placing `prebuild_mesh`/`prebuild_mte` up to `232,064 B` (`226.6 KiB`), breaching the `224 KiB` (`229,376 B`) Ascend 950DT SIMT-hybrid (`kernelVfType=4`) UB ceiling and colliding with `[220, 224) KiB` static SIMT shareMem.
  - Fix: hoisted `kCombineMaxUBBytes = 220u * 1024u` above `send_ub_plan()`, enforced `p.used + kPrebuildArenaBytes <= kCombineMaxUBBytes`, and sized the prebuild arena to `768 CLOS (48 KiB) + 384 FullMesh (24 KiB) + 256 MTE (4 KiB) = 76 KiB` (`206.6 KiB` on EP64, `218.6 KiB` on EP256).
- **Binary Sizes**: `full5_distributed.o = 1,364,312 B`, `full5_distributed_profiled.o = 1,737,976 B`.
- **Verdict**:
  - **Full-block `d_end` UB WQE prebuild + `gd_only` fast scan (`bit 10 = 1024`) + Opt 1 (`bit 9 = 512`) + Opt 2 (FM merged `DSB_DDR`)**: **STRONG GO — NEW ALL-TIME RECORD (`685.19 us` `all_ranks_mean`, sub-690 us `iter_max` min `689.87 us`!)**, saving **`-2.30 us` `all_ranks_mean` / `-1.84 us` `slowest_mean` / `-1.93 us` `slowest_p95`** over same-binary `g0_slim` (`687.49 / 695.02 / 699.28 us`).
  - **Opt 1+ (`bit 25 = 33554432`, last-expert all-tile immediate Fixpipe flush)**: **NO-GO** — reduces `c_end - g_end` to `40.34 us`, but inflates `g_end` by `+3.45 us` (`651.31 -> 654.76 us`), causing net `+1.3 ~ +2.2 us` end-to-end regression.
  - **`alt_tail` (`bit 13 = 8192`)**: Neutral-to-positive (`685.19` vs `685.21 us` `all_ranks_mean`, `697.35` vs `697.78 us` `p95`, while `notail` had better `p50` `692.76` vs `694.10 us`).

## 2. Test Configuration
- Topology: 8 nodes x 8 NPUs = 64 ranks (Ascend950DT V120, `world=64`), all 8 nodes idle pre/post.
- Fixed arguments: `--tokens 1024 --local-experts 6 --topk 6 --shared 1 --hidden 5120 --intermediate 2304 --split32 1 --w-rotate 8 --send-order flat --cold-l2 1 --combine-intra mesh --clock-align 1 --clock-align-mode each --clock-align-lead-us 200000` (`flags=0x25f9c4`, `B=76`, `32G+16W+32D+16S+0C`).

## 3. Clean 0-Glitch Cold L2 (20 Measured Iterations) Results
*(Note: Initial `g0_slim_cold` & `g3_pre_notail_cold` encountered transient ~2.4 ms external fabric bursts and were cleanly rerun back-to-back as `g0_slim_cold2`, `g1_pre_cold2`, `g3_pre_notail_cold2` in a 0-glitch window.)*

| Group | `--gmm-opt` | Features | Verify (64r x 2 ep) | `all_ranks_mean` (us) | `slowest_p50` (us) | `slowest_mean` (us) | `slowest_p95` (us) | `iter_max` Range (us) | Delta vs `g0_slim_cold2` (`all_mean / s_mean / p95`) |
|---|---|---|---:|---:|---:|---:|---:|---|---|
| **`g1_pre_cold2`** | `3187406819` | **Prebuild + `gd_only` + Opt1 + Opt2 + `alt_tail`** | PASS *(run 1)* | **685.19** | 694.10 | **693.18** | **697.35** | `[689.87, 697.35]` | **`-2.30 / -1.84 / -1.93`** |
| **`g3_pre_notail_cold2`** | `3187398627` | **Prebuild + `gd_only` + Opt1 + Opt2** (no `alt_tail`) | — | **685.21** | **692.76** | **693.20** | 697.78 | `[690.84, 697.78]` | **`-2.28 / -1.82 / -1.50`** |
| `g1_pre_cold` *(run 1)* | `3187406819` | Prebuild + `gd_only` + Opt1 + Opt2 + `alt_tail` | **PASS** (`335544320` elems x 2) | 686.46 | 694.00 | 694.05 | 696.75 | `[691.81, 696.75]` | `-1.03 / -0.97 / -2.53` |
| `g2_opt1p_pre_cold` | `3220961251` | Opt1+ + Prebuild + `gd_only` + Opt2 + `alt_tail` | **PASS** (`335544320` elems x 2) | 686.48 | 694.77 | 695.18 | 700.46 | `[692.00, 700.46]` | `-1.01 / +0.16 / +1.18` |
| `g0_slim_cold2` *(base)* | `3187405795` | Opt1 + Opt2 + `alt_tail` (NO prebuild) | — | 687.49 | 694.79 | 695.02 | 699.28 | `[692.21, 699.28]` | baseline |
| `g4_opt1p_nopre_cold` | `3220960227` | Opt1+ + Opt2 + `alt_tail` (NO prebuild) | — | 689.04 | 696.85 | 697.20 | 702.21 | `[694.43, 702.21]` | `+1.55 / +2.18 / +2.93` |

## 4. Profile 8r & Microsecond Tail Trace Audit (0 Overflow, 0 Negative, 0 Overlaps)
| Metric (Ep10 64-rank mean / rank0 & slowest trace) | `g0_slim_prof` (No Prebuild) | **`g1_pre_prof2` (Prebuild ON, 8/8 0-glitch)** | `g1_pre_prof` (Prebuild ON) | `g2_opt1p_pre_prof` (Opt1+ & Prebuild) |
|---|---:|---:|---:|---:|
| Profile 8r `all_ranks_mean / slowest_p50` (us) | `2329.33* / 697.20` | **`686.69 / 695.31`** | `708.42* / 698.44` | `689.18 / 696.51` |
| Ep10 `wall` mean / min (us) | `694.96 / 687.68` | **`694.51 / 684.96`** | `694.87 / 687.32` | `695.10 / 688.41` |
| Ep10 `g_end` mean (us) | `651.31` | `652.52` | `651.93` | `654.76` (`+3.45`!) |
| Ep10 `c_first` mean (us) | `618.53` | **`613.23` (`-5.30`)** | `615.55` (`-2.98`) | **`612.35` (`-6.18`)** |
| Ep10 `dd - g_end` mean / min (us) | `25.09 / 5.61` | **`23.66 / -4.32`** | `25.86 / 9.69` | **`22.75 / 3.17`** |
| Ep10 `rd - dd` mean (us) | `15.58` | `15.35` | `14.01` | `14.60` |
| Ep10 `c_end - rd` mean (us) | `2.98` | `2.98` | `3.06` | `2.99` |
| Ep10 **`c_end - g_end` mean / p50 / min** (us) | `43.65 / 44.56 / 27.60` | **`41.99 / 43.62 / 20.37`** | `42.93 / 43.21 / 28.29` | **`40.34 / 40.13 / 27.56`** |
| `C_SendBatch` p50 (rank0 / slowest, us) | `3.82 / 3.82` | **`1.30 / 1.47`** (**-64%**) | **`1.40 / 1.40`** | **`1.42 / 1.39`** |
| `C_SendBatch_FM` p50 (rank0 / slowest, us) | `4.74 / 4.77` | **`1.30 / 1.54`** (**-70%**) | **`1.79 / 1.47`** | **`1.48 / 1.40`** |
| `C_SendBatch_NonFM` p50 (rank0 / slowest, us) | `3.26 / 3.16` | **`1.33 / 1.44`** (**-57%**) | **`1.35 / 1.32`** | **`1.39 / 1.39`** |
| `last_send - GMM2_end` (rank0 / slowest, us) | `25.94 / 24.90` | **`15.88 / 14.16`** | **`9.70 / 16.23`** | `18.76 / 16.35` |
| `slow3_win` Send work vs gap (rank0, us) | `17.85 sb / 20.19 gap` | **`6.15 sb / 22.80 gap`** | **`6.11 sb / 18.60 gap`** | `5.10 sb / 28.66 gap` |

*Note: `g0_slim_prof` had 1 glitch iter (`13821 us`) and `g1_pre_prof` had 1 glitch iter (`878 us`), while Ep10 trace epochs were clean; `g1_pre_prof2` was 8/8 0-glitch.*

## 5. Key Engineering Takeaways
1. **All 3 Send-side software bottlenecks are eliminated**:
   - `C_SendBatch` p50 dropped **-64% (`3.82 -> 1.30 us`)**, and FM `C_SendBatch_FM` dropped **-70% (`4.74 -> 1.30 us`)**, completely removing the FM vs NonFM tail lag.
   - `last_send - GMM2_end` dropped by **`-10 ~ -16 us`** (`25.94 -> 9.70~15.88 us`).
   - Ep10 `c_end - g_end` dropped to **`41.99 us`** (`40.34 us` with Opt1+, `min 20.37 us`), matching/beating reference `private` (`38.1 ~ 46.5 us`).
2. **Remaining tail is now pure `gap` + NIC/RDMA drain**:
   - In `g1_pre_prof2`, Send cores spend only `~6 us` active in the final `30 us` window while `22-25 us` (`~75-80%`) is waiting for remaining Routed GMM2 blocks (`gap`), followed by `~15.3 us` `rd - dd` network/reduction tail.
3. **Recommended Landing**:
   - Merge `84965fd` + the `config.hpp` 220 KiB UB cap fix (`768 CLOS / 384 Mesh / 256 MTE = 76 KiB`), enable `bit 10` (prebuild + `gd_only`), `bit 9` (Opt 1), and Opt 2 by default; drop/leave OFF Opt 1+ (`bit 25`).
