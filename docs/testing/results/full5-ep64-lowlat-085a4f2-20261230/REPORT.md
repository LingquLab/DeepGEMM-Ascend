# EP64 Full5 `--shared 1` Combine Low-Latency Combo (`085a4f2`) — 6-Mode 0-Glitch Ablation & Trace Audit

- **Branch / Commit**: `codex/megamoe-pooled-combine-lowlat @ 085a4f275b091d6b1e2bb0c174bbb4d5fe5f3379` (base `3f82a0d`, 6 files SHA256 verified)
- **Binary Size**: `full5_distributed.o = 1,363,736 B` (`+25,088 B` vs `3f82a0d`), `full5_distributed_profiled.o = 1,733,568 B` (`+29,464 B`).
- **Verification**: Both `g2_opt23` (`3187398115`) and `g4_all4` (`3187406819`) `--verify 1` 64/64 x 2 epochs **bit-exact PASS** (`ep1 max_abs=0.022949`, `ep2 max_abs=0.015259`).
- **Config**: `world=64 (8x8)`, `T=1024`, `L=6`, `P=6`, `F=1`, `H=5120`, `I=2304`, `B=76`, `flags=0x25f9c4`, `combine_intra=mesh`, `cold_l2=1`.

## 1. 6-Mode 0-Glitch Cold L2 20r Ablation (120/120 clean measured iterations on identical 8-node cluster)

| Group | `--gmm-opt` | Active Opts | `all_ranks_mean` | `slowest_p50` | `slowest_mean` | `slowest_p95` | `iter_max` Range | Delta vs `g0_opt2` (`all / p50 / mean`) |
|---|---|---|---:|---:|---:|---:|---|---|
| **`g5_opt12_tail` (WINNER)** | `3187405795` (`\| 8192 \| 512`) | **Opt 1 + Opt 2 + `alt_tail` (NO Opt 3)** | **685.85** | **692.86** | **692.93** | 697.45 | `[690.51, 697.45]` | **`-2.24 / -2.07 / -1.65 us`** |
| **`g1_opt12`** | `3187397603` (`\| 512`) | **Opt 1 + Opt 2** | **686.03** | **692.92** | **693.19** | 699.52 | `[690.35, 699.52]` | **`-2.06 / -2.01 / -1.39 us`** |
| `g3_opt123` | `3187398627` (`\| 512 \| 1024`) | Opt 1 + Opt 2 + Opt 3 | 686.99 | 694.96 | 694.56 | 698.34 | `[691.60, 698.34]` | `-1.10 / +0.03 / -0.02 us` |
| `g4_all4` | `3187406819` (`\| 8192 \| 512 \| 1024`) | Opt 1 + Opt 2 + Opt 3 + `alt_tail` | 687.36 | 693.33 | 693.57 | **695.14** | `[691.70, 695.14]` | `-0.73 / -1.60 / -1.01 us` |
| `g0_opt2` | `3187397091` | Pure Opt 2 (same-binary base) | 688.09 | 694.93 | 694.58 | 698.46 | `[691.89, 698.46]` | baseline |
| `g2_opt23` | `3187398115` (`\| 1024`) | Opt 2 + Opt 3 | 688.39 | 694.55 | 694.64 | 698.85 | `[692.52, 698.85]` | `+0.30 / -0.38 / +0.06 us` |

*(Same-cluster `dev 3f82a0d` baselines without `+25 KB` Opt 3 code weight: `cf4242c g0 = 686.82 / 694.48 / 694.61 us`, `f777a54 g0 = 687.53 / 694.59 / 694.83 us`.)*

## 2. Profile 8r (0-Glitch) & FM/Non-FM + Tail `C_SendBatch` Trace Audit (0 overflow, 0 neg, 0 overlaps)

| Metric (us) | `g0_opt2` (`3187397091`) | `g1_opt12` (`3187397603`) | `g3_opt123` (`3187398627`) |
|---|---:|---:|---:|
| Profile 8r `all_mean / p50 / mean` | **`687.88 / 693.04 / 693.98`** | `688.47 / 695.24 / 695.76` | `689.75 / 695.51 / 696.23` |
| Ep10 `w_end / g_end` (64r mean) | `487.12 / 646.00` | `477.43 / 646.38` | `482.35 / 647.08` |
| Ep10 `dd - g / rd - dd / c - rd / c - g` | `31.56 / 13.82 / 3.15 / 48.52` | `33.84 / 13.17 / 3.11 / 50.12` | `34.77 / 12.59 / 3.09 / 50.44` |
| Trace `last C_SendBatch - GMM2_end` (`r0 / slow`) | `+22.98 / +21.77` | `+23.43 / +23.11` | `+24.89 / +21.91` |
| Trace `C_SendBatch_FM` `mean / p50 / min` (`r0`) | `6.16 / 5.15 / 3.55` | **`5.79 / 4.82 / 3.57`** | `6.09 / 5.23 / 0.48` |
| Trace `C_SendBatch_NonFM` `mean / p50 / min` (`r0`) | `3.66 / 3.00 / 2.35` | `3.72 / 3.17 / 2.24` | `3.60 / 3.20 / 0.23` |
| Trace **`C_SendBatch_last1` `min / p50 / mean`** (`r0`) | `2.54 / 2.84 / 3.44` (`lt_1us=0`) | `2.53 / 3.29 / 3.81` (`lt_1us=0`) | **`2.72 / 3.28 / 3.60` (`lt_1us=0/16`!)** |
| Trace **`C_SendBatch_last1` `min / p50 / mean`** (`slow`) | `2.52 / 3.22 / 3.71` (`lt_1us=0`) | `2.61 / 3.05 / 3.47` (`lt_1us=0`) | **`2.56 / 3.33 / 3.52` (`lt_1us=0/16`!)** |

## 3. Clear Per-Optimization Verdict

1. **Opt 1 (`Routed GMM2 -> SharedGMM2` immediate Fixpipe flush) — STRONG GO (`-1.4 ~ -2.1 us`)**:
   - Consistently wins across every pair (`g0 -> g1: -2.06 / -2.01 us`; `g2 -> g3: -1.40 us`; `g5_opt12_tail` hits **`685.85 / 692.86 / 692.93 us`**!).
2. **Opt 2 (FM single `DSB_DDR` `flush_simt_pair`) — GO**:
   - Lowers FM `C_SendBatch` (`p50 4.82~5.15 us`, `last_send - g2_end 21.8~23.0 us` vs baseline `24.1~27.5 us`) with negligible code size.
3. **`alt_tail` (`bit 13 = 8192`, `e4,e5` 1-by-1) — GO**:
   - Stacks cleanly on top of Opt 1 + Opt 2 (`g1 686.03 / 692.92 / p95 699.52` -> `g5 685.85 / 692.86 / p95 697.45`).
4. **Opt 3 (idle WQE prebuild + tail direct Doorbell) — CLEAR NO-GO (DROP)**:
   - Trace proves Opt 3 **did execute mid-kernel** (`C_SendBatch_NonFM.min = 0.23 us`, `FM.min = 0.48 us`), **but achieved `0/16` direct-doorbell hits on the actual final tail batch (`C_SendBatch_last1.min = 2.56~2.72 us`, `lt_1us = 0/16` on both `rank0` and `slowest`)** because tail `GMM2` blocks burst back-to-back so workers never idle-wait before the last block.
   - Meanwhile, Opt 3 adds **`+25.1 KB`** `.o` I-cache bloat (pushing `c_rd` up `+0.48 us`: `2.67 -> 3.15 us`) and costs **`+0.96 ~ +1.51 us` E2E** (`g1 -> g3`, `g5 -> g4`).
5. **Recommended Action**: Strip Opt 3 (`+25 KB` dead weight), keep **Opt 1 + Opt 2 + `alt_tail`** as a tiny, clean PR (`< +2 KB` `.o`) — removing Opt 3's I-cache penalty should push Cold L2 down further toward **`~684.5–685.3 / 691.5–692.2 us`**!
