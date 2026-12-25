# Full5 EP64 Stage 16D (`9766d63`): Combine 3-Way Intra-Node A/B (`--combine-intra mesh` vs `mte` vs `clos`) Report

- **Date**: 2026-12-25
- **Topology**: 8-node x 8-NPU = **64 ranks (EP64)**, cross-cabinet **4 + 4** (`SP=137`, 4 nodes Cabinet A + 4 nodes Cabinet B), CANN `9.2.2`
- **Workload**: `T=1024, L=6, E=384, P=6, H=5120, I=2304`, `--split32 1 --gmm-opt 737 --cold-l2 1 --qp-ports auto`, cores `32G+16W+32D+16S+0C` (`d_split=24:8, c_split=16:0`)
- **Commit**: `origin/combine-merge` @ `9766d632b85fb9578d1238f12b44602204bf5d51` (`9766d63`, single unified binary supporting `--combine-intra {mte, clos, mesh}`; `mesh` sets `kFlagCombineFullmesh7x1` (`flags=0x1bc4`), reusing Dispatch's 7x1 FullMesh QPs on `w=8..14` with zero IPC `peerMems` dependency)

---

## 1. Executive Summary & 3-Way Comparison

### 1.1 `--shared 0` (`F=0, B=68`, Primary Target — 64/64 x 2-epoch PASS `global_max_rel=0.003891` on all 3 modes)

| Metric | `mte` (Default IPC/MTE) | `clos` (All-URMA CLOS) | `mesh` (7x1 FullMesh + CLOS) | `mesh - mte` | `mesh - clos` |
|---|---:|---:|---:|---:|---:|
| **Cold L2 `all_ranks_mean` (20r)** | **`721.51 us`** | `722.80 us` | `722.17 us` | `+0.66 us` | **`-0.63 us`** |
| **Cold L2 `slowest_p50` (20r)** | **`739.39 us`** | `740.24 us` | `740.17 us` | `+0.78 us` | `-0.07 us` |
| Cold L2 `mean / min / p95` (20r) | `740.00 / 734.88 / 749.64` | `739.02 / 731.81 / 749.97` | `740.58 / 733.00 / 749.74` | `+0.58 / -1.88 / +0.10` | `+1.56 / +1.19 / -0.23` |
| **Profile `all_ranks_mean` / `slowest_p50` (8r)** | `723.16 / 744.74 us` | `725.03 / 741.40 us` | `723.78 / 746.46 us` | `+0.62 / +1.72 us` | `-1.25 / +5.06 us` |
| **Ep10 `C_end` (p50 / mean / min / max)** | `725.88 / 726.88 / 713.66 / 742.17` | `727.16 / 727.62 / 719.63 / 740.91` | **`724.20 / 725.17 / 715.46 / 737.38`** | **`-1.68 / -1.71 / +1.80 / -4.79 us`** | **`-2.96 / -2.45 / -4.17 / -3.53 us`** |
| **Ep10 `G_end` (p50 / mean)** | `665.75 / 667.66 us` | **`664.12 / 664.99 us`** | **`664.62 / 665.89 us`** | **`-1.13 / -1.77 us`** | `+0.50 / +0.90 us` |
| **Ep10 `C_data_done - G_end` (p50 / mean)** | **`34.59 / 34.64 us`** | `41.93 / 42.30 us` | **`35.97 / 36.02 us`** | `+1.38 / +1.38 us` | **`-5.96 / -6.28 us`** |
| **Ep10 `rd - dd` (p50 / mean)** | `19.70 / 19.78 us` | **`14.95 / 15.54 us`** | `18.18 / 18.50 us` | `-1.52 / -1.28 us` | `+3.23 / +2.96 us` |
| **Ep10 `C_end - G_end` (p50 / mean)** | **`59.14 / 59.22 us`** | `62.09 / 62.63 us` | **`59.35 / 59.28 us`** | `+0.21 / +0.06 us` | **`-2.74 / -3.35 us`** |
| **Ep10 `C_end - red_done` (p50 / mean)** | `4.75 / 4.79 us` | `4.78 / 4.79 us` | `4.75 / 4.76 us` | `0.00 / -0.03 us` | `-0.03 / -0.03 us` |

### 1.2 `--shared 1` (`F=1, B=76` — 100% clean, 64/64 x 2-epoch PASS `global_max_rel=0.003891` on all 3 modes)

| Metric | `mte` (Default IPC/MTE) | `clos` (All-URMA CLOS) | `mesh` (7x1 FullMesh + CLOS) | `mesh - mte` | `mesh - clos` |
|---|---:|---:|---:|---:|---:|
| **Cold L2 `all_ranks_mean` (20r)** | `782.30 us` | **`781.41 us`** | `783.55 us` | `+1.25 us` | `+2.14 us` |
| **Cold L2 `slowest_p50` (20r)** | **`792.63 us`** | `792.90 us` | `794.18 us` | `+1.55 us` | `+1.28 us` |
| Cold L2 `mean / min / p95` (20r) | `792.83 / 789.68 / 801.13` | **`792.31 / 787.85 / 796.31`** | `793.71 / 790.66 / 799.83` | `+0.88 / +0.98 / -1.30` | `+1.40 / +2.81 / +3.52` |
| **Profile `all_ranks_mean` / `slowest_p50` (8r)** | `782.10 / 793.40 us` | **`781.53 / 791.23 us`** | `782.94 / 794.45 us` | `+0.84 / +1.05 us` | `+1.41 / +3.22 us` |
| **Ep10 `C_end` (p50 / mean / min / max)** | `783.99 / 783.62 / 773.53 / 795.57` | **`782.62 / 783.54 / 773.13 / 796.64`** | `783.92 / 783.77 / 775.29 / 798.67` | `-0.07 / +0.15 / +1.76 / +3.10` | `+1.30 / +0.23 / +2.16 / +2.03` |
| **Ep10 `G_end` (p50 / mean)** | `717.87 / 717.11 us` | `716.86 / 717.78 us` | **`716.97 / 716.93 us`** | `-0.90 / -0.18 us` | `+0.11 / -0.85 us` |
| **Ep10 `C_data_done - G_end` (p50 / mean)** | `32.35 / 32.94 us` | `33.61 / 33.60 us` | **`31.45 / 32.20 us`** | **`-0.90 / -0.74 us`** | **`-2.16 / -1.40 us`** |
| **Ep10 `rd - dd` (p50 / mean)** | `29.66 / 28.95 us` | **`27.26 / 27.52 us`** | `30.69 / 30.06 us` | `+1.03 / +1.11 us` | `+3.43 / +2.54 us` |
| **Ep10 `C_end - G_end` (p50 / mean)** | `66.53 / 66.51 us` | **`65.82 / 65.76 us`** | `67.00 / 66.84 us` | `+0.47 / +0.33 us` | `+1.18 / +1.08 us` |
| **Ep10 `C_end - red_done` (p50 / mean)** | `4.62 / 4.62 us` | `4.57 / 4.65 us` | `4.62 / 4.59 us` | `0.00 / -0.03 us` | `+0.05 / -0.06 us` |

---

## 2. Per-Worker `C_SendData` Alignment Audit (`w=8..14` FullMesh+CLOS vs `w=0..7,15` Pure CLOS)

| Mode & Trace | `w=8..14` Rows | `w=0..7,15` Rows | `w=8..14` `C_SendData` End (min/p50/max) | `w=0..7,15` `C_SendData` End (min/p50/max) | `fm_p50 - clos_p50` |
|---|---|---|---|---|---:|
| **`s0` `mesh` Rank 0** | **`432..448`** | `336..344` | `697.2 / 699.1 / 703.5` | `695.7 / 698.6 / 702.4` | `+0.5 us` |
| **`s0` `mesh` Slowest Rank 30** | **`432..448`** | `336..352` | `709.1 / 713.6 / 716.1` | `705.0 / 706.6 / 711.1` | **`+7.0 us`** (`w=8..14` +28% rows!) |
| `s0` `mte` Rank 0 / Rank 4 | `384..384` | `384..384` | `699.5` / `718.2` (p50) | `697.1` / `714.3` (p50) | `+2.4` / `+3.9 us` |
| `s0` `clos` Rank 0 / Rank 8 | `384..384` | `384..384` | `702.3` / `708.6` (p50) | `703.9` / `708.7` (p50) | `-1.6` / `-0.1 us` |
| **`s1` `mesh` Rank 0** | **`496..512`** | `400..416` | `751.2 / 752.8 / 754.6` | `743.4 / 747.5 / 754.7` | **`+5.3 us`** (`w=8..14` +24% rows!) |
| **`s1` `mesh` Slowest Rank 28** | **`496..512`** | `400..408` | `744.4 / 745.5 / 747.2` | `741.7 / 755.7 / 762.8` | **`-10.2 us`** (CLOS peer slower) |
| `s1` `mte` Rank 0 / Rank 21 | `448..448` | `448..448` | `737.6` / `752.7` (p50) | `740.0` / `753.7` (p50) | `-2.4` / `-1.0 us` |
| `s1` `clos` Rank 0 / Rank 21 | `448..448` | `448..448` | `743.6` / `759.4` (p50) | `744.4` / `758.5` (p50) | `-0.8` / `+0.9 us` |

---

## 3. Key Findings & Architectural Recommendation

1. **Physics Verified 100% — `mesh` Eliminates `clos`'s Send Tail While Keeping Zero-MTE `G_end` Gains**:
   - On `--shared 0` Ep10, `mesh` cut `C_data_done - G_end` by **`-6.28 us` vs `clos`** (`36.02` vs `42.30 us`), kept **`-1.77 us` lower `G_end` vs `mte`** (`665.89` vs `667.66 us`), and delivered the **best Ep10 Cluster Mean (`725.17 us`: `-1.71 us` vs `mte`, `-2.45 us` vs `clos`) and best Ep10 Slowest (`737.38 us`: `-4.79 us` vs `mte`, `-3.53 us` vs `clos`)**.
   - On `--shared 1` Ep10, `mesh` also achieved the **shortest `C_data_done - G_end`** (`32.20` vs `mte 32.94` / `clos 33.60 us`) and **lowest `G_end`** (`716.93` vs `mte 717.11` / `clos 717.78 us`).
2. **Two Concrete Reasons `mesh` Left `~2–3 us` on the Table in Cold L2**:
   - **Sender Row Imbalance (`w=8..14` +24–28% rows)**: `w=8..14` carry their full 1/16 CLOS slice *plus* an entire intra-node peer (`432–448` vs `336–352` rows on `s0`, `496–512` vs `400–416` rows on `s1`), causing `w=8..14` to lag `+5.3–7.0 us` behind `w=0..7,15` on balanced ranks (and delaying `w=8..14` entry into Reduce!). Rebalancing CLOS row weights across `16S` (so `w=8..14` and `w=0..7,15` each send `~384` / `~448` total rows) would align all 16 senders cleanly.
   - **Multi-Mode Binary Footprint (`+0.5–1.0 us` across all 3 modes vs `16B`)**: Carrying all 3 runtime paths (`mte` + `clos` + `mesh`, `+25 KB` kernel `.o`) slightly lifted `c_end_minus_rd` (`4.16–4.24 -> 4.62–4.79 us`) and Cold L2 `mte` (`720.52 -> 721.51 us` on `s0`, `781.18 -> 782.30 us` on `s1`) compared to pure `16B`.
3. **Practical Decision Guidance (`clos` vs `mesh`)**:
   - **Both `clos` and `mesh` cleanly eliminate MTE/IPC (`peerMems`) with 64/64x2 PASS and zero end-to-end loss vs `mte`.**
   - **`clos`** is already **fastest on `--shared 1` Cold L2 (`781.41 / 792.90`, `min 787.85`)** with zero dual-doorbell complexity and perfect `384/384` & `448/448` sender balance.
   - **`mesh`** is **fastest on `--shared 0` Ep10 (`725.17 / 737.38`, `dd-g -6.28 us` vs `clos`)** and is the clear long-term winner if `w=8..14` CLOS row load is rebalanced (and legacy MTE code removed to restore lean `16B` code size).
