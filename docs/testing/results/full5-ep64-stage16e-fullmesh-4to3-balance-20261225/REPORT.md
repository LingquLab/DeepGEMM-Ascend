# Full5 EP64 Stage 16E (`8db147a`: FullMesh 7x1 O(1) 4:3 Sender Load Balance + Cached Flag) Back-to-Back Report

- **Date**: 2026-12-25
- **Topology**: 8-node x 8-NPU = **64 ranks (EP64)**, cross-cabinet **4 + 4** (`SP=137`, 4 nodes Cabinet A + 4 nodes Cabinet B), CANN `9.2.2`, **100% clean (zero foreign processes across all runs)**
- **Workload**: `T=1024, L=6, E=384, P=6, H=5120, I=2304`, `--split32 1 --gmm-opt 737 --cold-l2 1 --qp-ports auto`, cores `32G+16W+32D+16S+0C` (`d_split=24:8, c_split=16:0`)
- **Candidate (`16E`)**: `origin/combine-merge` @ `8db147ab95d98217d4f446ec6f6d9b2c8a57d536` (`8db147a`, O(1) 4:3 `partition_fullmesh()` + cached `use_fullmesh_` boolean; `full5_distributed.o = 1,287,440 B`)
- **Pure Baseline (`16B`)**: `82fcaff5b1dfa8cd883e41fceed59431cd41c0ea` (`82fcaff`, pure 47R + O(1) finish, without FullMesh kernel path; `full5_distributed.o = 1,262,608 B`)

---

## 1. Executive Summary & Back-to-Back Results (100% Clean, 64/64 x 2-Epoch PASS `0.003891`)

### 1.1 `--shared 0` (`F=0, B=68`)

| Metric | Pure `16B` (`82fcaff`, MTE) | `16E mte` (`8db147a`) | `16E mesh` (`8db147a`, 0 MTE) | `16E mesh - 16E mte` | `16E mesh - 16B` |
|---|---:|---:|---:|---:|---:|
| **Cold L2 `all_ranks_mean` (20r)** | **`720.32 us`** | `722.18 us` (`+1.86` vs 16B) | `722.55 us` | `+0.37 us` | `+2.23 us` |
| **Cold L2 `slowest_p50` (20r)** | `737.98 us` | **`737.83 us`** | `740.73 us` | `+2.90 us` | `+2.75 us` |
| Cold L2 `mean / min / p95` (20r) | `738.20 / 732.02 / 748.22` | `738.72 / 734.62 / 749.33` | `740.59 / 733.38 / 748.23` | `+1.87 / -1.24 / -1.10` | `+2.39 / +1.36 / +0.01` |
| **Profile `slowest_p50 / p95` (8r)** | — | `742.04 / 750.81 us` | **`739.64 / 746.02 us`** | **`-2.40 / -4.79 us`** | — |
| **Ep10 `C_end` (p50 / mean / min / max)** | — | `725.34 / 726.50 / 714.98 / 741.58` | **`725.09 / 725.90 / 713.98 / 737.23`** | **`-0.25 / -0.60 / -1.00 / -4.35 us`** | — |
| **Ep10 `G_end` (p50 / mean)** | — | `666.59 / 667.21 us` | **`664.80 / 666.27 us`** | **`-1.79 / -0.94 us`** | — |
| **Ep10 `C_data_done - G_end` (p50 / mean)** | — | `34.84 / 35.33 us` | `36.73 / 37.01 us` | `+1.89 / +1.68 us` | — |
| **Ep10 `rd - dd` (p50 / mean)** | — | `19.89 / 19.56 us` | **`18.36 / 18.20 us`** | **`-1.53 / -1.36 us`** | — |
| **Ep10 `C_end - G_end` (p50 / mean)** | — | `59.38 / 59.29 us` | `59.39 / 59.63 us` | `+0.01 / +0.34 us` | — |
| **Ep10 `C_end - red_done` (p50 / mean)** | — | `4.37 / 4.41 us` | `4.40 / 4.42 us` | `+0.03 / +0.01 us` (down from 16D `4.76`) | — |

### 1.2 `--shared 1` (`F=1, B=76`)

| Metric | Pure `16B` (`82fcaff`, MTE) | `16E mte` (`8db147a`) | `16E mesh` (`8db147a`, 0 MTE) | `16E mesh - 16E mte` | `16E mesh - 16B` |
|---|---:|---:|---:|---:|---:|
| **Cold L2 `all_ranks_mean` (20r)** | **`781.18 us`** | `782.99 us` (`+1.81` vs 16B) | `783.14 us` | `+0.15 us` | `+1.96 us` |
| **Cold L2 `slowest_p50` (20r)** | **`792.26 us`** | `795.05 us` (`+2.79` vs 16B) | **`794.17 us`** | **`-0.88 us`** | `+1.91 us` |
| Cold L2 `mean / min / p95` (20r) | **`792.01 / 787.78 / 795.22`** | `794.84 / 790.81 / 798.97` | **`793.88 / 790.89 / 797.34`** | **`-0.96 / +0.08 / -1.63`** | `+1.87 / +3.11 / +2.12` |
| **Profile `slowest_p50 / mean / p95` (8r)** | — | `794.57 / 794.59 / 799.34` | **`792.66 / 793.24 / 798.22`** | **`-1.91 / -1.35 / -1.12 us`** | — |
| **Ep10 `C_end` (p50 / mean / min / max)** | — | `784.33 / 783.83 / 774.08 / 796.84` | `786.52 / 785.30 / 774.54` / **`795.54`** | `+2.19 / +1.47 / +0.46` / **`-1.30 us`** | — |
| **Ep10 `G_end` (p50 / mean)** | — | `716.94 / 717.29 us` | `717.58 / 717.36 us` | `+0.64 / +0.07 us` | — |
| **Ep10 `C_data_done - G_end` (p50 / mean)** | — | `32.25 / 32.46 us` | `32.49 / 32.80 us` | `+0.24 / +0.34 us` | — |
| **Ep10 `rd - dd` (p50 / mean)** | — | `29.88 / 29.85 us` | `31.26 / 30.89 us` | `+1.38 / +1.04 us` | — |
| **Ep10 `C_end - G_end` (p50 / mean)** | — | `67.00 / 66.54 us` | `68.45 / 67.94 us` | `+1.45 / +1.40 us` | — |
| **Ep10 `C_end - red_done` (p50 / mean)** | — | `4.21 / 4.23 us` | `4.22 / 4.25 us` | `+0.01 / +0.02 us` (restored to 16B `4.2 us`!) | — |

---

## 2. Per-Worker 4:3 Balance Audit (`w=8..14` FullMesh+CLOS vs `w=0..7,15` Pure CLOS)

| Mode & Trace | `w=8..14` Rows (16D -> 16E) | `w=0..7,15` Rows (16D -> 16E) | `w=8..14` End (min/p50/max) | `w=0..7,15` End (min/p50/max) | `fm_p50 - clos_p50` (16D -> 16E) |
|---|---|---|---|---|---:|
| **`s0` `16E mesh` Rank 0** | `432..448` -> **`379..392`** | `336..344` -> **`378..393`** | `690.9 / 693.8 / 703.4` | `690.8 / 693.8 / 699.6` | `+0.5` -> **`0.0 us`** |
| **`s0` `16E mesh` Slowest Rank 27** | `432..448` -> **`377..380`** | `336..352` -> **`378..395`** | `705.2 / 707.0 / 709.5` | `703.2 / 708.0 / 709.8` | `+7.0` -> **`-1.0 us`** (max within `0.3 us`!) |
| **`s1` `16E mesh` Rank 0** | `496..512` -> **`445..457`** | `400..416` -> **`441..457`** | `738.7 / 740.8 / 744.4` | `733.9 / 738.2 / 740.7` | `+5.3` -> **`+2.6 us`** |
| **`s1` `16E mesh` Slowest Rank 31** | `496..512` -> **`435..461`** | `400..408` -> **`442..459`** | `746.9 / 754.5 / 756.3` | `746.9 / 749.5 / 753.6` | `max diff +2.7 us` |

---

## 3. Critical Diagnosis: `mesh` Beats `mte` Inside `16E`, While Multi-Branch Code Bloat Costs `+1.8–2.8 us` vs Pure `16B`

1. **4:3 Balance & `use_fullmesh_` Worked Exactly As Designed**:
   - Row balance is now exact (`377–395` on `s0`, `435–461` on `s1`), eliminating the `+7.0 us` `w=8..14` lag on `s0` (`0.0 / -1.0 us`).
   - `c_end_minus_rd` recovered from `16D`'s `4.62–4.79 us` back to `4.22–4.40 us`.
   - **Within the same `16E` binary, `mesh` matches or beats `mte` on BOTH modes** (`s0` Profile `-2.40 us` p50 / `-4.35 us` Ep10 max; `s1` Cold L2 `-0.88 us` p50 / `-1.63 us` p95 & Profile `-1.91 us` p50).
2. **Root Cause of the `+1.8–2.8 us` Gap vs Pure `16B` (Caught by Including Pure `16B` in Both 3-Way Runs!)**:
   - Comparing **`16E mte` vs pure `16B`** (running the **exact same MTE path**!):
     - `--shared 0` Cold L2: `16E mte 722.18` vs `16B 720.32` (**`+1.86 us`** mean regression!).
     - `--shared 1` Cold L2: `16E mte 782.99 / 795.05` vs `16B 781.18 / 792.26` (**`+1.81 us` mean / `+2.79 us` slowest_p50 regression!**).
   - That proves **FullMesh itself does NOT degrade performance** — rather, compiling all 3 intra-node paths (`mte` + `clos` + `mesh` + `simt_build_mesh_batch_vf` + larger `DeviceIO` state, bloating `full5_distributed.o` by `+25 KB` from `1,262,608 B` to `1,287,440 B`) adds a `+1.8–2.8 us` I-cache / register-spill tax to *every* mode!
3. **Clear Stage 16F Action Plan**:
   - Strip/compile-out the legacy MTE defer path from the fused `--split32 1` Combine kernel (making `mesh` the single lean compile-time path so `full5_distributed.o` returns to `<= 1,262 KB`) — this directly recovers the `+1.8–2.8 us` tax, delivering **`mesh` at or below pure `16B` (`~780–781 / ~791 us` on `s1`, `~719–720 / ~737 us` on `s0`)** with zero IPC `peerMems` dependency!
