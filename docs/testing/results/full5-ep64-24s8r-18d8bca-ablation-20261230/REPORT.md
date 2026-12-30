# Full5 EP64 `--shared 1` Fused DC32 `24S + 8R` (`18d8bca`) Evaluation

## 1. Verdict & Key Findings

- **Candidate**: `codex/megamoe-pooled-wgs-v2-c1 @ 18d8bcace724c3adceaea9c8dda8a191bcf57bb1` (`24S + 8R` fused DC32, B1+B2 default ON, `balanced_dc32` Half0/Half1 symmetric placement, `0 B` binary size delta vs `d815f40`, `64/64 x 2` `--verify 1` bit-exact PASS).
- **Verdict**:
  - **`24S + 8R` (`--qp-ports auto`: `18x6p + 6x2p + 7 FM`)**: **NO-GO / HOLD** — Cold L2 20r is essentially flat vs `16S + 16R` (`all_ranks_mean = 686.84` vs `686.59 us`, `+0.25 us`; `slowest_p50 = 693.28` vs `693.49 us`, `-0.21 us`), **but Ep10 Combine `dd - g_end` regresses by `+4.34 us` (`29.69 -> 34.03 us`) and total exposed tail `c_end - g_end` regresses by `+4.36 us` (`47.24 -> 51.60 us`)**.
  - **`24S + 8R` (`--qp-ports six`: `24x6p + 7 FM`)**: **STRONG NO-GO** — regresses **`+12.18 us` `all_ranks_mean` (`698.77 us`) / `+11.46 us` `slowest_p50` (`704.95 us`)**, with `dd - g_end` exploding to **`48.91 us` (`+19.22 us`)**.
- **Architectural Takeaway**: Proves `dd - g_end = 29.7 us` at `16S + 16R` is **not** limited by Send core / QP count; splitting routed blocks across 24 QPs instead of 16 worsens per-QP fragmentation/egress contention and pushes `S` cores into Reduce `+8.1 us` later (`rel_g_p50: -4.51 -> +3.56 us`). Recommend locking **`16S + 16R` (`d815f40` with B1+B2 default ON, `--qp-ports auto`, `--combine-intra mesh`)** for PR gates.

---

## 2. Cold L2 20r & Profile 8r Summary (0 Glitches, Symmetric Cross-Chassis 4+4)

| Config | Commit | `--qp-ports` | Verify | `all_ranks_mean` | `slowest_p50` | `slowest_mean` | `slowest_p95` | Profile 8r `p50` |
|---|---|---|---|---:|---:|---:|---:|---:|
| **`16S + 16R` (baseline winner)** | `d815f40` | `auto` (`12x6p+4x2p`) | PASS | **`686.59`** | `693.49` | `693.60` | `697.26` | `694.51` |
| `24S + 8R` (`auto`) | `18d8bca` | `auto` (`18x6p+6x2p`) | PASS (bit-exact) | `686.84` (`+0.25`) | **`693.28`** (`-0.21`) | **`693.37`** (`-0.23`) | **`696.83`** (`-0.43`) | **`694.29`** (`-0.22`) |
| `24S + 8R` (`six`) | `18d8bca` | `six` (`24x6p`) | — | `698.77` (`+12.18`) | `704.95` (`+11.46`) | `705.23` (`+11.63`) | `709.59` (`+12.33`) | `708.67` (`+14.16`) |

---

## 3. Ep10 64-Rank & 48-tid Trace Audit (`ov_arg = 0`, `neg = 0`, `c_overlaps = 0`)

| Metric (Ep10, 64 ranks, us) | **`16S + 16R` (`d815f40`)** | **`24S + 8R` (`18d8bca auto`)** | **`24S + 8R` (`18d8bca six`)** |
|---|---:|---:|---:|
| `wall` (`mean / max`) | **`693.83 / 704.35`** | `695.68 / 702.10` | `705.26 / 715.17` |
| `g_end` (`mean / max`) | `646.59 / 658.18` | `644.08 / 659.75` (`-2.51`) | `643.31 / 656.56` |
| **`dd - g_end`** (`mean / p50 / max`) | **`29.69 / 29.99 / 40.11`** | **`34.03 / 35.05 / 46.50`** (`+4.34`) | **`48.91 / 49.10 / 58.05`** (`+19.22`) |
| `rd - dd` (`mean / p50 / max`) | `14.75 / 15.48 / 26.27` | `14.62 / 15.01 / 22.75` | `9.55 / 9.73 / 18.20` |
| `c_end - rd` (`mean / max`) | `2.80 / 3.05` | `2.95 / 3.58` | `3.50 / 6.90` |
| **`c_end - g_end`** (`mean / p50 / max`) | **`47.24 / 48.29 / 60.19`** | **`51.60 / 52.62 / 61.29`** (`+4.36`) | **`61.95 / 61.20 / 73.28`** (`+14.71`) |
| `C_ResetBank` (`n / mean / p50`) | `16 / ~12` | `8 / 23.53..24.44 / 24.0..24.9` | `8 / 24.51 / 24.63` |
| `S` first Reduce rel `g_end` (`p50`) | **`-4.51`** (`S1..S15`) | `+3.56` (`rank0`) / `+2.54` (`rank48`) (`S1..S23`) | `+4.12` / `+3.69` |
| `W32..W47` first Reduce rel `g_end` (`p50`) | `-33.69` / `-21.15` | `-19.36` / `-21.12` | `-17.52` / `-23.44` |
| Pre-`dd` tokens (`S+R+W / 1024`) | `974 (95.1%)` / `807 (78.8%)` | `913 (89.2%)` / `997 (97.4%)` | `1015 (99.1%)` / `931 (90.9%)` |
| `C_ReduceHit` (`mean / p50 / p95`) | `1.47 / 1.02 / —` | `1.48 / 1.04..1.06 / 2.88..3.04` | `1.80..2.01 / 1.06..1.08 / 8.72..9.07` |
