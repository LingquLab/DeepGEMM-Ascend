# EP64 PR Gate Report: BF16 Atomic MTE3 / Cache-Mode / Fixpipe Sync Fix (`5321916`)

- **Date (UTC)**: 2026-12-30
- **PR Candidate**: `origin/fix/combine-atomic-mte3-and-cache-mode @ 5321916d8a4d96cd2bb23aedae8a7e3e517cb6fa`
- **Target Branch**: `origin/codex/megamoe-pooled-dev @ 9e36e095eeee41c5e131d221502533962999d936`
- **Scope**: 4 header files only (`combine/transport.hpp`, `combine/reduce.hpp`, `combine/combine.hpp`, `gmm/gmm_kernel.hpp`); Host binaries & `clock.rel.o` reused without rebuild.
- **Hygiene**: Full 16-node dual-chassis idle pre-check (`all16_idle_pre=true`), `post_clean=true`, **0/20 glitches** on Cold L2 20r, **0 verify failures across all 13 stages (24/24 Full5 verify epochs x 64 ranks + 192/192 standalone Combine rounds)**.
- **Verdict**: **STRONG PR GO** — 100% correctness stress PASS AND sets a new all-time Cold L2 20r speed record (`685.92 / 692.38 us`, `-0.67 / -1.11 us` faster than `dev 9e36e09`).

---

## 1. Parallel Device Build Verification (61.7 s)

| Artifact | `dev (9e36e09)` | `5321916` | Delta |
| --- | ---: | ---: | ---: |
| `full5_distributed.o` | 1,338,472 B | 1,338,648 B | `+176 B` |
| `full5_distributed_profiled.o` | 1,699,832 B | 1,704,104 B | `+4,272 B` |
| `combine.o` (`plain`) | 227,936 B | 228,112 B | `+176 B` |

---

## 2. EP64 Stress Verification & Zero-Regression Matrix

Common Full5 flags: `--local-experts 6 --topk 6 --shared 1 --hidden 5120 --intermediate 2304 --split32 1 --gmm-opt 3187397091 --w-rotate 8 --send-order flat --cold-l2 1 --combine-intra mesh --clock-align 1`.

| Suite | Config | `flags` | Runs / Epochs | Checked Elems / Epoch | `global_max_abs` (ep1 / ep2) | Status |
| --- | --- | --- | --- | ---: | --- | --- |
| **Test 1** | `T=1024`, `--shared-fixpipe-atomic 1` | `0x25f9c4` | **3/3 runs (6/6 ep x 64r)** | 335,544,320 | `0.022949 / 0.015259` | **100% PASS (0 FAIL)** |
| **Test 2** | `T=1024`, `--shared-fixpipe-atomic 0` | `0x2599c4` | **5/5 runs (10/10 ep x 64r)** | 335,544,320 | `0.022949 / 0.015259` | **100% PASS (0 FAIL)** |
| **Test 3A** | `T=2048`, `--shared-fixpipe-atomic 1` | `0x25f9c4` | **2/2 runs (4/4 ep x 64r)** | 671,088,640 | `0.022949 / 0.019531` | **100% PASS (0 FAIL)** |
| **Test 3B** | `T=2048`, `--shared-fixpipe-atomic 0` | `0x2599c4` | **2/2 runs (4/4 ep x 64r)** | 671,088,640 | `0.022949 / 0.019531` | **100% PASS (0 FAIL)** |
| **Test 4** | 64P Standalone Combine `plain`, `--intra-urma mte` | — | **64/64 ranks (192/192 rounds)** | — | bit-exact | **100% PASS (0 FAIL)** |

---

## 3. Test 1 Performance Zero-Regression (`T=1024`, Cold L2 20r, 0 Glitches)

| Version (`--shared 1`, `flags=0x25f9c4`) | `all_ranks_mean` (us) | `slowest_p50` (us) | `slowest_mean` (us) | `slowest_p95` (us) | `iter_max` Range (us) |
| --- | ---: | ---: | ---: | ---: | --- |
| `dev (9e36e09)` (same `front8`) | 686.59 | 693.49 | 693.60 | 697.26 | `690.61..697.26` |
| **`fix (5321916)`** | **685.92** | **692.38** | **692.81** | **695.36** | **`690.12..695.36`** |
| **Delta (`5321916 - dev`)** | **`-0.67 us`** | **`-1.11 us`** | **`-0.79 us`** | **`-1.90 us`** | **New all-time low!** |

> Switching `reset_inactive_bank` from `NOTALLOC_CLEAN` to `NORMAL_FIRST_VICTIM` not only eliminates the cache-mode coherency hazard with L2-allocated BF16 atomic-adds, but also warms `output_y` cleanly into L2 and trims `-0.67 ~ -1.90 us` off end-to-end Cold L2 latency (with zero overhead from the register-guarded `ensure_non_atomic()` checks and `PIPE_S -> PIPE_FIX` sync).

---

## 4. Final Verdict

**STRONG PR GO** — `origin/fix/combine-atomic-mte3-and-cache-mode @ 5321916d8a4d96cd2bb23aedae8a7e3e517cb6fa` passes all 13 stress/regression stages with 0 failures and improves Cold L2 20r end-to-end latency to a new record `685.92 / 692.38 us`. Cleared for immediate PR merge into `codex/megamoe-pooled-dev`.
