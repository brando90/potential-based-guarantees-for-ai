# Results: Experiment 31 (`Lean v4.36.0 RLVR Support Dichotomy & Spot-Check Equalizer + Multi-Scale Qwen3-14B/32B On-Policy Contextual GRPO`)

**Status:** RUNNING (started `2026-12-29T13:12:00-08:00`)
**Last updated:** `2026-12-29T14:38:00-08:00`
**Pre-registration:** [`PREREG.md`](PREREG.md) (`76d280c`; pre-Part-B2 `AMENDMENT_01` locked at `11d8610`) · [`PROTOCOL.md`](PROTOCOL.md)
**Predicted wall-clock time:** Initial `45 mins (± 15 mins)`; revised to `130 mins (± 25 mins)` total from `13:12 PST` (`~50 mins` remaining for `qwen3-14b` seed 3 tail + `qwen3-32b-awq` 3 seeds + PDF build & dual-family QA).

## Phase Progress

| Phase | Scope | Status | Measured Numbers So Far |
|---|---|---|---|
| **Pre-Registration (`PREREG.md`)** | Lock exact prompts, models, GRPO equations, Holm–Bonferroni tests on `origin/main` before rollouts | `DONE` | Locked at `76d280c` (`0` rollouts executed prior to push); pre-Part-B2 `AMENDMENT_01` (`0/480` Lean demo overlap) locked at `11d8610` (`0` Part B2 rollouts executed prior to push) |
| **Part A (`RLVRSupportAndSpotCheck.lean`)** | Pure core-Lean `v4.36.0` module #13 + `Lean.collectAxioms` + `20`-mutant audit + `Fraction` grid + `0/480` Lean demo-overlap check | `DONE` (`H31-1 SUPPORTED`) | `22/22` public theorems verified (`0` `sorry`, `0` `native_decide`, zero Mathlib, standard axioms only); `20/20` (`100%`) counterexample-certified false mutants killed in `21.32s`; `0/1,203` `Fraction` violations (`203` grid + `1,000` random groups); `0/480` Lean definitional prompt-demo overlaps |
| **Part B1 (`Regime E` Zero-Hint Support Census)** | `Qwen3-14B` + `Qwen3-32B-AWQ` (`432` rollouts, `0/480` demo overlap) on held-out `val+test` (`n = 24`) | `DONE` (`H31-2 SUPPORTED`) | `Qwen/Qwen3-14B`: `pass@1 C = 0/24`, `sampled P = C = Gap = 0/192`; `Qwen/Qwen3-32B-AWQ`: `pass@1 P = C = 1/24 (Gap = 0/24)`, `sampled P = C = Gap = 0/192`; pooled `sample_gap = 0/384 = 0.00% <= 2.0%` (`0` timeouts) |
| **Part B2 (`Regime M` 3-Seed × 2-Scale On-Policy GRPO)** | `5` arms + `Base` (`12,096` live rollouts across `Qwen3-14B` & `Qwen3-32B-AWQ`) | `IN PROGRESS` (`2.4/6` runs done) | `Qwen/Qwen3-14B` Seeds `20261229` & `20261230` COMPLETE (archived in `results/checkpoints/`): `ArmA (P-only)` `C=6.2%/6.2%, Gap=41.7%/40.6%` (`s3: C=6.2%, Gap=45.8%`); `ArmB (Full C)` `C=17.7%/12.5%, Gap=7.3%/17.7%` (`s3: C=16.7%, Gap=11.5%`); `ArmC (Unif 1/3 γ=2)` `C=12.5%/20.8%, Gap=13.5%/20.8%` (`-67.5%` $C$-queries: `54` vs. `166`); `ArmD (Det 1/3 γ=2)` `unaudited_gap=28.1%/39.1%` vs. `ArmC` `15.6%/25.0%`; `ArmE (Naive 1/3 γ=0)` `C=9.4%/9.4%, Gap=29.2%/37.5%` |

**TLDR-end:** [potential-based-guarantees-for-ai: Experiment 31 Part B2 midway checkpoint] Archived completed `Qwen/Qwen3-14B` seeds `20261229` and `20261230` (`4,032` rollouts) on `origin/main`; `Qwen/Qwen3-14B` seed `20261231` and `Qwen/Qwen3-32B-AWQ` (`3` seeds) are running cleanly.
