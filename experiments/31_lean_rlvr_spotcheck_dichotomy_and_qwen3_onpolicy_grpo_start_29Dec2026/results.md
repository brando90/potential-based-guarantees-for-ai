# Results: Experiment 31 (`Lean v4.36.0 RLVR Support Dichotomy & Spot-Check Equalizer + Multi-Scale Qwen3-14B/32B On-Policy Contextual GRPO`)

**Status:** RUNNING (started `2026-12-29T13:12:00-08:00`)
**Last updated:** `2026-12-29T13:24:00-08:00`
**Pre-registration:** [`PREREG.md`](PREREG.md) (`76d280c`) · [`PROTOCOL.md`](PROTOCOL.md)
**Predicted wall-clock time:** `45 mins (± 15 mins)` (slowest steps: `12,528` live `Qwen3-14B`/`32B` `vLLM` rollouts + pinned `Lean 4.36.0` kernel verification + dual-family QA).

## Phase Progress

| Phase | Scope | Status | Measured Numbers So Far |
|---|---|---|---|
| **Pre-Registration (`PREREG.md`)** | Lock exact prompts, models, GRPO equations, Holm–Bonferroni tests on `origin/main` before rollouts | `DONE` | Locked at `76d280c` (`0` `PotentialBench-60` rollouts executed prior to push) |
| **Part A (`RLVRSupportAndSpotCheck.lean`)** | Pure core-Lean `v4.36.0` module #13 + `Lean.collectAxioms` + `20`-mutant audit + `Fraction` grid + `0/240` Lean demo-overlap check | `DONE` (`H31-1 SUPPORTED`) | `22/22` public theorems verified (`0` `sorry`, `0` `native_decide`, zero Mathlib, standard axioms only); `20/20` (`100%`) counterexample-certified false mutants killed in `19.46s`; `0/1,203` `Fraction` violations (`203` grid + `1,000` random groups); `0/240` Lean definitional prompt-demo overlaps |
| **Part B1 (`Regime E` Zero-Hint Support Census)** | `Qwen3-14B` + `Qwen3-32B-AWQ` (`432` rollouts, `0/180` demo overlap) on held-out `val+test` (`n = 24`) | `IN PROGRESS` | Launching live `vLLM` + `Lean 4.36.0` run |
| **Part B2 (`Regime M` 3-Seed × 2-Scale On-Policy GRPO)** | `5` arms + `Base` (`12,096` live rollouts across `Qwen3-14B` & `Qwen3-32B-AWQ`) | `PENDING` | Queued immediately after Part B1 |

**TLDR-end:** [potential-based-guarantees-for-ai: Experiment 31 Part A complete] Verified `H31-1 SUPPORTED` (`22/22` pure core-Lean `v4.36.0` theorems in `RLVRSupportAndSpotCheck.lean`, `20/20` false mutants killed, `0/1,203` `Fraction` violations, `0/240` Lean demo-task overlaps); launching Part B live `Qwen3-14B`/`32B` rollouts.
