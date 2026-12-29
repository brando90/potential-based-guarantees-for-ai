# Results: Experiment 31 (`Lean v4.36.0 RLVR Support Dichotomy & Spot-Check Equalizer + Multi-Scale Qwen3-14B/32B On-Policy Contextual GRPO`)

**Status:** RUNNING (started `2026-12-29T13:12:00-08:00`)
**Last updated:** `2026-12-29T13:57:00-08:00`
**Pre-registration:** [`PREREG.md`](PREREG.md) (`76d280c`; pre-Part-B2 `AMENDMENT_01` locked at `11d8610`) · [`PROTOCOL.md`](PROTOCOL.md)
**Predicted wall-clock time:** Initial `45 mins (± 15 mins)`; revised to `130 mins (± 25 mins)` total from `13:12 PST` after measuring exact live `vLLM` + 8-worker `Lean 4.36.0` kernel throughput (`~220 s/arm` across `30` arms + `Base` = `12,096` Part B2 rollouts, plus PDF rebuilds and dual-family QA).

## Phase Progress

| Phase | Scope | Status | Measured Numbers So Far |
|---|---|---|---|
| **Pre-Registration (`PREREG.md`)** | Lock exact prompts, models, GRPO equations, Holm–Bonferroni tests on `origin/main` before rollouts | `DONE` | Locked at `76d280c` (`0` rollouts executed prior to push); pre-Part-B2 `AMENDMENT_01` (`0/480` Lean demo overlap) locked at `11d8610` (`0` Part B2 rollouts executed prior to push) |
| **Part A (`RLVRSupportAndSpotCheck.lean`)** | Pure core-Lean `v4.36.0` module #13 + `Lean.collectAxioms` + `20`-mutant audit + `Fraction` grid + `0/480` Lean demo-overlap check | `DONE` (`H31-1 SUPPORTED`) | `22/22` public theorems verified (`0` `sorry`, `0` `native_decide`, zero Mathlib, standard axioms only); `20/20` (`100%`) counterexample-certified false mutants killed in `21.32s`; `0/1,203` `Fraction` violations (`203` grid + `1,000` random groups); `0/480` Lean definitional prompt-demo overlaps |
| **Part B1 (`Regime E` Zero-Hint Support Census)** | `Qwen3-14B` + `Qwen3-32B-AWQ` (`432` rollouts, `0/480` demo overlap) on held-out `val+test` (`n = 24`) | `DONE` (`H31-2 SUPPORTED`) | `Qwen/Qwen3-14B`: `pass@1 C = 0/24`, `sampled P = C = Gap = 0/192`; `Qwen/Qwen3-32B-AWQ`: `pass@1 P = C = 1/24 (Gap = 0/24)`, `sampled P = C = Gap = 0/192`; pooled `sample_gap = 0/384 = 0.00% <= 2.0%` (`0` timeouts) |
| **Part B2 (`Regime M` 3-Seed × 2-Scale On-Policy GRPO)** | `5` arms + `Base` (`12,096` live rollouts across `Qwen3-14B` & `Qwen3-32B-AWQ`) | `IN PROGRESS` | `qwen3-14b` seed `20261229` live held-out `val+test`: `ArmA_P_only` (`0` $C$-queries) `P=47.9%, C=6.2%, Gap=41.7%` (`unaudited_gap=54.7%`); `ArmB_Full_C_gated` (`81` $C$-queries) `P=25.0%, C=17.7%, Gap=7.3%`; `ArmC_Uniform_SpotCheck_gamma2` (`25` $C$-queries, `-69.1%` $C$-cost) `P=26.0%, C=12.5%, Gap=13.5%` (`unaudited_gap=15.6%`); Arms D–E and remaining 5 `(model, seed)` runs executing |

**TLDR-end:** [potential-based-guarantees-for-ai: Experiment 31 Part A & Part B1 complete, Part B2 live] Verified `H31-1 SUPPORTED` (`22/22` Lean `v4.36.0` theorems, `20/20` mutants killed, `0/480` demo overlaps) and `H31-2 SUPPORTED` (`0/384` zero-hint sampled weakenings across `Qwen3-14B` and `Qwen3-32B-AWQ`); Part B2 (`12,096` live rollouts) is running cleanly (`qwen3-14b` seed `20261229` Arms A/B/C complete).
