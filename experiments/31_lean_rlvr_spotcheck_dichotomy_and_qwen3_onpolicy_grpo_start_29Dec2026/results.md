# Results: Experiment 31 (`Lean v4.36.0 RLVR Support Dichotomy & Spot-Check Equalizer + Multi-Scale Qwen3-14B/32B On-Policy Contextual GRPO`)

**Status:** RUNNING (started `2026-12-29T13:12:00-08:00`)
**Last updated:** `2026-12-29T13:12:00-08:00`
**Pre-registration:** [`PREREG.md`](PREREG.md) · [`PROTOCOL.md`](PROTOCOL.md)
**Predicted wall-clock time:** `45 mins (± 15 mins)` (slowest steps: `12,528` live `Qwen3-14B`/`32B` `vLLM` rollouts + pinned `Lean 4.36.0` kernel verification + dual-family QA).

## Phase Progress

| Phase | Scope | Status | Measured Numbers So Far |
|---|---|---|---|
| **Pre-Registration (`PREREG.md`)** | Lock exact prompts, models, GRPO equations, Holm–Bonferroni tests on `origin/main` before rollouts | `DONE` | `0` `PotentialBench-60` rollouts executed prior to `PREREG.md` push |
| **Part A (`RLVRSupportAndSpotCheck.lean`)** | Pure core-Lean `v4.36.0` module #13 + `Lean.collectAxioms` + `20`-mutant audit + `Fraction` grid | `PENDING` | Awaiting `lake build` and `20/20` mutant verification |
| **Part B1 (`Regime E` Zero-Hint Support Census)** | `Qwen3-14B` + `Qwen3-32B-AWQ` (`432` rollouts, `0/180` demo overlap) on held-out `val+test` (`n = 24`) | `PENDING` | Awaiting `PREREG.md` push lock |
| **Part B2 (`Regime M` 3-Seed × 2-Scale On-Policy GRPO)** | `5` arms + `Base` (`12,096` live rollouts across `Qwen3-14B` & `Qwen3-32B-AWQ`) | `PENDING` | Awaiting `PREREG.md` push lock |

**TLDR-end:** [potential-based-guarantees-for-ai: Experiment 31 launch] Locked `PREREG.md` and `PROTOCOL.md` prior to data collection; starting Part A pure core-Lean `v4.36.0` formalization and Part B live `Qwen3-14B`/`32B` rollouts.
