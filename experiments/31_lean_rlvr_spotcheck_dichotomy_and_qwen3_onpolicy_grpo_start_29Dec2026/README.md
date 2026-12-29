# Experiment 31: Pure Core-Lean `v4.36.0` RLVR Support Dichotomy & Spot-Check Equalizer + Multi-Scale `Qwen3-14B`/`32B` On-Policy Contextual GRPO on `PotentialBench-60`

**Date:** `12-29-2026` (`America/Los_Angeles`)
**Status:** `RUNNING` (pre-registered in [`PREREG.md`](PREREG.md) and [`PROTOCOL.md`](PROTOCOL.md) prior to execution; live results in [`results.md`](results.md))

**How this experiment tests the project goal:** Directly tests whether individual-sequence minimax equalizers and potential-calibrated audit penalties ($\gamma = (N-q)/q$) bridge adaptive $q$-of-$N$ oversight and on-policy RLVR specification gaming, both via a pure core-Lean `v4.36.0` theorem module (`RLVRSupportAndSpotCheck.lean`) and via multi-seed, zero-overlap live `Qwen/Qwen3-14B` and `Qwen/Qwen3-32B-AWQ` on-policy contextual GRPO on frozen `PotentialBench-60`.

## Layout
- [`PREREG.md`](PREREG.md): Full ICML 2027 Scientific Rigor 12 pre-registration (exact prompts, models, decoding, tests, Holm–Bonferroni correction, anonymous OSF/AsPredicted deposit text, and ICML 2027 form answer).
- [`PROTOCOL.md`](PROTOCOL.md): Summary of frozen gates `H31-1` through `H31-5`.
- [`CKPT_exp31_wave2_12-29-2026.md`](CKPT_exp31_wave2_12-29-2026.md): Resumable execution checkpoint.
- [`results.md`](results.md): Live results ledger.
