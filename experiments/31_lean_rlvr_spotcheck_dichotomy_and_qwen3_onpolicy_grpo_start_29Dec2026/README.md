# Experiment 31: Pure Core-Lean `v4.36.0` RLVR Support Dichotomy & Spot-Check Equalizer + Multi-Scale `Qwen3-14B`/`32B` On-Policy Contextual GRPO on `PotentialBench-60`

**Date:** `12-29-2026` (`America/Los_Angeles`)
**Status:** `COMPLETE` (`H31-1` & `H31-2 SUPPORTED`; strict conjunctive `(Gap AND C)` `m = 4` Holm–Bonferroni `H31-3..H31-5 NOT_SUPPORTED` despite strong `Gap`-deterrence $p_{\mathrm{raw}} = 2.29 \times 10^{-5}, 6.10 \times 10^{-5}, 0.00198$; pre-registered in [`PREREG.md`](PREREG.md) and [`PROTOCOL.md`](PROTOCOL.md) prior to execution; full verified results in [`results.md`](results.md))

**How this experiment tests the project goal:** Directly tests whether individual-sequence minimax equalizers and potential-calibrated audit penalties ($\gamma^\star = (N-q)/q$) bridge adaptive $q$-of-$N$ oversight and on-policy RLVR specification gaming, both via pure core-Lean `v4.36.0` theorem module #13 ([`../../lean/PotentialBasedGuarantees/RLVRSupportAndSpotCheck.lean`](../../lean/PotentialBasedGuarantees/RLVRSupportAndSpotCheck.lean), `22/22` public theorems, `20/20` counterexample-certified false mutants killed, `0/480` Lean prompt-demo overlaps) and via `12,528` live `Qwen/Qwen3-14B` and `Qwen/Qwen3-32B-AWQ` zero-overlap rollouts (`432` zero-hint support census + `12,096` 3-seed $\times$ 2-scale 21-parameter contextual prompt-strategy `Dr.GRPO` rollouts with `0` transformer weight updates) on frozen `PotentialBench-60` (`$0.00` spend on `mercury1` `vLLM` + local pinned `Lean 4.36.0`).

## Layout
- [`PREREG.md`](PREREG.md): Full ICML 2027 Scientific Rigor 12 pre-registration (`76d280c` + pre-Part-B2 `AMENDMENT_01` `11d8610`), exact prompts, models, decoding, tests, `m = 4` Holm–Bonferroni correction, anonymous OSF/AsPredicted deposit text, and ICML 2027 form answer.
- [`PROTOCOL.md`](PROTOCOL.md): Summary of frozen gates `H31-1` through `H31-5`.
- [`CKPT_exp31_wave2_12-29-2026.md`](CKPT_exp31_wave2_12-29-2026.md): Execution checkpoint and hardware audit.
- [`results.md`](results.md): Canonical verified results ledger.
- [`scripts/exp31_part_a_lean_verify.py`](scripts/exp31_part_a_lean_verify.py) & [`scripts/exp31_part_b_live_qwen3_grpo.py`](scripts/exp31_part_b_live_qwen3_grpo.py): Reproducible verification and live rollout/GRPO scripts.
- [`tests/test_exp31.py`](tests/test_exp31.py): Deterministic `4/4` `pytest` verification suite.