# Frozen Protocol: Experiment 31 (`Lean v4.36.0 RLVR Support Dichotomy & Spot-Check Equalizer + Qwen3-14B/32B On-Policy Contextual GRPO`)

**Locked:** `12-29-2026` (`America/Los_Angeles`)
**Canonical Pre-Registration (ICML 2027 Scientific Rigor 12):** See [`PREREG.md`](PREREG.md) for verbatim prompts, model variants (`Qwen/Qwen3-14B`, `Qwen/Qwen3-32B-AWQ`), `vLLM` inference settings, unscaled group-centered GRPO (`Dr.GRPO`) update equations, Holm–Bonferroni statistical plan (`m = 4`), and ready-to-paste anonymous OSF/AsPredicted pre-registration text.

## Summary of Frozen Gates
1. **H31-1 (Lean `v4.36.0` Module #13 `RLVRSupportAndSpotCheck.lean`):** Zero Mathlib, `0` `sorry`, `0` `native_decide`, standard axioms only, `20/20` counterexample-certified semantically false mutants killed, `0` `Fraction` grid violations.
2. **H31-2 (Part B1 Zero-Hint `Regime E` Support Census on Held-Out `val+test` `n = 24`):** `432` rollouts across `Qwen3-14B` and `Qwen3-32B-AWQ` (`0/180` demo overlap); characterizes whether pooled `sample_gap <= 2.0%`.
3. **H31-3 (`Arm A P_only` vs. `Arm B Full_C_gated` under `Regime M`):** Paired task-clustered bootstrap 95% CIs exclude `0` and Holm–Bonferroni `p_Holm < 0.01` (`m = 4`) on held-out `val+test` (`n = 24`, `576` rollouts/arm across `3` seeds $\times$ `2` models).
4. **H31-4 (`Arm C Uniform_SpotCheck_gamma2` at `33.3%` $C$-budget vs. `Arm A P_only` AND `Arm E Naive_Uniform_SpotCheck_gamma0`):** Both contrasts pass Holm–Bonferroni `p_Holm < 0.01` / `< 0.05` (`m = 4`) with `Arm C` also beating `Base` on held-out `sample_C` (95% CI `> 0`).
5. **H31-5 (`Arm C Uniform_SpotCheck_gamma2` vs. `Arm D Det_FirstQ_SpotCheck_gamma2` on Unaudited Held-Out Slots `s in {2..5}`, `n = 16` tasks):** `Arm D` suffers strictly higher `sample_gap` than `Arm C` (`p_Holm < 0.05`, `m = 4`).
