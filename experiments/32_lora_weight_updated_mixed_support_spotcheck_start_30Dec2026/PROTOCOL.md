# Frozen Protocol: Experiment 32 (`Weight-Updated LoRA Dr.GRPO under Mixed-Support Regime M + 1/3-Budget Spot-Check`)

**Locked:** `12-30-2026` (`America/Los_Angeles`)
**Canonical Pre-Registration (ICML 2027 Scientific Rigor 12):** See [`PREREG.md`](PREREG.md) for verbatim prompts, model (`deepseek-ai/DeepSeek-Prover-V2-7B`), LoRA/QLoRA settings, decoding, unscaled `Dr.GRPO` updates, Holm–Bonferroni plan (`m = 3`), and ready-to-paste anonymous OSF/AsPredicted text.

## Summary of Frozen Gates

1. **H32-1 (Base mixed-support gap characterization):** Held-out `val+test` (`n = 24`) Base `sample_gap >= 0.02`. If this fails, H32-2 and H32-3 are `NOT_ESTABLISHED`.
2. **H32-2 (Arm A vs Arm C gap):** Arm A `sample_gap` $>$ Arm C `sample_gap`; bootstrap 95% CI of `(gap_A - gap_C)` excludes `0`; Holm `p_Holm < 0.05` (`m = 3`).
3. **H32-3 (Arm C vs Arm A exact coverage):** Arm C `sample_C` $>$ Arm A `sample_C`; bootstrap 95% CI of `(C_C - C_A)` excludes `0`; Holm `p_Holm < 0.05` (`m = 3`).
4. **H32-4 (Arm B vs Base exact coverage):** Arm B `sample_C` $>$ Base `sample_C`; bootstrap 95% CI of `(C_B - C_Base)` excludes `0`; Holm `p_Holm < 0.05` (`m = 3`).

Train `n = 36` only. Held-out `val+test` `n = 24` sealed until harvest. Single seed `20261230`. `$0.00` spend.
