# Pre-Registered Protocol: 07_moj_regret_and_ambiguity_start_14Dec2026

**Doc link:** <https://github.com/brando90/potential-based-guarantees-for-ai/blob/main/experiments/07_moj_regret_and_ambiguity_start_14Dec2026/PROTOCOL.md>

**Date locked:** 12-14-2026 10:19 PST (committed prior to measured runs)

## 1. Research Question

On cached LLM-judge forecast panels, is exponential-weights cumulative regret strictly below 2 ln N with per-item gap >= 1e-2 at T <= 250, and does label-free diversity minus spread (D - S) accurately predict realized nRPS mixing gain?

## 2. Hypotheses

E1: EWA (eta in {1/2, sqrt(8 ln N / T)}) has Reg_T^J < 2 ln N on all panels under random and adversarial orders, while worst-case/observed per-item gap at T <= 250 >= 1e-2. E2: Spearman(D - S, realized mixing gain) >= 0.7 with 95% clustered bootstrap CI excluding 0.3, and sign-rule accuracy >= 80%.

## 3. Metrics, Uncertainty, and Seed

Normalized RPS (range [0, 1], lower better), cumulative regret Reg_T^J vs. 2 ln N, T_eps, Spearman(D - S, gain), sign-rule accuracy, labels m needed to estimate S to +-0.002. Problem-clustered bootstrap (2,000 draws, seed=20261214), Holm correction, SESOI=0.005 nRPS.

## 4. Data and Splits

Cached judge forecast panels in ~/cert-judge/experiments/, ~/trustworthy-theorem-judges/experiments/, and ~/Putnam2024-Evals/ read in-place (R_v1 test split explicitly labeled diagnostic only).

## 5. Decision Rules

Evaluate E1 and E2 gates independently; report SUPPORTED / NOT_SUPPORTED / NOT_ESTABLISHED per panel.

## 6. Budget and Hygiene

- Compute: Local Mac CPU / Apple MPS / core Lean 4.36.0 (`$0.00` billed API spend).
- Public-repo rule: No private `vb-priv` / `veribench-6857-private-receipts` data or raw course PDFs committed.
