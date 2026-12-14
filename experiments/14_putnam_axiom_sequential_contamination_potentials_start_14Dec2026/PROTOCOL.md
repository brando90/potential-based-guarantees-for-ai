# Pre-Registered Protocol: 14_putnam_axiom_sequential_contamination_potentials_start_14Dec2026

**Doc link:** <https://github.com/brando90/potential-based-guarantees-for-ai/blob/main/experiments/14_putnam_axiom_sequential_contamination_potentials_start_14Dec2026/PROTOCOL.md>

**Date locked:** 12-14-2026 10:19 PST (committed prior to measured runs)

## 1. Research Question

On frozen Putnam-AXIOM interleaved original-plus-variation sequences, does racing Cover potentials (phi_mem, phi_diff, phi_TFA, phi_imb) pass synthetic memorizer/shuffle controls, maintain 0 Cover guarantee violations, and measure excess memorization predictability without matching difficulty?

## 2. Hypotheses

H1 (Controls): Synthetic k%-memorizer yields strictly increasing Delta = mu(phi_diff) - mu(phi_mem) with k, and shuffled-pair control 95% CI contains 0. H2 (Guarantee): 0 violations of Cover's expected-loss bound across all models and permutations. H3 (Empirical): SFT trajectories show higher Delta than base models and Delta correlates with original-to-variation accuracy drop.

## 3. Metrics, Uncertainty, and Seed

Cover expected mistake fraction mu_A(y) vs. phi(y) (range [0, 1], lower better), deterministic L1 loss, excess predictability Delta = mu(phi_diff) - mu(phi_mem) with Azuma-Hoeffding and 2,000-draw paired-bootstrap 95% CIs (seed=20261214), Spearman correlation with orig-var drop.

## 4. Data and Splits

Frozen Putnam-AXIOM per-item CSVs in ~/putnam-axiom/experiments/01_sft_logic_contamination_and_tfa_original_vs_variations/expt_v1/results/ read in-place.

## 5. Decision Rules

Evaluate H1, H2, H3 independently; report SUPPORTED / NOT_SUPPORTED / NOT_ESTABLISHED per gate.

## 6. Budget and Hygiene

- Compute: Local Mac CPU / Apple MPS / core Lean 4.36.0 (`$0.00` billed API spend).
- Public-repo rule: No private `vb-priv` / `veribench-6857-private-receipts` data or raw course PDFs committed.
