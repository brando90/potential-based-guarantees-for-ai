# Pre-Registered Protocol: 12_certjudge_cint10_online_proper_transfer_and_label_efficiency_start_14Dec2026

**Doc link:** <https://github.com/brando90/potential-based-guarantees-for-ai/blob/main/experiments/12_certjudge_cint10_online_proper_transfer_and_label_efficiency_start_14Dec2026/PROTOCOL.md>

**Date locked:** 12-14-2026 10:19 PST (committed prior to measured runs)

## 1. Research Question

Does online nRPS aggregation over judge x affine-recalibrator experts prevent static calibration-selection failure under rubric/domain shift and adversarial ordering, and does label-efficient nRPS selection outperform correlation selection on downstream Lean property violations?

## 2. Hypotheses

H1: Online judge x recalibrator EWA (eta=1/2) incurs 0 violations of 2 ln(NG) and beats or matches static calibration selection (TI_var / min-cal nRPS / max-Spearman) under rubric shift and adversarial ordering. H2: At m in {10, 25, 50, 100, 200} queried labels, nRPS selection achieves lower held-out nRPS and lower CINT10 Lean violation loss (V_weak, V_bug, V_overc) than Pearson/Spearman selection.

## 3. Metrics, Uncertainty, and Seed

Normalized RPS (range [0, 1], lower better), CE, TVD, Pearson, Spearman, Kendall, MAE, mean bias, cumulative regret vs. 2 ln(NG), downstream Lean violation rates. Task-clustered bootstrap (2,000 draws, seed=20261214), Holm correction.

## 4. Data and Splits

Frozen local panels in ~/cert-judge/experiments/ and ~/correlation-is-not-trust/experiments/10_prospective_zero_exposure_multi_property_and_order_invariance/results/ read in-place.

## 5. Decision Rules

Evaluate H1 and H2 separately with 95% task-clustered bootstrap intervals; report SUPPORTED / NOT_SUPPORTED / NOT_ESTABLISHED honestly.

## 6. Budget and Hygiene

- Compute: Local Mac CPU / Apple MPS / core Lean 4.36.0 (`$0.00` billed API spend).
- Public-repo rule: No private `vb-priv` / `veribench-6857-private-receipts` data or raw course PDFs committed.
