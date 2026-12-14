# Experiment 13: Adversarial Red-Team Spec-Defect Planting Game vs. Minimax Equalizer, Exp3, and Cover Audit Allocators

**Status: DONE (SUPPORTED, 12-14-2026 10:40 PST)** on personal-google-agy (Antigravity) — see [results.md](results.md) and [logs/tests.txt](logs/tests.txt) (`7/7` pytest passed, `$0.00` API spend).

**Project:** Sublinear Scalable Oversight (Adversarial Rung L7 + Cover Allocation).

## Hypothesis

Under policy-aware and online-adaptive planting of B in {1, 3, 10} defects across N=255 specifications using empirical CINT10 per-class judge sensitivities (BUG/WEAK/OVERC/VAC), deterministic judge-top-q auditing collapses toward 100% miss rate, whereas uniform without-replacement equalizer auditing, gamma-mixed Exp3, and Cover random-playout defect prediction preserve or beat the exact minimax hypergeometric detection floor 1 - C(N-B, q)/C(N, q).

## Data

Empirical per-class judge sensitivities and false-positive rates from ~/sublinear-scalable-oversight/experiments/02_empirical_dt_real_judges_and_lean_v2_start_14Dec2026/results/empirical_dt_results.json and ~/correlation-is-not-trust/experiments/10_prospective_zero_exposure_multi_property_and_order_invariance/results/ (zero paid API calls).

## Success criterion

SUPPORTED if deterministic judge-top-q miss rate exceeds 0.90 under policy-aware planting while uniform equalizer matches C(N-B, q)/C(N, q) within 95% Monte Carlo CI and gamma-mixed Exp3 / Cover allocators maintain cumulative regret <= theoretical bound and miss rate <= equalizer + CI across all adversary types.

## Budget

CPU only, `$0.00` billed API spend.
