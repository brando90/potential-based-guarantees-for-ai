# Pre-Registered Protocol: 13_redteam_spec_planting_vs_equalizer_and_cover_audit_start_14Dec2026

**Doc link:** <https://github.com/brando90/potential-based-guarantees-for-ai/blob/main/experiments/13_redteam_spec_planting_vs_equalizer_and_cover_audit_start_14Dec2026/PROTOCOL.md>

**Date locked:** 12-14-2026 10:19 PST (committed prior to measured runs)

## 1. Research Question

Against oblivious, policy-aware, and online-adaptive red-team spec-defect planters parameterized by empirical CINT10 judge sensitivities, do minimax equalizer, gamma-mixed Exp3, and Cover random-playout auditors preserve the exact minimax detection floor where deterministic top-q auditing collapses?

## 2. Hypotheses

H1: Deterministic judge-top-q miss rate exceeds 0.90 under policy-aware planting of B in {1, 3, 10} defects among N=255 specs. H2: Uniform without-replacement equalizer matches exact C(N-B, q)/C(N, q) within 95% MC CI across all adversaries. H3: gamma-mixed Exp3 and Cover random-playout maintain competitive detection and 0 Cover bound violations.

## 3. Metrics, Uncertainty, and Seed

Per-episode miss rate vs. exact C(N-B, q)/C(N, q) (lower better), cumulative defect recall over T=200 episodes, Exp3 regret vs. best fixed audit arm, Cover expected mistake fraction vs. phi(y). Resampling: 500 seeded outer runs (seed=20261214).

## 4. Data and Splits

Empirical per-class sensitivities/FPRs (BUG, WEAK, OVERC, VAC) from ~/sublinear-scalable-oversight/experiments/02_empirical_dt_real_judges_and_lean_v2_start_14Dec2026/results/empirical_dt_results.json read in-place.

## 5. Decision Rules

SUPPORTED iff H1, H2, and H3 all hold; report every adversary x (B, q) cell and any failing arm.

## 6. Budget and Hygiene

- Compute: Local Mac CPU / Apple MPS / core Lean 4.36.0 (`$0.00` billed API spend).
- Public-repo rule: No private `vb-priv` / `veribench-6857-private-receipts` data or raw course PDFs committed.
