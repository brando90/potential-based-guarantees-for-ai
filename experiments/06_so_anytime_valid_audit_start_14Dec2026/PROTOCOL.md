# Pre-Registered Protocol: 06_so_anytime_valid_audit_start_14Dec2026

**Doc link:** <https://github.com/brando90/potential-based-guarantees-for-ai/blob/main/experiments/06_so_anytime_valid_audit_start_14Dec2026/PROTOCOL.md>

**Date locked:** 12-14-2026 10:19 PST (committed prior to measured runs)

## 1. Research Question

On frozen TTJ28 and VB200 bootstrap fleets, does a Waudby-Smith & Ramdas hedged/variance-adaptive betting Confidence Sequence auditor maintain empirical type-I error <= 0.05 under continuous monitoring while using >= 2x fewer queries than fixed q=91 on clean fleets in <= 4 batches?

## 2. Hypotheses

H1: Regression reproduces sublinear-scalable-oversight Exp 02 one-strike q=91 false-reject and miss rates. H2: Betting CS (with and without replacement) keeps type-I <= 0.05 under optional stopping and cuts clean-fleet expected queries by >= 2x vs. q=91 within <= 4 batches.

## 3. Metrics, Uncertainty, and Seed

Empirical type-I error (certifying eps* >= eps_tol, target <= 0.05), power, expected queries E[q], batches/rounds, time-uniform CS coverage. Resampling: 10,000 seeded bootstrap fleets per cell (seed=20261214) across eps* in {0, 0.01, 0.05, 0.1, 0.3}.

## 4. Data and Splits

Frozen TTJ28 and VB200 outcomes referenced by /Users/brandomiranda/sublinear-scalable-oversight/experiments/02_empirical_dt_real_judges_and_lean_v2_start_14Dec2026/results/input_provenance.json (read in-place).

## 5. Decision Rules

SUPPORTED iff betting CS type-I <= 0.05 (+ MC margin) under continuous monitoring AND clean-fleet E[q] <= 91/2 in <= 4 batches; report every failing arm.

## 6. Budget and Hygiene

- Compute: Local Mac CPU / Apple MPS / core Lean 4.36.0 (`$0.00` billed API spend).
- Public-repo rule: No private `vb-priv` / `veribench-6857-private-receipts` data or raw course PDFs committed.
