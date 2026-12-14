# Pre-Registered Protocol: 10_dc_rise_and_fall_finer_grid_start_14Dec2026

**Doc link:** <https://github.com/brando90/potential-based-guarantees-for-ai/blob/main/experiments/10_dc_rise_and_fall_finer_grid_start_14Dec2026/PROTOCOL.md>

**Date locked:** 12-14-2026 10:19 PST (committed prior to measured runs)

## 1. Research Question

Under the Difficulty Confound Exp 06 carry-marginal-matched design logged every 100 updates up to 6,000 updates, does the alignment half-contrast A(t) exhibit an interior peak whose peak time decreases with width?

## 2. Hypotheses

Gate (a): A(t) has an interior peak for widths >= 64. Gate (b): peak time decreases with width (negative Spearman across widths). Gate (c): bits-scale lead stays positive and peaks earlier than accuracy-scale lead. Gate (d): crossover exposure q*(t) is within +-0.05 of 0.5 at peak and > 0.5 late at largest width.

## 3. Metrics, Uncertainty, and Seed

Test accuracy (%) and cross-entropy loss (bits/answer) every 100 updates (61 checkpoints) across exposures q in {0.1, 0.2, 0.5, 0.8, 0.9}, A(t), peak update t*, q*(t), with 8-seed bootstrap 95% CIs (seed=20261214).

## 4. Data and Splits

Exact Exp 06 compositional carry-marginal-matched 3-digit addition splits replicated inside experiments/10_... (never modifying ~/the-difficulty-confound); time width=32 first and run {32, 64, 128, 256, 384} or {32, 64, 128} per prompt runtime gate.

## 5. Decision Rules

SUPPORTED iff all four gates (a)-(d) hold; report each gate separately and retain any falsified gate prominently.

## 6. Budget and Hygiene

- Compute: Local Mac CPU / Apple MPS / core Lean 4.36.0 (`$0.00` billed API spend).
- Public-repo rule: No private `vb-priv` / `veribench-6857-private-receipts` data or raw course PDFs committed.
