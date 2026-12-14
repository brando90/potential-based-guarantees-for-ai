# Pre-Registered Protocol: 05_vb_adaptive_analyst_synthetic_start_14Dec2026

**Doc link:** <https://github.com/brando90/potential-based-guarantees-for-ai/blob/main/experiments/05_vb_adaptive_analyst_synthetic_start_14Dec2026/PROTOCOL.md>

**Date locked:** 12-14-2026 10:19 PST (committed prior to measured runs)

## 1. Research Question

At private-holdout sizes n in {107, 214}, after how many adaptive queries k does a boosting or greedy coordinate-flipping analyst push leaderboard error above 0.10, and do rounded or Ladder interfaces delay crossing by >= 3x?

## 2. Hypotheses

H1: Raw-score error crosses 0.10 at k within a factor 3 of n. H2: At least one defended interface (rounded alpha in {0.01, 0.05}, Ladder eta in {0.05, 0.1, 0.2}, rank-only, hard cap) delays crossing 0.10 by >= 3x.

## 3. Metrics, Uncertainty, and Seed

Leaderboard error max_t |min_{i<=t} R(f_i) - R_t| (range [0, 1], lower better), attacker true-risk gain, break-point query count k_0.10, comparison vs. Blum-Hardt Thm 3.1 bound. Resampling: 200 seeded trials per cell (seed=20261214).

## 4. Data and Splits

Purely synthetic: Beta(2, 5) (~28.6% mean solve rate) and Beta(2, 2) (50.0% mean solve rate); zero private data.

## 5. Decision Rules

SUPPORTED iff raw-score k_0.10 is within [n/3, 3n] AND >= 1 defended interface delays k_0.10 by >= 3x; else NOT_SUPPORTED.

## 6. Budget and Hygiene

- Compute: Local Mac CPU / Apple MPS / core Lean 4.36.0 (`$0.00` billed API spend).
- Public-repo rule: No private `vb-priv` / `veribench-6857-private-receipts` data or raw course PDFs committed.
