# Pre-Registered Protocol: 04_rl_formal_verification_env_bandit_replay_start_14Dec2026

**Doc link:** <https://github.com/brando90/potential-based-guarantees-for-ai/blob/main/experiments/04_rl_formal_verification_env_bandit_replay_start_14Dec2026/PROTOCOL.md>

**Date locked:** 12-14-2026 10:19 PST (committed prior to measured runs)

## 1. Research Question

Can an offline bandit over (development repository x mode) arms in Anarres' Vero formal-verification repeated measurement achieve >= 1.5x uniform mixed-specification-group yield at budget 16 while maintaining >= 80% split-half best-arm stability?

## 2. Hypotheses

H1: Regression reproduces 1,653/2,776 strict passes and 289 mixed groups. H2: Exp3.S, discounted UCB, or IGW achieves >= 1.5x uniform yield at budget 16 with 95% bootstrap CI excluding 1.0. H3: Best-arm identity is stable in >= 80% of 50/50 split halves. Secondary: Cover per-sequence mistake rate never exceeds phi(y).

## 3. Metrics, Uncertainty, and Seed

Mixed-group yield per attempt (higher better), cumulative regret vs. best fixed arm (lower better), budget share on signal-bearing repos, split-half best-arm agreement rate (range [0, 1]), Cover expected mistake rate vs. phi(y). Resampling: 2,000 seeded replays (seed=20261214).

## 4. Data and Splits

Public Anarres Vero data (/Users/brandomiranda/anarres/data/formal-verification/vero/) read in-place; 50/50 random split halves of attempts for stability; oblivious replay bias documented explicitly.

## 5. Decision Rules

SUPPORTED iff yield ratio >= 1.5 with 95% CI > 1.0 at budget 16 AND split-half stability >= 0.80; otherwise report fragility as NOT_SUPPORTED / NOT_ESTABLISHED.

## 6. Budget and Hygiene

- Compute: Local Mac CPU / Apple MPS / core Lean 4.36.0 (`$0.00` billed API spend).
- Public-repo rule: No private `vb-priv` / `veribench-6857-private-receipts` data or raw course PDFs committed.
