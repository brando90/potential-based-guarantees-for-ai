# Pre-Registered Protocol: 08_vb_sequential_ranking_replay_start_14Dec2026

**Doc link:** <https://github.com/brando90/potential-based-guarantees-for-ai/blob/main/experiments/08_vb_sequential_ranking_replay_start_14Dec2026/PROTOCOL.md>

**Date locked:** 12-14-2026 10:19 PST (committed prior to measured runs)

## 1. Research Question

On public VeriBench per-task pass matrices, can sequential betting CS, cost-aware successive halving, or discordance-targeted sampling certify the top-1 agent at delta=0.05 with >= 2x fewer tasks/cost than full evaluation and empirical miss rate <= 0.05?

## 2. Hypotheses

H1: At least one sequential procedure reduces tasks/cost by >= 2x vs. full evaluation with empirical miss rate <= 0.05 over 10,000 random task orderings. Secondary: Cover imbalance forecaster incurs 0 expected-loss bound violations on task-outcome streams.

## 3. Metrics, Uncertainty, and Seed

Mean tasks and cost to certify top-1 (lower better), empirical miss rate vs. full-benchmark winner (target <= 0.05), CS coverage of full-benchmark mean, minimum resolvable gap. Resampling: 10,000 random permutations (seed=20261214).

## 4. Data and Splits

Public VeriBench matrices only (/Users/brandomiranda/veribench/experiments/176_... and 200_...) read in-place; strictly NO veribench-6857-private-receipts or vb-priv-bmg.

## 5. Decision Rules

SUPPORTED iff cost reduction >= 2x at empirical miss rate <= 0.05; otherwise report the exact minimum resolvable gap as NOT_SUPPORTED.

## 6. Budget and Hygiene

- Compute: Local Mac CPU / Apple MPS / core Lean 4.36.0 (`$0.00` billed API spend).
- Public-repo rule: No private `vb-priv` / `veribench-6857-private-receipts` data or raw course PDFs committed.
