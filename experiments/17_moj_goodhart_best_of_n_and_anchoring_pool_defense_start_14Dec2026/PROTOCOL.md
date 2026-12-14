# Pre-Registered Protocol: 17_moj_goodhart_best_of_n_and_anchoring_pool_defense_start_14Dec2026

**Doc link:** <https://github.com/brando90/potential-based-guarantees-for-ai/blob/main/experiments/17_moj_goodhart_best_of_n_and_anchoring_pool_defense_start_14Dec2026/PROTOCOL.md>

**Date locked:** 12-14-2026 11:12 PST (committed prior to measured runs)

## 1. Research Question

Under best-of-n (n in {1, 2, 4, 8, 16}) optimization pressure on frozen VeriBench FSC + reference-anchoring panels, do EWA pools and randomized judge selection reduce the Goodhart gap relative to a deterministic single judge, and does cross-fitted routing headroom G_route fall below SquareCB estimation error at T <= 250?

## 2. Hypotheses

H1 (Goodhart & Anchoring): Deterministic best single judge incurs the largest Goodhart gap as n grows; EWA and randomized judge-per-round reduce Goodhart gap and decay weight on contaminated anchored judges when off-reference slices enter the loss. H2 (SquareCB Routing): Cross-fitted oracle routing headroom G_route is smaller than SquareCB estimation error at T <= 250, so a cheap fixed judge dominates the cost-aware Pareto front.

## 3. Metrics, Uncertainty, and Seed

Goodhart gap (selected judge score - gold/human score, lower better), off-reference anchoring penalty AG on PeerTwin/PeerSwap/WrongGold, EWA weight on anchored copies, cross-fitted G_route, SquareCB cost-penalized nRPS (-nRPS - lambda*cost) with 95% task-clustered bootstrap CIs (2,000 draws, seed=20261214).

## 4. Data and Splits

In-place read-only ~/judge-reference-anchoring/experiments/04_vb_fsc_human_rated_frontier_anchoring_start_29Nov2026/, ~/correlation-is-not-trust/experiments/10_.../results/, and ~/cert-judge/experiments/ (CJ84).

## 5. Decision Rules

Evaluate H1 and H2 separately with task-clustered 95% CIs and Holm correction; retain any NOT_SUPPORTED / NOT_ESTABLISHED outcomes prominently.

## 6. Budget and Hygiene

- Compute: Local Mac CPU / core Lean v4.36.0 (`$0.00` billed API spend).
- Public-repo rule: No private `vb-priv` / `veribench-6857-private-receipts` data or raw course PDFs committed.
