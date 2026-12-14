# Experiment 17: Best-of-n Goodhart Pressure, Reference-Anchoring Pool Defense, and Cost-Aware SquareCB Judge Routing

**Status: RUNNING since 12-14-2026 11:12 PST** on personal-google-agy (Antigravity).

**Project:** Mixture of Judges / Judge Reference Anchoring.

## Hypothesis

H1 (Goodhart & Anchoring): Deterministic best single judge incurs the largest Goodhart gap as n grows; EWA and randomized judge-per-round reduce Goodhart gap and decay weight on contaminated anchored judges when off-reference slices enter the loss. H2 (SquareCB Routing): Cross-fitted oracle routing headroom G_route is smaller than SquareCB estimation error at T <= 250, so a cheap fixed judge dominates the cost-aware Pareto front.

## Data

In-place read-only ~/judge-reference-anchoring/experiments/04_vb_fsc_human_rated_frontier_anchoring_start_29Nov2026/, ~/correlation-is-not-trust/experiments/10_.../results/, and ~/cert-judge/experiments/ (CJ84).

## Success criterion

Evaluate H1 and H2 separately with task-clustered 95% CIs and Holm correction; retain any NOT_SUPPORTED / NOT_ESTABLISHED outcomes prominently.

## Budget

Local Mac CPU / core Lean v4.36.0, `$0.00` billed API spend.
