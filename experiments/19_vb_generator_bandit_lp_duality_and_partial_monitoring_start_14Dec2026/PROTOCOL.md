# Pre-Registered Protocol: 19_vb_generator_bandit_lp_duality_and_partial_monitoring_start_14Dec2026

**Doc link:** <https://github.com/brando90/potential-based-guarantees-for-ai/blob/main/experiments/19_vb_generator_bandit_lp_duality_and_partial_monitoring_start_14Dec2026/PROTOCOL.md>

**Date locked:** 12-14-2026 11:12 PST (committed prior to measured runs)

## 1. Research Question

Calibrated to VeriBench-Infinity Exp 18/20/22/24 fault-escape rates, does a generator bandit beat uniform mutation sampling by >= 1.5x at matched budget relative to the exact LP minimax value v*, and does an exact rational Bartok et al. (2014) observability audit separate tests-only (Theta(T)) from randomized spot-check (Theta(T^(2/3))) and IPW betting-CS brackets on VB255?

## 2. Hypotheses

H1 (Generator Bandit & LP Duality): Exp3 or IGW/SquareCB achieves >= 1.5x uniform admitted-hard-task yield (95% CI > 1.0) over 2,000 replays (T=200), while exact LP duality certifies minimax value v* and flags dead zero-yield mutation arms. H2 (Partial Monitoring & IPW Bracket): Exact rational rank audit classifies tests-only as unobservable (Theta(T)) and randomized spot-checking as globally observable (Theta(T^(2/3))), and disagreement-weighted IPW betting CS maintains >= 95% coverage of the VB255 Exp 200 true hack-rate bracket with tighter width than uniform auditing.

## 3. Metrics, Uncertainty, and Seed

Admitted-hard yield ratio vs. uniform (95% CI), regret vs. oracle, exact LP minimax value v*, exact rational observability class (unobservable / global / local), IPW CS coverage (>= 0.95) and bracket width across 2,000 seeded runs (seed=20261214).

## 4. Data and Splits

Empirical fault-escape counts from paper_latex_and_notes/memos/veribench.md (§1.2, §7) and public ~/veribench/experiments/200_vb255_master_contract_entailment_start_09Dec2026/results/ (strictly zero vb-priv data).

## 5. Decision Rules

Evaluate H1 and H2 independently; report SUPPORTED / NOT_SUPPORTED / NOT_ESTABLISHED transparently.

## 6. Budget and Hygiene

- Compute: Local Mac CPU / core Lean v4.36.0 (`$0.00` billed API spend).
- Public-repo rule: No private `vb-priv` / `veribench-6857-private-receipts` data or raw course PDFs committed.
