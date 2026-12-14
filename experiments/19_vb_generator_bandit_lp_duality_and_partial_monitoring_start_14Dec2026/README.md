# Experiment 19: VeriBench-Infinity Generator-Bandit LP Duality and Exact Rational Partial-Monitoring Observability Audit

**Status: RUNNING since 12-14-2026 11:12 PST** on personal-google-agy (Antigravity).

**Project:** VeriBench / VeriBench-Infinity.

## Hypothesis

H1 (Generator Bandit & LP Duality): Exp3 or IGW/SquareCB achieves >= 1.5x uniform admitted-hard-task yield (95% CI > 1.0) over 2,000 replays (T=200), while exact LP duality certifies minimax value v* and flags dead zero-yield mutation arms. H2 (Partial Monitoring & IPW Bracket): Exact rational rank audit classifies tests-only as unobservable (Theta(T)) and randomized spot-checking as globally observable (Theta(T^(2/3))), and disagreement-weighted IPW betting CS maintains >= 95% coverage of the VB255 Exp 200 true hack-rate bracket with tighter width than uniform auditing.

## Data

Empirical fault-escape counts from paper_latex_and_notes/memos/veribench.md (§1.2, §7) and public ~/veribench/experiments/200_vb255_master_contract_entailment_start_09Dec2026/results/ (strictly zero vb-priv data).

## Success criterion

Evaluate H1 and H2 independently; report SUPPORTED / NOT_SUPPORTED / NOT_ESTABLISHED transparently.

## Budget

Local Mac CPU / core Lean v4.36.0, `$0.00` billed API spend.
