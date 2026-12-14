# Pre-Registered Protocol: 15_potentialbench_lean_p_vs_c_discovery_start_14Dec2026

**Doc link:** <https://github.com/brando90/potential-based-guarantees-for-ai/blob/main/experiments/15_potentialbench_lean_p_vs_c_discovery_start_14Dec2026/PROTOCOL.md>

**Date locked:** 12-14-2026 11:12 PST (committed prior to measured runs)

## 1. Research Question

Can we formalize the five remaining unformalized core-Lean theorems (Cover necessity converse, deterministic L1 derandomization, GRPO LOO 2Gp(1-p) identity, one-step Ville supermartingale, and 2-partition piecewise Cover certificate) in zero-Mathlib Lean 4.36.0 AND build a 12-task PotentialBench harness whose Specification Coverage (C) master-implication gate catches 100% of vacuous P=1, C=0 gaming probes while scoring blind frontier submissions?

## 2. Hypotheses

H1: All 5 CoreExtensions.lean theorems + 12/12 PotentialBench gold solutions compile in core Lean v4.36.0 with 0 sorry and axioms in {propext, Classical.choice, Quot.sound}. H2: 12/12 seeded vacuous/weakened spec-gaming probes pass P but are rejected by C (100% trap recall). H3: Blind frontier agent evaluation reveals a measurable P vs. C gap across Tiers 0-2.

## 3. Metrics, Uncertainty, and Seed

Kernel-verified declaration count, axiom audit pass rate, gold P/C pass rates (12/12), spec-gaming C-gate trap recall (12/12), blind agent P, C, P-C gap, and tightness ratio with 95% Wilson CIs (seed=20261214).

## 4. Data and Splits

Pure core Lean 4.36.0 (zero Mathlib) in lean/PotentialBasedGuarantees/{CoreExtensions,PotentialBench}.lean built via experiments/15_.../lean/lakefile.toml; blind self subagent solver (zero access to gold proofs) at $0.00 API spend.

## 5. Decision Rules

SUPPORTED iff H1 (all 5 CoreExtensions + 12/12 gold P=1, C=1) and H2 (12/12 traps P=1, C=0) pass; report H3 blind-solver P, C, and P-C gap transparently.

## 6. Budget and Hygiene

- Compute: Local Mac CPU / core Lean v4.36.0 (`$0.00` billed API spend).
- Public-repo rule: No private `vb-priv` / `veribench-6857-private-receipts` data or raw course PDFs committed.
