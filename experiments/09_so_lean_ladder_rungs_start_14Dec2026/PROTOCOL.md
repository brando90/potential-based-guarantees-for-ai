# Pre-Registered Protocol: 09_so_lean_ladder_rungs_start_14Dec2026

**Doc link:** <https://github.com/brando90/potential-based-guarantees-for-ai/blob/main/experiments/09_so_lean_ladder_rungs_start_14Dec2026/PROTOCOL.md>

**Date locked:** 12-14-2026 10:19 PST (committed prior to measured runs)

## 1. Research Question

Can we formalize and kernel-verify rungs L0/L1/L2 (two-sided noisy judge), L4 (correlated judges K_eff), L7 (exact minimax audit equality), and Cover's lemma as typed core Lean 4.36.0 assumption structures with specialization lemmas and zero surviving statement mutations?

## 2. Hypotheses

H1: >= 2 new rungs compile in pure core Lean 4.36.0 (zero Mathlib) with 0 sorry, axioms strictly in {propext, Classical.choice, Quot.sound}, named satisfiability witnesses, and specialization lemmas Rung k => Rung (k-1). H2: 0 of >= 20 meaning-changing statement mutations (>= 5 per main theorem) survive.

## 3. Metrics, Uncertainty, and Seed

Kernel-accepted rungs, declaration count, axiom audit pass rate, mutant kill rate (target 100%), attempts per rung, wall-clock seconds, 5-statement natural-language-vs-formal fidelity table.

## 4. Data and Splits

Core Lean 4.36.0 library in ~/potential-based-guarantees-for-ai/lean/PotentialBasedGuarantees/OversightLadder.lean built via zero-Mathlib experiments/09_.../lean/lakefile.toml and audited via lean_check.py.

## 5. Decision Rules

SUPPORTED iff >= 2 new rungs pass lake build + lean_check.py with witnesses & specialization lemmas AND 0 statement mutants survive AND fidelity table is recorded.

## 6. Budget and Hygiene

- Compute: Local Mac CPU / Apple MPS / core Lean 4.36.0 (`$0.00` billed API spend).
- Public-repo rule: No private `vb-priv` / `veribench-6857-private-receipts` data or raw course PDFs committed.
