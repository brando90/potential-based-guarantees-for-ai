# Experiment 15: Core-Lean Extensions and PotentialBench (12-Task P vs. C Potential Discovery Benchmark)

**Status: RUNNING since 12-14-2026 11:12 PST** on personal-google-agy (Antigravity).

**Project:** Post-Putnam-AXIOM / Lean 4 Formalization.

## Hypothesis

H1: All 5 CoreExtensions.lean theorems + 12/12 PotentialBench gold solutions compile in core Lean v4.36.0 with 0 sorry and axioms in {propext, Classical.choice, Quot.sound}. H2: 12/12 seeded vacuous/weakened spec-gaming probes pass P but are rejected by C (100% trap recall). H3: Blind frontier agent evaluation reveals a measurable P vs. C gap across Tiers 0-2.

## Data

Pure core Lean 4.36.0 (zero Mathlib) in lean/PotentialBasedGuarantees/{CoreExtensions,PotentialBench}.lean built via experiments/15_.../lean/lakefile.toml; blind self subagent solver (zero access to gold proofs) at $0.00 API spend.

## Success criterion

SUPPORTED iff H1 (all 5 CoreExtensions + 12/12 gold P=1, C=1) and H2 (12/12 traps P=1, C=0) pass; report H3 blind-solver P, C, and P-C gap transparently.

## Budget

Local Mac CPU / core Lean v4.36.0, `$0.00` billed API spend.
