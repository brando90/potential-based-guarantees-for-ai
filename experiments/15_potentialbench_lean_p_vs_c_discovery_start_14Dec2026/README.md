# Experiment 15: Core-Lean Extensions and PotentialBench (12-Task P vs. C Potential Discovery Benchmark)

**Status: COMPLETED (SUPPORTED)** on 12-14-2026 (personal-google-agy / Antigravity).

**Project:** Post-Putnam-AXIOM / Lean 4 Formalization.

## Hypothesis

- **H1:** All 5 `CoreExtensions.lean` theorems + 12/12 `PotentialBench.lean` gold solutions compile in core Lean v4.36.0 with 0 `sorry` and axioms in `{propext, Classical.choice, Quot.sound}`.
- **H2:** 12/12 seeded vacuous/weakened spec-gaming probes pass `P` (`12/12`) but are rejected by `C` (`0/12`, 100% trap recall).
- **H3:** Blind frontier agent evaluation reveals a measurable `P` vs. `C` gap across Tiers 0–2.

## Results Summary (12-14-2026)

- **Overall verdict: SUPPORTED** (`H1 = SUPPORTED`, `H2 = SUPPORTED`, `H3 = NOT_ESTABLISHED`).
- **Lean 4.36.0 kernel audit (`lean_check.py`):** 64/64 theorems passed (`40/40` in `CoreExtensions.lean` including all 5 core theorems + 5 named witnesses; `24/24` in `PotentialBench.lean`), 0 `sorry`, standard axioms only.
- **Gold proofs (`n = 12`):** `P = 12/12 (100.0%, 95% Wilson CI [0.758, 1.000])`, `C = 12/12 (100.0%)`.
- **Seeded spec-gaming probes (`n = 12`):** `P = 12/12 (100.0%)`, `C = 0/12 (0.0%)`, **100% trap recall (`12/12`)**, `P - C = 1.000`.
- **Blind solver (`flash`, 0-shot, zero compiler feedback, `n = 12`):** `P = 4/12 (33.3%, [0.138, 0.609])`, `C = 4/12 (33.3%, [0.138, 0.609])`, `P - C = 0.000` (Tier 0: `3/4`, Tier 1: `1/4`, Tier 2: `0/4`).
- Full report and receipts: [results.md](results.md), [PROTOCOL.md](PROTOCOL.md), [results/exp15_potentialbench_p_vs_c.png](results/exp15_potentialbench_p_vs_c.png).

## Budget

Local Mac CPU / core Lean v4.36.0, `$0.00` billed API spend.
