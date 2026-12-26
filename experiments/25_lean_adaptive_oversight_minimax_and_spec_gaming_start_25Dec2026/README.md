# Experiment 25: Adaptive Oversight Minimax Separation & Specification-Gaming Collapse in Core Lean v4.36.0

**Status:** Pre-registered (`12-25-2026`)
**Protocol:** [PROTOCOL.md](PROTOCOL.md)
**Lean module:** [`lean/PotentialBasedGuarantees/AdaptiveOversightMinimax.lean`](../../lean/PotentialBasedGuarantees/AdaptiveOversightMinimax.lean)

## Research Question
Can we machine-check in pure core Lean `v4.36.0` (zero Mathlib, zero `sorry`, standard axioms only) a unified minimax separation and verifier-gap theorem establishing:
1. Exact finite-population minimax optimality (both equalizer upper bound AND Yao/Sion minimax converse lower bound via exact rational double-counting) of uniform without-replacement $q$-of-$N$ subset auditing at $p^*(N,B,q) = \binom{N-B}{q}/\binom{N}{q}$ vs. $100\%$ deterministic collapse whenever $q + B \le N$;
2. Multi-round adaptive composition ($T$-round escape $\le p^*(N,B,q)^T$) and simultaneous partial-feedback Cover forecasting on realized binary evasion bits $y_{1:T}$; and
3. Formal specification-gaming collapse under length-penalized compilation-only ($P$) reward vs. identically zero gap ($P - C = 0$) under exact-specification ($C$) gating?
