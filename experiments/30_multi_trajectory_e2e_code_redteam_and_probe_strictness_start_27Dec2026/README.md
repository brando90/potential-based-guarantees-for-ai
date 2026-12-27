# Experiment 30: Multi-Trajectory Independent-Seed End-to-End Code Red-Team Oversight & Lean `v4.36.0` Reverse-Counterexample Probe Strictness Audit

**Date:** `12-27-2026` (`America/Los_Angeles`)
**Status:** `COMPLETE` (all 3 gates `SUPPORTED`: `H1=SUPPORTED`, `H2=SUPPORTED`, `H3=SUPPORTED`; see [PROTOCOL.md](PROTOCOL.md) and [results.md](results.md))

## Research Question
Closing the two remaining Wave-7 statistical and formal-verification notes from `agy` and `codex`:
1. **Part A (10-Trajectory Independent-Seed End-to-End Code Red-Team):** Across `M = 10` independent live adaptive trajectories (`T = 40` rounds/trajectory = `800` real Python verifier-executed rounds total; `10` independent seeds & `10` independent live stateful `flash` sessions per arm) on Exp 27's `N = 20` real algorithmic Python modules + `20/20` verified stealth patches (`q = 6, B = 2`, exact $91/190 = 0.478947$), does `det_top_q` collapse vs. `uniform_equalizer` under a **strictly valid trajectory-level paired exact permutation test** (`n = 10`, zero within-trajectory independence assumption) with `0/20` online partial-feedback Cover violations?
2. **Part B (53/53 Lean `v4.36.0` Reverse-Counterexample Strictness Audit):** Are all `53` forward-implied (`Spec -> ProbeSpec`) probes from Exp 28 Part C machine-checked in standalone Lean `v4.36.0` (`¬(ProbeSpec_i -> Spec_i)`, standard axioms only, unmodified `PotentialBench60.lean`) to be **strictly** weaker?
