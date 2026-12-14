# Protocol: Experiment 22 — Core-Lean Formalization of Admissible Relaxations, Minimax Optimality, and Sequential Rademacher Potentials

**Date:** `12-14-2026` (pre-registered before measured runs)
**Owner:** Brando Miranda (`personal-google-agy`, `\$0.00` billed API spend, pure core Lean `v4.36.0`, zero Mathlib)

## 1. Research Question
Completing Pillar 3 of `README.md` §"Lean 4 formalization": can we machine-verify the general finite-horizon **Admissible Relaxation** framework (Rakhlin, Sridharan, & Tewari 2010/2012), exact **Backward-Induction Minimax Optimality**, **Sequential Rademacher Potential Admissibility**, and finite-horizon potential telescoping in 100% pure core Lean `v4.36.0` (zero Mathlib, zero `sorry`, standard axioms only), with `100%` statement-mutant kill rate and numerical verification across `1,000` finite prediction trees?

## 2. Formalization & Audit Targets (`lean/PotentialBasedGuarantees/AdmissibleRelaxations.lean`)
- **Zero-Mathlib Lake project:** `experiments/22_.../lean/` pinned to `leanprover/lean4:v4.36.0`, syncing byte-identically with `lean/PotentialBasedGuarantees/AdmissibleRelaxations.lean`.
- **Core theorems (all with named non-vacuous `witness_*` theorems):**
  1. `admissible_certifies_bound`: Any admissible relaxation `Rel` constructively induces an online strategy whose cumulative expected cost on every individual sequence is bounded by `Rel 0 []`.
  2. `minimaxVal_admissible` & `minimaxVal_le_of_admissible`: Backward-induction minimax value is admissible and pointwise minimal (`minimaxVal <= Rel`) over all admissible relaxations.
  3. `seqRademacherRel_admissible`: Exact integer-scaled finite-tree Sequential Rademacher relaxation satisfies the one-step admissibility inequality via symmetrization and finite-max subadditivity.
  4. `potential_telescoping_bound` & `two_expert_regret_cert`: Finite-horizon potential telescoping bound for expert aggregation.
- **Audit & Verification:**
  - `lean_check.py` passes `100%` of declarations (`0` `sorry`, axioms $\subseteq \{\text{propext}, \text{Classical.choice}, \text{Quot.sound}\}$).
  - `20`-mutant statement-mutation harness kills `20/20` (`100%`) weakened/corrupted mutants.
  - Seeded Python cross-check (`seed = 20261214`, `1,000` random finite trees) verifies `minimaxVal <= seqRademacherRel` and `0` bound violations.

## 3. Pre-Registered Hypotheses & Decision Rules
- **H1 (Kernel-verified core theorems):** `>= 24` declarations in `AdmissibleRelaxations.lean` compile under `lake build` and pass `lean_check.py` with `0` `sorry` and standard axioms only.
- **H2 (Mutation kill & numerical cross-check):** `20/20` (`100%`) statement mutants killed and `0/1,000` bound violations in Python tree replay.
