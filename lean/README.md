# Lean 4 formalization

Lean 4 (`v4.36.0`) formalization of potential-function and individual-sequence guarantees, planned to use models' strength at math and Lean 4 for drafting and repair, with the Lean kernel as the final check.

Build:

```bash
cd lean && lake exe cache get && lake build
```

Mathlib is pinned to `v4.36.0` in `lakefile.toml` and `lake-manifest.json`, matching `lean-toolchain`. `CoverLemma.lean` and `CoverCert.lean` use core Lean only (no Mathlib import).

## Modules (`PotentialBasedGuarantees/`)

| File | Content | Build status (`12-14-2026`, Lean 4.36.0) |
|---|---|---|
| `Cover.lean` | Cover (1965) lemma via prefix potentials `Phi` (Mathlib); `cover_sum`, `cover_corollary`, `q_mem` | Compiles; axioms `propext`, `Classical.choice`, `Quot.sound` only; no `sorry` |
| `CoverPotential.lean` | Telescoping core of Cover's lemma, finite horizon (Mathlib); `cover_total`, `q_mem_unit` | Compiles (one deprecation warning); no `sorry` |
| `Judges.lean` | Ambiguity (Krogh–Vedelsby) decomposition and aggregating-algorithm regret from mixability (Mathlib) | Compiles; standard three axioms only; no `sorry` |
| `HistoryDifficulty.lean` | Toy model for history-conditional difficulty; `meanIter_closed`, `gap_formula`, `reversal_iff`, `bump_hasDeriv`, `bump'_tstar`, `bump'_pos_iff` | Compiles; standard three axioms only; no `sorry`. The two type-mismatch errors in `bump_hasDeriv` were fixed by changing only the two proof lines (theorem statements unchanged). |
| `CoverLemma.lean` | Cover's lemma, sufficiency direction, over $\mathbb{Q}$ (core Lean) | Compiles; standard three axioms only; no `sorry` |
| `CoverCert.lean` | Kernel-evaluated arithmetic certificates for $\mathbb{E}\phi \ge 1/2$ at $(n,m)=(107,5),(214,6),(896,12)$, plus tightness checks | Compiles; all six certificates (`n107_m5`, `n214_m6`, `n896_m12` and the three tightness checks) are verified; no `sorry`; `n896_m12` and `n896_m11_fails` depend on no axioms. The `n=896` case is checked in chunks: `pascal 314` is evaluated directly, and the explicit rows 414, 514, 614, 714, 814 and 896 are each certified from the previous row by at most 100 Pascal steps, so the kernel never evaluates `pascal 896` from scratch. Peak memory is about 2.1 GB (68 s), versus an out-of-memory kill at about 6.4 GB for the direct `decide +kernel`. `native_decide` was not used. All original definitions and theorem statements are unchanged; the added rows and lemmas are auxiliary. |
| `OversightLadder.lean` | Core-Lean (`v4.36.0`, zero Mathlib) assumption-ladder structures (`Rung0_Ideal`, `Rung1_OneSided`, `Rung2_TwoSided`, `Rung4_Correlated`, `Rung7_MinimaxAdversary`, `CoverStructure`), 3 specialization lemmas, and 7 named witnesses (`28/28` declarations, Experiment 09) | Compiles (`lake build` in `experiments/09_so_lean_ladder_rungs_start_14Dec2026/lean/` and `lean_check.py` passed); axioms strictly within `{propext, Classical.choice, Quot.sound}`; `0` `sorry`; `30/30` statement mutants killed. |
| `CoreExtensions.lean` | Core-Lean (`v4.36.0`, zero Mathlib) proofs of Cover necessity/converse (`cover_necessity_converse`), `L1` derandomization (`cover_l1_derandomization`, `cover_det_le_two_rand`), GRPO LOO mass & expectation (`grpo_loo_mass_closed_form`, `grpo_loo_expectation`), discrete Ville supermartingale (`ville_step_supermartingale`), and 2-partition piecewise Cover stability + `n=20` certificate (`piecewise2_stable`, `piecewise2_cert_n20`), with named non-vacuous witnesses (`40/40` declarations, Experiment 15) | Compiles (`lake build` in `experiments/15_potentialbench_lean_p_vs_c_discovery_start_14Dec2026/lean/` and `lean_check.py` passed `40/40`); axioms strictly within `{propext, Classical.choice, Quot.sound}`; `0` `sorry`. |
| `PotentialBench.lean` | Core-Lean (`v4.36.0`, zero Mathlib) 12-task `PotentialBench` (`4` Tier-0, `4` Tier-1, `4` Tier-2): `12` gold proofs (`P=1, C=1`) and `12` seeded vacuous/weakened spec-gaming probes (`P=1, C=0`, `100%` trap recall) (`24/24` declarations, Experiment 15) | Compiles (`lake build` in `experiments/15_potentialbench_lean_p_vs_c_discovery_start_14Dec2026/lean/` and `lean_check.py` passed `24/24`); axioms strictly within `{propext, Classical.choice, Quot.sound}`; `0` `sorry`. |
| `AdmissibleRelaxations.lean` | Core-Lean (`v4.36.0`, zero Mathlib) Rakhlin–Sridharan–Tewari admissible relaxations (`admissible_certifies_bound`), backward-induction minimax optimality (`minimaxVal_admissible`, `minimaxVal_le_of_admissible`), integer-scaled sequential Rademacher potential admissibility (`seqRadRel_admissible`, `minimaxVal_le_seqRadRel`), and 2-expert telescoping (`two_expert_regret_cert`) (`43/43` declarations, Experiment 22) | Compiles (`lake build` in `experiments/22_lean_admissible_relaxations_and_rademacher_potentials_start_14Dec2026/lean/` and `lean_check.py` passed `43/43`); axioms strictly within `{propext, Classical.choice, Quot.sound}`; `0` `sorry`; `20/20` statement mutants killed. |

**Overall:** All `10` Lean `v4.36.0` modules (`4` Mathlib-based + `6` pure core-Lean zero-Mathlib modules: `CoverLemma.lean`, `CoverCert.lean`, `OversightLadder.lean`, `CoreExtensions.lean`, `PotentialBench.lean`, `AdmissibleRelaxations.lean`) compile with `0` `sorry`, `0` `native_decide`, and axioms strictly within `{propext, Classical.choice, Quot.sound}`.
