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

**Overall:** `lake build` succeeds (Lean 4.36.0, Mathlib v4.36.0). No `sorry` and no `native_decide` appear in any file.
