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
| `HistoryDifficulty.lean` | Toy model for history-conditional difficulty; `meanIter_closed`, `gap_formula`, `reversal_iff`, `bump_hasDeriv`, `bump'_tstar`, `bump'_pos_iff` | **Does not compile**: two type-mismatch errors in `bump_hasDeriv` (lines 60 and 62). The other theorems in the file are checked. Needs a fix by its author; committed unchanged. |
| `CoverLemma.lean` | Cover's lemma, sufficiency direction, over $\mathbb{Q}$ (core Lean) | Compiles; standard three axioms only; no `sorry` |
| `CoverCert.lean` | Kernel-evaluated arithmetic certificates for $\mathbb{E}\phi \ge 1/2$ at $(n,m)=(107,5),(214,6),(896,12)$, plus tightness checks | **Not fully verified here**: the `n=107` and `n=214` certificates compile on their own, but the full file (and the `n=896` certificate alone) was killed by the out-of-memory killer on this machine (about 6.4 GB peak RSS). |

**Overall:** `lake build` does not currently succeed, because of the `HistoryDifficulty.lean` errors and the `CoverCert.lean` memory failure. No `sorry` appears in any file.
