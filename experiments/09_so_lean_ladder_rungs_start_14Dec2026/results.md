# Results: 09_so_lean_ladder_rungs_start_14Dec2026

**Date:** 12-14-2026 (completed 12-14-2026 10:28 PST)
**Status:** COMPLETED — **SUPPORTED**
**Protocol:** [`PROTOCOL.md`](PROTOCOL.md) (locked 12-14-2026 10:19 PST prior to measured runs)
**Lean source:** [`lean/PotentialBasedGuarantees/OversightLadder.lean`](../../lean/PotentialBasedGuarantees/OversightLadder.lean)
**Zero-Mathlib Lake project:** [`lean/lakefile.toml`](lean/lakefile.toml) (`leanprover/lean4:v4.36.0`, zero Mathlib)

## 1. Verdict Against Pre-Registered Decision Rule

**Verdict: SUPPORTED** (`Lean-checked` + `numerically checked`).

Pre-registered decision criterion (`PROTOCOL.md` §5):
> `SUPPORTED` iff >= 2 new rungs pass `lake build` + `lean_check.py` with witnesses & specialization lemmas AND 0 statement mutants survive AND fidelity table is recorded.

Observed outcome:
- **6 assumption structures formalized and kernel-verified** (4 new beyond Rungs L0/L1: `Rung2_TwoSided`, `Rung4_Correlated`, `Rung7_MinimaxAdversary`, `CoverStructure`, plus `Rung0_Ideal` and `Rung1_OneSided`).
- **28 / 28 declarations** (main theorems, 3 specialization lemmas, and 7 concrete named satisfiability witnesses) passed `lake build` (0 errors, 0 warnings) and `lean_check.py` (`outcome: "passed"`, `problems: []`, axioms strictly within `{propext, Classical.choice, Quot.sound}`, zero `sorry`, zero `admit`, zero `native_decide`, zero unnamed `example`).
- **30 / 30 semantically false, counterexample-certified statement mutants killed (100.0% kill rate, 0 survivors)** across 6 rungs (5 mutants per rung, seed `20261214`, `all_semantically_false_counterexample_backed = true`).
- **6 / 6 `pytest` checks passed** (source hygiene, build log, axiom audit JSON, mutation summary, programmatic counterexample verification for all 30/30 mutants, and 200 exact-rational `Fraction` numerical cross-checks).
- **5-statement natural-language-vs-formal fidelity table** recorded in §4 below.
- **Compute / budget:** Local Mac CPU (`$0.00` billed API spend).

## 2. Verification Summary & Timings

| Check | Command / Artifact | Result | Wall-Clock | Receipt |
|---|---|---|---|---|
| Kernel build (`lake build`) | `cd lean && lake build` (Lean `v4.36.0`, zero Mathlib) | 8/8 jobs succeeded, 0 errors, 0 warnings | 1.3s (`OversightLadder`) | [`logs/lake_build.txt`](logs/lake_build.txt) |
| Axiom & hygiene audit | `lean_check.py` on all 28 declarations | `outcome: "passed"`, 28/28 within `{propext, Classical.choice, Quot.sound}` | ~2.0s | [`logs/lean_check.txt`](logs/lean_check.txt) |
| Statement mutation suite | `scripts/run_mutations.py` (`seed=20261214`) | **30 / 30 KILLED (100.0%)**, 0 survivors, 30/30 counterexamples verified | 265.31s | [`logs/mutations.txt`](logs/mutations.txt), [`logs/mutations.json`](logs/mutations.json) |
| Python verification suite | `pytest -v tests/test_exp09.py` | **6 / 6 PASSED** (30 counterexample checks + 200 exact `Fraction` cross-checks) | <1s | [`logs/tests.txt`](logs/tests.txt) |

## 3. Rung-by-Rung Inventory, Attempts, and Specialization Chain

All 6 structures live in [`OversightLadder.lean`](../../lean/PotentialBasedGuarantees/OversightLadder.lean) (compiled as one module in 4 `lake build` iterations: Attempt 1 moved `import` above module docstring; Attempt 2 fixed 9 `Rat`/`Nat` cast & `grind` tactics across rungs; Attempt 3 fixed 1 `simp` rewrite in Rung 7 `filter_not_mem_length_ge`; Attempt 4 passed cleanly).

| Rung / Structure | Main Theorems (`Lean-checked`) | Named Witness (`Lean-checked`) | Specialization Lemma | Build Attempts to Green | Mutants Killed |
|---|---|---|---|---|---|
| `Rung0_Ideal` (L0) | `rung0_miss_bound`, `rung0_miss_bound_rat`, `rung0_one_sub_eps_eq` | `witness_rung0` (`N=10000, B=1000, m=10, t=7`) | Base rung | 2 | 5 / 5 |
| `Rung1_OneSided` (L1) | `rung1_miss_bound`, `rung1_miss_bound_rat`, `rung1_one_sub_seps_eq` | `witness_rung1` (`N=10000, B=1000, s/D=8/10, m=13, t=7`) | `rung1_specializes_to_rung0` (`s = D`) | 2 | 5 / 5 |
| `Rung2_TwoSided` (L2) | `rung2_midpoint_separation`, `rung2_chebyshev_uniform_bound`, `rung2_signal_gap_monotonicity` | `witness_rung2` (`N=10, B=2, D=100, s=85, alpha=5, q=50`) | `rung2_specializes_to_rung1` (`alpha = 0`) | 2 | 5 / 5 |
| `Rung4_Correlated` (L4) | `rung4_varFactor_ge_rho`, `rung4_kEff_ceiling`, `rung4_kEff_le_K` | `witness_rung4` (`K=3, rho=78/100`) | `rung4_specializes_to_independent` (`rho = 0`) | 2 | 5 / 5 |
| `Rung7_MinimaxAdversary` (L7) | `rung7_deterministic_evasion`, `rung7_equalizer_symmetry`, `rung7_without_replacement_le_iid` | `witness_rung7_evasion`, `witness_rung7_equalizer` (`N=10, B=3, q=4`) | Connects to L0 i.i.d. upper bound | 3 | 5 / 5 |
| `CoverStructure` (Cover 1965) | `cover_structure_guarantee`, `cover_structure_valid_prob` | `witness_cover` (`n=2, phi = 1/2`) | Wraps `Cover.cover` & `Cover.q_mem` | 2 | 5 / 5 |

## 4. Natural-Language-vs-Formal Fidelity Table (5 Sampled Theorems)

| # | Theorem (`OversightLadder.lean`) | Natural-Language Claim | Formal Lean 4 Statement Summary | Fidelity Assessment & Caveats |
|---|---|---|---|---|
| 1 | `rung2_chebyshev_uniform_bound` | Under a two-sided noisy judge with sensitivity $s/D$ and false-positive rate $\alpha/D < s/D$, the midpoint empirical-rate threshold auditor has both false-reject and false-accept probabilities at most $M^2 / (q (a_1 - a_0)^2)$, independent of $N$ once $B/N \ge \varepsilon$. | For `r : Rung2_TwoSided` (`halpha_lt_s : alpha < s`, `0 < B <= N`) and `0 < q`, `(q : Int) * (r.a1 - r.a0)^2 * binomSumInt ... ≤ r.denom^2 * r.denom^q` for both tail indicators `2*denom*k > q*(a0+a1)` and `2*denom*k <= q*(a0+a1)`. | **Faithful (Chebyshev, not Hoeffding).** Exact integer binomial expectation avoids floating-point/transcendental axioms; yields $O(1/(q \Delta^2))$ polynomial decay rather than exponential Hoeffding $\exp(-2 q \Delta^2)$. |
| 2 | `rung4_kEff_ceiling` | For an exchangeable ensemble of $K \ge 1$ judges with positive pairwise error correlation $\rho \in (0, 1]$, the effective independent judge count $K_{\mathrm{eff}} = K / (1 + (K - 1)\rho)$ is bounded above by $1/\rho$ for every $K$. | `∀ (r : Rung4_Correlated), 0 < r.rho → r.kEff ≤ 1 / r.rho` where `r.kEff = (r.K : Rat) / (1 + (r.K - 1) * r.rho)`. | **Exact match.** Assumes exchangeable pairwise correlation `rho` (uniform off-diagonal covariance); does not model heterogeneous block-correlated judge clusters. |
| 3 | `rung7_deterministic_evasion` | Against any deterministic auditor querying at most $q$ units out of $N$, an adversary with $B$ defects satisfying $q + B \le N$ can place all $B$ defects on distinct unqueried units, forcing a 100% miss rate. | `∀ (r : Rung7_MinimaxAdversary) (Q : List Nat), Q.length ≤ r.q → ∃ D, D.length = r.B ∧ D.Nodup ∧ (∀ x ∈ D, x < r.N) ∧ (∀ x ∈ D, x ∉ Q)`. | **Exact match.** Constructively exhibits `D` via filtering `List.range r.N`; proves deterministic protocols have minimax miss probability 1 whenever `q + B <= N`. |
| 4 | `rung7_equalizer_symmetry` & `rung7_without_replacement_le_iid` | Uniform without-replacement sampling of $q$ distinct units has exact miss probability $\binom{N-B}{q}/\binom{N}{q} = \binom{N-q}{B}/\binom{N}{B}$ independent of the adversary's chosen defect locations (equalizer), and is $\le (1 - B/N)^q$. | `fallingFact (r.N - r.B) r.q * fallingFact r.N r.B = fallingFact (r.N - r.q) r.B * fallingFact r.N r.q` and `fallingFact (r.N - r.B) r.q * r.N ^ r.q ≤ (r.N - r.B) ^ r.q * fallingFact r.N r.q`. | **Exact match (exact `Nat` counting).** Cross-multiplied falling factorials avoid division-by-zero corner cases and establish exact finite-sample without-replacement dominance over i.i.d. sampling. |
| 5 | `cover_structure_guarantee` | If a potential $\phi : \{0,1\}^n \to \mathbb{Q}$ is $1/n$-stable and has fair-coin expectation at least $1/2$, Cover's randomized forecaster makes expected mistakes at most $n \cdot \phi(y)$ on every individual sequence $y \in \{0,1\}^n$. | `∀ (c : CoverStructure) (ys : List Bool), ys.length = c.n → Cover.tot c.φ c.n [] ys ≤ (c.n : Rat) * c.φ ys`, with `cover_structure_valid_prob` proving `q ∈ [0, 1]`. | **Exact match.** Directly packages `Cover.Stable`, `Cover.Gk`, `Cover.cover`, and `Cover.q_mem` from `PotentialBasedGuarantees.CoverLemma` over `Rat`. |

## 5. Unresolved Rungs & Limitations

- **Rung L2 exponential tail (Hoeffding):** Formalized via exact finite-sample integer Chebyshev (`O(1 / (q * gap^2))`) to remain 100% pure core Lean 4.36.0 with zero Mathlib (`exp`/`Real` not in core Lean).
- **Unformalized intermediate rungs:** Rung L3 (non-stationary / drifting judge sensitivity across steps), Rung L5 (multi-round adaptive hierarchical auditing), and Rung L6 (partial/bandit feedback) were outside the pre-registered core set and remain open for future experiments.

## 6. QA Resolution (`M9`, 12-14-2026)

- **Semantically FALSE, counterexample-certified mutation suite (`M9`):** Replaced the two previously provable mutants (`M04`: weakening `1 ≤ m` to `0 ≤ m` in `rung0_miss_bound`, which remained implied by `0 < N ≤ m * B`; `M13`: dropping `0 < q` in `rung2_chebyshev_uniform_bound`, which reduced to `0 ≤ 0` at `q = 0`) with genuinely semantically FALSE tightened statements:
  - New `M04`: tighten `r.missProb (t * m) ≤ 1 / (2 ^ t : Rat)` to `1 / (2 ^ (t + 1) : Rat)` in `rung0_miss_bound_rat` (counterexample: `N=3, B=1, m=3, t=1`, where `missProb(3) = (2/3)^3 = 8/27 > 1/4`).
  - New `M13`: tighten `(q : Int) * (r.a1 - r.a0)^2 * binomSumInt ...` to `8 * (q : Int) * ...` in `rung2_chebyshev_uniform_bound` (counterexample: `N=1, B=1, D=3, s=3, alpha=1, q=1`, where `8 * 1 * 2^2 * 1 = 32 > 27 = 3^2 * 3^1`).
- Audited all 30/30 mutants with explicit finite counterexamples programmatically verified in exact `int`/`Fraction` arithmetic (`verify_all_counterexamples()` in `scripts/run_mutations.py`): **30 / 30 semantically false mutants killed, 0 survivors**.

**TLDR-end:** [potential-based-guarantees-for-ai: 09_so_lean_ladder_rungs_start_14Dec2026] SUPPORTED: 6 assumption structures (L0/L1/L2/L4/L7 + Cover), 3 specialization lemmas, and 7 witnesses (28/28 declarations) kernel-verified in pure core Lean 4.36.0 (zero Mathlib, axioms strictly core), 30/30 semantically false counterexample-certified statement mutants killed (0 survivors), 6/6 pytest passed, and 5-theorem fidelity table recorded at `$0.00` API spend.
