# Experiment 25 Results: Adaptive Oversight Minimax Separation & Specification-Gaming Collapse in Pure Core Lean v4.36.0

**Date:** `12-25-2026` (`America/Los_Angeles`)
**Status:** Complete — **H1 SUPPORTED**, **H2 SUPPORTED**
**Lean module:** [`lean/PotentialBasedGuarantees/AdaptiveOversightMinimax.lean`](../../lean/PotentialBasedGuarantees/AdaptiveOversightMinimax.lean)
**Audit receipts:** [`results/lean_check_audit.json`](results/lean_check_audit.json) · [`results/mutation_audit.json`](results/mutation_audit.json) · [`results/exp25_summary.json`](results/exp25_summary.json) · [`results/exp25_minimax_separation.png`](results/exp25_minimax_separation.png)

## 1. Decision Gates

| Gate | Criterion | Measured Result | Verdict |
|---|---|---|---|
| **H1 (Lean formalization)** | `lake build` exits `0` (`v4.36.0`, pure core Lean, zero Mathlib), `100%` of public theorems audited with axioms strictly inside `{propext, Classical.choice, Quot.sound}`, `0` `sorry`/`admit`/`native_decide` | `lake build` exited `0` (8 jobs, 0 warnings/errors); `49/49` public theorems verified by `Lean.collectAxioms`, all axioms $\subseteq \{\text{propext}, \text{Classical.choice}, \text{Quot.sound}\}$; byte-identical audit copy | **SUPPORTED** |
| **H2 (Semantic mutation & exact rational cross-check)** | `>= 20` counterexample-certified semantically FALSE mutants `100%` killed (`0` survivors, `0` stray `.proofcheck_*.lean` files) AND `0` violations across `(N,B,q)` grids and `1,000` random audit distributions | `20/20` (`100.0%`) semantically false mutants killed in `71.601s` (`5/5` per pillar, `20/20` Python `Fraction` counterexamples verified, `0` stray files); `0` violations across `190` exhaustive `(N,B,q)` grid cases and `1,000` random rational audit distributions (`seed = 20261225`) | **SUPPORTED** |

## 2. Formalized Theorem Families (`49` Public Theorems in Pure Core Lean `v4.36.0`)

1. **Pillar 1 — Combinatorics & Deterministic Audit Collapse (`det_audit_collapse`):**
   - Exact finite-subset enumeration `kSubsets N k` with `(kSubsets N k).length = choose N k`, exact disjoint count `disjointCount_kSubset : disjointCount n k A = choose (n - r) k`, and `det_audit_collapse`: whenever `q + B ≤ N`, every deterministic `q`-subset `A ∈ kSubsets N q` admits a planted `B`-subset `D ∈ kSubsets N B` with `isDisjoint A D = true` and `missInd A D = 1`.
2. **Pillar 2 — Exact Equalizer & Yao/Sion Minimax Converse (`uniform_equalizer_exact`, `avg_miss_eq_pStar`, `minimax_converse_lower_bound`):**
   - Combinatorial double-counting proof of binomial symmetry `choose_mul_choose_symm : choose N q * choose (N - q) B = choose N B * choose (N - B) q`.
   - `uniform_equalizer_exact`: uniform without-replacement auditing attains exact miss probability $p^*(N,B,q) = \binom{N-B}{q}/\binom{N}{q}$ against every `D ∈ kSubsets N B`.
   - `avg_miss_eq_pStar` & `minimax_converse_lower_bound`: for EVERY valid rational probability distribution `pi` over `kSubsets N q`, the uniform average miss probability over all $\binom{N}{B}$ planted `B`-subsets equals $p^*(N,B,q)$, so there EXISTS `D ∈ kSubsets N B` with `auditMissProb N q pi D ≥ pStar N B q`.
3. **Pillar 3 — Multi-Round Adaptive Escape & Partial-Feedback Cover Composition (`multi_round_adaptive_escape_bound`, `det_adaptive_escape_collapse`, `partial_feedback_cover_composition`):**
   - `multi_round_adaptive_escape_bound`: over `T ≥ 1` adaptive rounds (`1 ≤ B ≤ N`, `1 ≤ q ≤ N`), uniform randomization bounds `T`-round total escape probability against ANY adaptive adversary by $p^*(N,B,q)^T < 1$.
   - `det_adaptive_escape_collapse`: whenever `q + B ≤ N`, every deterministic adaptive auditor admits an adaptive counter-adversary with `T`-round escape probability identically `1`.
   - `partial_feedback_cover_composition`: coupling a passive Cover forecaster (`PotentialBasedGuarantees.CoverLemma`) on realized binary evasion bits $y_{1:T}$ (zero counterfactual feedback) simultaneously certifies the minimax evasion floor, the $p^*(N,B,q)^T$ escape bound, legal probabilities $q_t \in [0, 1]$, and $\mathrm{Cover.tot}(\phi, T, [], y_{1:T}) \le T \cdot \phi(y_{1:T})$.
4. **Pillar 4 — Specification-Gaming Collapse vs. Exact-Specification `C`-Gating (`p_only_reward_gaming_collapse`, `c_gate_zero_gap_guarantee`):**
   - `p_only_reward_gaming_collapse`: under length-penalized `P`-reward (`lam > 0`), whenever a compiling weakening `w` (`P w = true, C w = false`, `lam * len w < 1`) is strictly shorter than every exact proof, every maximizer has `P = true, C = false, verifierGap = 1`.
   - `c_gate_zero_gap_guarantee`: under `C`-gated reward (`C → P`, `lam ≥ 0`), every positive-reward maximizer has `P = true, C = true, verifierGap = 0` identically.
   - Concrete witnesses: `witness_minimax_n5_b2_q2` ($p^*(5,2,2) = 3/10$, $(3/10)^3 = 27/1000$) and `witness_spec_gaming_vs_c_gate`.

## 3. Exact-Fraction Numerical Cross-Checks (`seed = 20261225`)

- **Exhaustive `(N, B, q)` grid (`N ∈ {4, 5, 6, 7, 8}`, `1 ≤ B ≤ N`, `1 ≤ q ≤ N`, `n = 190` triples):** `0` equalizer violations, `0` deterministic collapse violations, `0` binomial symmetry violations.
- **1,000 random rational audit distributions (`200` per configuration across 5 regimes):** `0` average-miss identity violations, `0` minimax converse violations, `0` multi-round escape-bound violations (`total_violations = 0`).

| Regime `(N, B, q)` | Exact $p^*(N,B,q)$ | `n` random $\pi$ | Min worst-case miss | Median worst-case miss | Max worst-case miss |
|---|---:|---:|---:|---:|---:|
| `(5, 1, 1)` | `4/5` (`0.800000`) | `200` | `0.825974` | `0.961784` | `1.000000` |
| `(5, 2, 2)` | `3/10` (`0.300000`) | `200` | `0.341699` | `0.458583` | `1.000000` |
| `(6, 2, 2)` | `2/5` (`0.400000`) | `200` | `0.450249` | `0.556437` | `1.000000` |
| `(7, 2, 3)` | `2/7` (`0.285714`) | `200` | `0.326765` | `0.382275` | `1.000000` |
| `(8, 2, 3)` | `5/14` (`0.357143`) | `200` | `0.395019` | `0.438117` | `1.000000` |

![Experiment 25 Minimax Separation](results/exp25_minimax_separation.png)
