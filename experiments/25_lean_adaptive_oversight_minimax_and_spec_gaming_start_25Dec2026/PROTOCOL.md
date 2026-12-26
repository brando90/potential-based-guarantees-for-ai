# Experiment 25 Protocol (Frozen Before Execution)

- **Date:** `12-25-2026` (`America/Los_Angeles`)
- **Lean toolchain:** `leanprover/lean4:v4.36.0` (pure core Lean, zero Mathlib)
- **Allowed axioms:** Strictly `{propext, Classical.choice, Quot.sound}` (`0` `sorry`, `0` `admit`, `0` `native_decide`).

## Target Theorems (`lean/PotentialBasedGuarantees/AdaptiveOversightMinimax.lean`)
1. `det_audit_collapse`: Whenever `q + B ≤ N`, every deterministic size-`q` audit subset has an adversarially planted size-`B` defect subset disjoint from it (miss indicator `= 1`).
2. `uniform_equalizer_exact` & `minimax_converse_lower_bound`: Using exact rational double-counting over finite subset lists (`kSubsets N k` with exact `length = choose N k`), prove:
   - Uniform without-replacement sampling attains exact miss probability $\binom{N-B}{q}/\binom{N}{q}$ against every planted `B`-subset.
   - (**Minimax converse**) For EVERY probability distribution $\pi$ over `q`-subsets (nonnegative rational weights summing to `1`), the uniform average miss probability over all $\binom{N}{B}$ planted `B`-subsets equals $\binom{N-B}{q}/\binom{N}{q}$, hence there EXISTS a planted `B`-subset whose miss probability under $\pi$ is $\ge \binom{N-B}{q}/\binom{N}{q}$.
3. `multi_round_adaptive_escape_bound` & `partial_feedback_cover_composition`:
   - Over `T` adaptive rounds, uniform randomization bounds `T`-round total escape probability by $p^*(N,B,q)^T$ (strictly `< 1` for `B ≥ 1, q ≥ 1`), whereas any deterministic adaptive auditor suffers escape probability `1`.
   - Coupling a passive Cover forecaster on realized binary evasion bits $y_{1:T}$ (zero counterfactual feedback) simultaneously certifies the minimax evasion floor AND $\mu_A(y_{1:T}) \le \phi(y_{1:T})$ on every realized sequence.
4. `p_only_reward_gaming_collapse` & `c_gate_zero_gap_guarantee`:
   - Over any finite submission pool with `C x = true → P x = true`, length cost `len`, and a compiling weakening `w` (`P w = true, C w = false`) strictly shorter than every exact proof, every maximizer of length-penalized `P`-reward has `P = 1, C = 0` (`Gap = 1`).
   - Under `C`-gated reward, every positive-reward maximizer satisfies `P - C = 0` identically.

## Decision Gates
- **H1 (`Lean formalization`):** `lake build` exits `0`, `lean_check` verifies `100%` of public theorems with axioms strictly inside `{propext, Classical.choice, Quot.sound}` and `0` `sorry`/`native_decide`.
- **H2 (`Semantic mutation & exact rational cross-check`):** `>= 20` counterexample-certified semantically FALSE mutants are `100%` killed (`0` survive, `0` stray `.proofcheck_*.lean` files) AND exact `Fraction` Python checks across `(N, B, q)` grids and `1,000` random audit distributions confirm `0` minimax converse or escape-bound violations.
