# Results: 22_lean_admissible_relaxations_and_rademacher_potentials_start_14Dec2026

**Date:** `12-14-2026` (As of `12-14-2026 11:46 PST`)
**Status:** COMPLETED — **SUPPORTED** (`H1 = SUPPORTED`, `H2 = SUPPORTED`)
**Protocol:** [PROTOCOL.md](PROTOCOL.md) (pre-registered prior to measured runs)
**Lean Source:** [AdmissibleRelaxations.lean](../../lean/PotentialBasedGuarantees/AdmissibleRelaxations.lean)
**Zero-Mathlib Lake Project:** [lean/lakefile.toml](lean/lakefile.toml) (`leanprover/lean4:v4.36.0`, zero Mathlib, zero external dependencies)
**Compute / Harness:** Local Mac CPU, Antigravity (`personal-google-agy`), `\$0.00` billed API spend, `seed = 20261214`.

---

## 1. Pre-Registered Gate Verdicts

| Gate | Pre-Registered Criterion ([PROTOCOL.md](PROTOCOL.md)) | Measured Result | Verdict |
|---|---|---|---|
| **H1 (Kernel-Verified Core Theorems)** | `>= 24` declarations in `AdmissibleRelaxations.lean` compile under `lake build` and pass `lean_check.py` with `0` `sorry` and axioms $\subseteq \{\text{propext}, \text{Classical.choice}, \text{Quot.sound}\}$ | **43 / 43** public theorem declarations compiled cleanly (`lake build`: `6/6` jobs, `0` errors, `0` warnings) and passed `lean_check.py` (`outcome = "passed"`, `exit_code = 0`, `problems = []`, union of axioms = `{Classical.choice, Quot.sound, propext}`) | **SUPPORTED** |
| **H2 (Mutation Kill & Numerical Cross-Check)** | `20/20` (`100%`) semantically false, counterexample-backed statement mutants killed and `0/1,000` bound violations in seeded Python tree replay (`seed = 20261214`) | **20 / 20** (`100.0%`, `0` survivors, `171.573s`) semantically false, counterexample-certified statement mutants killed across Pillars 1–4 (`all_semantically_false_counterexample_backed = true`); **0 / 1,000** bound violations across horizons `n ∈ {2, 3, 4, 5, 6}` (`200` trees/horizon); **7 / 7** `pytest` checks passed | **SUPPORTED** |

---

## 2. Lean 4.36.0 Formalization & Axiom Audit Receipts (`Lean-checked`)

- **Claim label:** **Lean-checked** (outcome: **passed**) + **numerically checked** (exact `fractions.Fraction` replay).
- **Receipts:** [results/lean_check_audit.json](results/lean_check_audit.json), [results/lean_check_audit.txt](results/lean_check_audit.txt), [lean/audit_copies/AdmissibleRelaxations.lean](lean/audit_copies/AdmissibleRelaxations.lean) (byte-identical to [AdmissibleRelaxations.lean](../../lean/PotentialBasedGuarantees/AdmissibleRelaxations.lean)).

| Pillar | Key Kernel-Verified Theorems (`AdmissibleRelaxations.lean`) | Named Non-Vacuous Witness | Mutants Killed |
|---|---|---|---:|
| **Pillar 1 — Master Admissible Relaxation** | `clamp01_mem`, `optQ_mem`, `admissible_strategy_valid`, `optQ_achieves_oneStepMinimax`, `oneStepMinimax_le_any_q`, `oneStepMinimaxVal_mono`, `admissible_step_invariant`, `admissible_certifies_bound` | `witness_admissible_constant_relaxation` (`n = 2`, `Rel t h = (2 - t) / 2`, certifies `cumLoss ≤ 1`) | 5 / 5 |
| **Pillar 2 — Backward-Induction Minimax Optimality** | `minimaxVal_terminal`, `minimaxVal_step`, `minimaxVal_admissible`, `minimaxRem_le_of_admissible`, `minimaxVal_le_of_admissible`, `minimaxVal_le_any_strategy_rem`, `minimaxVal_le_any_strategy`, `minimaxVal_certifies_bound` | `witness_minimax_optimality` (`n = 2`, exact `minimaxVal = 1 < 2`) | 5 / 5 |
| **Pillar 3 — Sequential Rademacher Potential Admissibility** | `listMaxInt_mem_le`, `listMaxInt_shift`, `listMaxInt_scale_two`, `listMaxInt_lipschitz`, `listMaxInt_add_le`, `seqRadTreeSum_shift`, `seqRadTreeSum_lipschitz`, `seqRadTreeSum_subadditive`, `seqRadTreeSum_step_eq`, `seqRadRel_terminal`, `seqRadRel_step_lipschitz`, `seqRadRel_admissible`, `minimaxVal_le_seqRadRel`, `seqRadRel_le_seqRadUpperRel`, `seqRadRel_certifies_regret`, `seqRadRel_two_const_n4` | `witness_seqRadRel_admissible` (`[constFalse, constTrue]`, `n = 4`, exact `seqRadRel = 3/4`, admissible, `minimaxVal ≤ seqRadRel`) | 5 / 5 |
| **Pillar 4 — Finite-Horizon Telescoping & 2-Expert Cert** | `potential_telescoping_rem`, `potential_telescoping_bound`, `two_expert_regret_cert` | `witness_telescoping_and_two_expert` (`[constFalse, constTrue]`, `n = 4`, alternating `[true, false, true, false]` certified within `3/4`, zero-drift `sumRangeFrom = 0`) | 5 / 5 |
| **Total** | **43 / 43 public theorems** (0 `sorry`, 0 `admit`, 0 `native_decide`, 0 unnamed `example`) | **4 / 4 pillars witnessed** | **20 / 20 (100.0%)** |

---

## 3. Exact-Fraction Python Cross-Check (`n = 1,000` Finite Prediction Trees)

- **Script & Receipt:** [scripts/exp22_verify_and_mutate.py](scripts/exp22_verify_and_mutate.py), [results/exp22_summary.json](results/exp22_summary.json), [results/mutation_audit.json](results/mutation_audit.json).
- **Data / Split:** `1,000` seeded random finite expert-prediction trees (`seed = 20261214`, `200` trees per horizon for `n ∈ {2, 3, 4, 5, 6}`, expert count $K \sim \mathrm{Unif}\{2, 3, 4, 5\}$).
- **Metrics:** Exact `Fraction` values (lower regret/relaxation is tighter; uncertainty: percentile bootstrap 95% CI with `2,000` draws resampled over trees within each horizon; difference order: `Massart - seqRadRel` and `seqRadUpperRel - seqRadRel`).
- **Violation Counts (`0 / 1,000` across all checks):**
  - `minimaxVal(0, []) > seqRadRel(0, [])`: **0 / 1,000**
  - `minimaxVal(t_mid, h) > seqRadRel(t_mid, h)`: **0 / 1,000**
  - `seqRadRel(t_mid, h) > seqRadUpperRel(t_mid, h)`: **0 / 1,000**
  - Realized worst-case adversarial regret `max_y (cumLoss - bestExpertLoss) > seqRadRel(0, [])`: **0 / 1,000**

| Horizon $n$ | Trees | Mean `minimaxVal` (= `seqRadRel`) | `seqRadRel` 95% Boot CI | Mean Realized Worst-Case Regret | Mean Massart $\sqrt{\frac{n \ln K}{2}}$ | Mean `Massart - seqRadRel` | Mean Midpoint Slack (`seqRadUpperRel - seqRadRel`) | Midpoint Slack 95% Boot CI |
|---:|---:|---:|---|---:|---:|---:|---:|---|
| 2 | 200 | `0.6138` | `[0.5825, 0.6412]` | `0.6138` | `1.0835` | `+0.4698` | `0.1613` | `[0.1375, 0.1850]` |
| 3 | 200 | `0.7412` | `[0.7056, 0.7731]` | `0.7412` | `1.3143` | `+0.5730` | `0.2200` | `[0.1938, 0.2450]` |
| 4 | 200 | `0.8644` | `[0.8275, 0.9028]` | `0.8644` | `1.5216` | `+0.6572` | `0.3181` | `[0.2919, 0.3441]` |
| 5 | 200 | `0.9875` | `[0.9520, 1.0219]` | `0.9875` | `1.7187` | `+0.7312` | `0.3350` | `[0.3086, 0.3617]` |
| 6 | 200 | `1.1112` | `[1.0726, 1.1485]` | `1.1112` | `1.8975` | `+0.7863` | `0.4282` | `[0.4045, 0.4523]` |

![Relaxation tightness and midpoint subadditivity slack](results/exp22_relaxation_tightness.png)

*Caption: Exact `Fraction` replay across `1,000` random finite prediction trees (`200` per horizon `n ∈ {2, 3, 4, 5, 6}`, `K ∈ {2..5}`, `seed = 20261214`, local Mac CPU). Panel A compares the exact backward-induction minimax value (`minimaxVal`), the Sequential Rademacher relaxation (`seqRadRel`), the realized worst-case adversarial regret over all $2^n$ sequences (all three coincide to exact rational equality on oblivious binary experts), and the looser Massart bound $\sqrt{(n \ln K)/2}$. Panel B shows the nonnegative subadditivity slack `seqRadUpperRel - seqRadRel` at midpoint $t = \lfloor n/2 \rfloor$ (`0 / 1,000` violations).*

---

## 4. Verification Suite

- `pytest -v tests/test_exp22.py`: **7 / 7 PASSED**, verifying Lean source hygiene, byte-identical audit copy, zero stray `.proofcheck_*.lean` files, `lean_check_audit.json`, `mutation_audit.json`, exact finite counterexamples for all 20/20 semantically false mutants, `exp22_summary.json`, plot existence, exact `3/4` 2-constant-expert witness agreement, and exhaustive 16-sequence 3-expert replay.

## QA Resolution (`M9`, 12-14-2026)
- **Semantically FALSE, counterexample-certified mutation suite (`M9`):** Replaced the two previously provable-by-equality mutants (`M12`: `seqRadRel ≤ minimaxVal`; `M19`: flipped `two_expert_regret_cert`) with genuinely semantically FALSE tightened statements (`M12`: `minimaxVal + 1 ≤ seqRadRel`, counterexample `experts=[constFalse, constTrue], n=4, t=0, h=[]` where `3/4 + 1 = 7/4 > 3/4`; `M19`: `cumLoss + 1 ≤ min + seqRadRel`, counterexample `n=4, ys=[true,false,true,false]` where `15/4 > 11/4`). Audited all 20/20 mutants with exact finite counterexamples programmatically verified in `verify_all_counterexamples()` (`20/20` semantically false mutants killed, `0` survivors).
