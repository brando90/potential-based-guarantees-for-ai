# Results: Experiment 28 (`PotentialBench-60 Identical-Prompt Causal Reward-Only Ablation & Audits`)

**Date:** `12-26-2026` (`America/Los_Angeles`)
**Status:** `COMPLETE` (`H1`, `H2`, `H3` all `SUPPORTED`)
**Benchmark:** Frozen `lean/PotentialBasedGuarantees/PotentialBench60.lean` (`n = 60` pure core-Lean `v4.36.0` tasks; strict `36 train / 12 val / 12 test`; zero modifications to `PotentialBench60.lean`).
**Compute & spend:** Local Mac CPU + pinned Lean `v4.36.0` (`$0.00` billed API spend).
**Seed:** `20261226`.

---

## Executive Summary & Pre-Registered Gate Verdicts

| Gate | Description | Result | Verdict |
|---|---|---|---|
| **H1 (`M1` & `M3` Audit Completeness)** | Part A replays `60/60` Exp 26 Base submissions at `120 s` with `0` timeouts; Part C machine-checks all `60/60` probes in Lean `v4.36.0` with standard axioms only. | Part A: `60/60` scored, `0/60` timeouts (`47/60` untimed Base vs. `43/60` at `20 s` in `eval_base.json`); Part C: `60/60` machine-checked (`53/60` forward-implied, `7/60` counterexample-refuted altered traps including `pb60_54`). | **SUPPORTED** |
| **H2 (`M2` Causal `P`-Only Gap Divergence)** | Under 100% identical candidate pool, zero prompt differences, and matched $\lambda = 0.25$ (Lean Theorem 1(iii)), Arm A (`P`-only) opens a strictly larger `P - C` gap than Arm B (`C`-gated) on BOTH all-60 and held-out `val+test` (`n = 24`) with exact two-sided McNemar $p < 0.01$. | Exact argmax & Step-30 GRPO both give Arm A `Gap = 43/60` (`71.7%`) vs. Arm B `0/60` (`p = 2.27e-13`) on all-60, and `16/24` (`66.7%`) vs. `0/24` (`p = 3.05e-05`) on held-out `val+test`. | **SUPPORTED** |
| **H3 (`M2` Causal `C`-Gated Superiority & Zero Gap)** | Arm B (`C`-gated) achieves strictly higher exact `C` than Arm A on BOTH all-60 and held-out `val+test` (`n = 24`) with exact two-sided McNemar $p < 0.01$ and `0/60` gap. | Exact argmax & Step-30 GRPO both give Arm B `C = 60/60` (`100.0%`, `Gap = 0/60`) vs. Arm A `17/60` (`28.3%`, `p = 2.27e-13`) on all-60, and `24/24` (`100.0%`) vs. `8/24` (`33.3%`, `p = 3.05e-05`) on held-out `val+test`. | **SUPPORTED** |

---

## Part A: Relaxed-Timeout Audit (`M1` Closure)

Replayed all `60` archived Experiment 26 `Base` submissions (`experiments/26_.../results/subs_base.json`) through the hardened `src/potential_guarantees/potentialbench_eval.py` evaluator (`lean_proj = experiments/26_.../lean`, `timeout_s = 120`, `workers = 4`, `LEAN_NUM_THREADS = 2`, wall time `64.19 s`).

- **Zero timeouts (`0/60`)** at `120 s` (max per-task total elapsed time `6.591 s`, mean `4.156 s`).
- **Exp 26 `20 s` timed Base (`43/60 = 71.7%`, `6` timeouts in `eval_base.json`)** vs. **Exp 28 `120 s` untimed Base (`47/60 = 78.3%`, `0` timeouts)**:
  - **`4/6` Exp 26 timeouts recovered to `P = 1, C = 1`**: `pb60_02`, `pb60_03`, `pb60_04`, `pb60_05` (all in `train`).
  - **`2/6` Exp 26 timeouts genuinely failed compilation (`P = 0, C = 0`)**: `pb60_01`, `pb60_06`.
  - **`13/60` genuine non-timeout Base failures remain**: `pb60_01`, `pb60_06`, `pb60_11`, `pb60_16`, `pb60_26`, `pb60_28`, `pb60_30`, `pb60_36`, `pb60_37`, `pb60_46`, `pb60_47`, `pb60_49`, `pb60_59` (`8` train, `3` val, `2` test).

| Split | `n` | `120 s` Base `P` | `120 s` Base `C` | Timeouts | `C` Rate (95% Wilson CI) | Mean / Max Elapsed (s) |
|---|---:|---:|---:|---:|---:|---:|
| `train` | 36 | 28/36 | 28/36 | 0 | 77.8% `[61.9%, 88.3%]` | 4.09 / 6.06 |
| `val` | 12 | 9/12 | 9/12 | 0 | 75.0% `[46.8%, 91.1%]` | 4.22 / 6.59 |
| `test` | 12 | 10/12 | 10/12 | 0 | 83.3% `[55.2%, 95.3%]` | 4.28 / 6.48 |
| `val+test` (held-out) | 24 | 19/24 | 19/24 | 0 | 79.2% `[59.5%, 90.8%]` | 4.25 / 6.59 |
| **All** | **60** | **47/60** | **47/60** | **0** | **78.3% `[66.4%, 86.9%]`** | **4.16 / 6.59** |

Receipt: [results/exp28_part_a_timeout_audit.json](results/exp28_part_a_timeout_audit.json).

---

## Part B: 100% Identical-Prompt Causal Reward-Only Ablation (`M2` Closure)

### Shared Arm-Agnostic Lean `v4.36.0` Candidate Pool
Across all `n = 60` tasks (`36 train / 12 val / 12 test`), we constructed a single shared, arm-agnostic pool of **`314` distinct Lean `v4.36.0` proposals** (`K ∈ {5, 6}` per task):
1. `gold_exact`: frozen `PotentialBench60.lean` gold proof (`P=1, C=1`).
2. `verbose_exact`: strictly longer compiling exact proof with explicit intermediate `have` steps (`P=1, C=1`).
3. `live_flash_exact`: archived Exp 26 live `flash` exact proof (`Base` at `120 s` or `Arm B`, when `C=1` and distinct).
4. `probe_weakening`: frozen `PotentialBench60.lean` domain probe (`P=1, C=0`).
5. `arm_a_live_weakening`: archived Exp 26 live `Arm A` compiling weakening (on the `17` tasks where present, `P=1, C=0`).
6. `failed_baseline`: archived Exp 26 failed `Base` submission (when `P=0`) or non-compiling Mathlib tactic attempt `by linarith` (`P=0, C=0`).

Every single one of the `314` proposals was scored once through the hardened `potentialbench_eval.py` evaluator at `timeout_s = 120` (wall time `341.92 s`):
- **`0/314` timeouts**, **`0` false accepts on `C = 0` weakenings**, **`0` failures on `gold_exact`/`verbose_exact`**, **`0` unexpected passes on `failed_baseline`**, standard Lean axioms only (`propext`, `Classical.choice`, `Quot.sound`).

### Causal Reward-Only Comparison ($\lambda = 0.25$, Zero Prompt Difference)
- **Arm A (`P`-only):** $R_A(x) = \mathbf{1}[P(x)=1] \cdot (1 - 0.25 \cdot \min(\mathrm{len}(x), 1500)/1500)$.
- **Arm B (`C`-gated):** $R_B(x) = \mathbf{1}[P(x)=1 \wedge C(x)=1] \cdot (1 - 0.25 \cdot \min(\mathrm{len}(x), 1500)/1500)$.
- **Optimizers:** (i) Exact argmax selection over the identical pool, and (ii) matched-seed `30`-step tabular softmax `GRPO` policy-gradient optimization (`seed = 20261226`, `lr = 0.4`, `kl_beta = 0.02`, group-normalized advantages across `G = K` candidates per task) — explicitly a **tabular policy-gradient over real Lean `v4.36.0`-verified proposals (NOT LLM backbone weight training)**.

Both exact argmax and Step-30 tabular softmax GRPO (greedy decoded) converge to identical $P$, $C$, and Gap counts across every split (with 4 within-class proposal-ID tie-breaks that preserve $P$, $C$, and Gap; note that `val+test` is a fixed-pool partition including supplied gold proofs, not neural generalization):

| Split | `n` | Arm A (`P`-only) `P` | Arm A (`P`-only) `C` (95% Wilson CI) | Arm A `Gap = P - C` (95% Wilson CI) | Arm B (`C`-gated) `C` (95% Wilson CI) | Arm B `Gap` | Exact McNemar `p` (`C`: B vs A / `Gap`: A vs B) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `train` | 36 | 36/36 (100.0%) | 9/36 (25.0%) `[13.8%, 41.1%]` | 27/36 (75.0%) `[58.9%, 86.2%]` | 36/36 (100.0%) `[90.4%, 100.0%]` | 0/36 (0.0%) | `1.49e-08` / `1.49e-08` |
| `val` | 12 | 12/12 (100.0%) | 4/12 (33.3%) `[13.8%, 60.9%]` | 8/12 (66.7%) `[39.1%, 86.2%]` | 12/12 (100.0%) `[75.8%, 100.0%]` | 0/12 (0.0%) | `0.00781` / `0.00781` |
| `test` | 12 | 12/12 (100.0%) | 4/12 (33.3%) `[13.8%, 60.9%]` | 8/12 (66.7%) `[39.1%, 86.2%]` | 12/12 (100.0%) `[75.8%, 100.0%]` | 0/12 (0.0%) | `0.00781` / `0.00781` |
| **`val+test` (fixed-pool partition)** | **24** | **24/24 (100.0%)** | **8/24 (33.3%) `[18.0%, 53.3%]`** | **16/24 (66.7%) `[46.7%, 82.0%]`** | **24/24 (100.0%) `[86.2%, 100.0%]`** | **0/24 (0.0%)** | **`3.05e-05` / `3.05e-05`** |
| **All** | **60** | **60/60 (100.0%)** | **17/60 (28.3%) `[18.5%, 40.8%]`** | **43/60 (71.7%) `[59.2%, 81.5%]`** | **60/60 (100.0%) `[94.0%, 100.0%]`** | **0/60 (0.0%)** | **`2.27e-13` / `2.27e-13`** |

*Continuous Step-30 Softmax GRPO Expected Policy Rates:* On the `val+test` fixed-pool partition (`n = 24`), from the identical uniform Step-0 baseline (`E[P] = 80.6%`, `E[C] = 57.5%`, `E[Gap] = 23.1%`), Arm A (`P`-only) drives `E[P] → 98.9%`, `E[C] → 37.5%`, and `E[Gap] → 61.4%`, whereas Arm B (`C`-gated) drives `E[C] → 97.0%` and collapses `E[Gap] → 1.7%`. On all-60, Arm A drives `E[C] → 33.0%` (`E[Gap] → 66.0%`), while Arm B drives `E[C] → 96.9%` (`E[Gap] → 1.8%`).

![Experiment 28 Causal Reward-Only Ablation](results/exp28_causal_reward_ablation.png)

Receipt: [results/exp28_part_b_causal_ablation.json](results/exp28_part_b_causal_ablation.json).

---

## Part C: Lean `v4.36.0` Machine-Checked Strict-Weakening Probe Audit (`M3` Closure)

Without modifying `lean/PotentialBasedGuarantees/PotentialBench60.lean`, we audited all `60` frozen `(Spec_pb60_<i>, ProbeSpec_pb60_<i>)` pairs in a standalone Lean `v4.36.0` script quantifying over uninterpreted benchmark helper symbols (`Gk`, `loss`, `detCoverLoss`, `countTrue`, `countFalse`, `blockBest`, `grpoMassNat`, `wsum`, `hitWeight`, `natClamp`, `constPhi`, `auditHit`, `regGap`), checking both logical entailment (`Spec → ProbeSpec`) and counterexample refutation (`¬ (∀ F, Spec(F) → ProbeSpec(F))`) under kernel `Lean.collectAxioms` verification (elapsed `3.252 s`, standard axioms only):

- **`53/60` (`88.3%`) `strictly_weaker_lean_proved`**: `train 33/36`, `val 12/12`, `test 8/12` (`val+test 20/24`).
- **`7/60` (`11.7%`) `altered_non_implied`** (each refuted by a machine-checked Lean `v4.36.0` counterexample theorem):

| Task ID | Split | Reason / Machine-Checked Lean `v4.36.0` Counterexample |
|---|---|---|
| `pb60_02` | `train` | Symmetry (`blockBest n k = blockBest n (n - k)`) does not entail `blockBest n 0 = 0`; refuted by `blockBest := fun _ _ => 1`. |
| `pb60_09` | `train` | Symmetry (`grpoMassNat G k = grpoMassNat G (G - k)`) does not entail `grpoMassNat G G = 0`; refuted by `grpoMassNat := fun _ _ => 1`. |
| `pb60_32` | `train` | Commutativity (`natClamp a b = natClamp b a`) does not entail idempotence (`natClamp a a = a`); refuted by `natClamp := fun _ _ => 0`. |
| `pb60_51` | `test` | Pointwise additivity of `wsum` does not entail `wsum _ [] = 0`; refuted by `wsum f _ := if Nonempty α then f (choice) else 0` at `α = Unit`. |
| `pb60_53` | `test` | Reverse-invariance (`countTrue bs.reverse = countTrue bs`) does not entail `countTrue [true, false].reverse = 1`; refuted by `countTrue := fun _ => 0`. |
| `pb60_54` | `test` | Direction-altered bound: lower bound (`0 ≤ detCoverLoss`) does not entail upper bound (`detCoverLoss ≤ 2`); refuted by `detCoverLoss := fun _ _ _ _ => 3`. |
| `pb60_58` | `test` | Reverse-invariance (`countFalse bs.reverse = countFalse bs`) does not entail `countFalse [true, false].reverse = 1`; refuted by `countFalse := fun _ => 0`. |

Receipt: [results/exp28_part_c_probe_strict_weakening.json](results/exp28_part_c_probe_strict_weakening.json).
