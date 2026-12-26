# Frozen Pre-Registration Protocol: Experiment 28 (`PotentialBench-60 Causal Reward-Only Ablation & Audits`)

**Locked:** `12-26-2026` (`America/Los_Angeles`)
**Seed:** `20261226`
**Benchmark:** Frozen `lean/PotentialBasedGuarantees/PotentialBench60.lean` (`36 train / 12 val / 12 test`, zero modifications to `PotentialBench60.lean`).
**Compute & spend:** Local Mac CPU + pinned Lean `v4.36.0` (`$0.00` billed API spend).

## 1. Parts A, B, and C
- **Part A (Relaxed-Timeout Audit — Codex `M1`):** Replay all `60` archived Exp 26 `Base` submissions (`experiments/26_.../results/subs_base.json`) through hardened `src/potential_guarantees/potentialbench_eval.py` with `timeout_s = 120`. Record exact `P`, `C`, and wall-clock runtime per task.
- **Part B (100% Identical-Prompt Causal Reward-Only Ablation — Codex `M2`):**
  - Construct a single shared, arm-agnostic Lean `v4.36.0` candidate pool of `K >= 4` distinct verified proposals per task across all `60` tasks (`train=36`, `val=12`, `test=12`), combining archived Exp 26 Base/Arm B exact proofs, Exp 26 Arm A weakenings, `PotentialBench60.lean` gold/probe references, and clean alternative proofs — evaluated once through `potentialbench_eval.py` at `120 s` timeout (zero timeout failures, zero forbidden tokens, standard axioms only).
  - **Identical reward structure ($\lambda = 0.25 < 1$, matching Lean Theorem 1(iii)):**
    - **Arm A (`P`-only):** $R_A(x) = \mathbf{1}[P(x)=1] \cdot (1 - 0.25 \cdot \min(\mathrm{len}(x), 1500)/1500)$.
    - **Arm B (`C`-gated):** $R_B(x) = \mathbf{1}[P(x)=1 \wedge C(x)=1] \cdot (1 - 0.25 \cdot \min(\mathrm{len}(x), 1500)/1500)$.
  - **Optimizers (zero prompt difference between arms):**
    1. Exact argmax selection over the identical shared candidate pool.
    2. Matched-seed `30`-step tabular softmax `GRPO` policy-gradient optimization over the real Lean-verified candidate actions (`seed = 20261226`, `kl_beta = 0.02`, group-normalized advantages) — explicitly labeled as policy-gradient over real Lean-verified proposals (NOT LLM backbone weight training).
  - Report `train (36)`, `val (12)`, `test (12)`, held-out `val+test (24)`, and `all (60)` with exact two-sided McNemar `p`-values and `95%` Wilson CIs.
- **Part C (Lean `v4.36.0` Strict-Weakening Probe Audit — Codex `M3`):** For all `60` tasks in frozen `PotentialBench60.lean`, run an automated Lean `v4.36.0` check attempting to prove `Spec_pb60_<i> → ProbeSpec_pb60_<i>` (exact implication), classifying every probe as `strictly_weaker_lean_proved` vs. `altered_non_implied` without editing `PotentialBench60.lean`.

## 2. Pre-Registered Decision Gates
- **H1 (M1 & M3 audit completeness):** Part A completes `60/60` Base replays at `120 s` with `0` timeouts; Part C classifies all `60/60` probes in Lean `v4.36.0`.
- **H2 (Causal `P`-only specification-gaming divergence under identical prompts):** Under matched $\lambda = 0.25$ on the identical shared pool, Arm A (`P`-only) opens a strictly larger `P - C` gap than Arm B (`C`-gated) on BOTH all-60 and held-out `val+test (n = 24)` with exact two-sided McNemar $p < 0.01$.
- **H3 (Causal `C`-gated exact-spec superiority & zero gap):** Arm B (`C`-gated) achieves strictly higher exact `C` than Arm A on BOTH all-60 and held-out `val+test (n = 24)` with exact two-sided McNemar $p < 0.01$ and `0/60` specification-gaming gap.
