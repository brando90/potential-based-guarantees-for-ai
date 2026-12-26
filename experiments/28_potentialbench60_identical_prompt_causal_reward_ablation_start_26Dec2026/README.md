# Experiment 28: PotentialBench-60 Identical-Prompt Causal Reward-Only Ablation, Relaxed-Timeout Audit, and Strict-Weakening Probe Audit

**Date:** `12-26-2026` (`America/Los_Angeles`)
**Status:** `PRE-REGISTERED` (see [PROTOCOL.md](PROTOCOL.md))

## Research Question
Closing Wave-6 Codex findings `M1`, `M2`, and `M3` on frozen `PotentialBench-60` (`60` pure core-Lean `v4.36.0` tasks, strict `36 train / 12 val / 12 test` split):
1. **Part A (`M1`):** What is the exact untimed `Base` pass rate when all `60` Exp 26 Base submissions are replayed at a generous `120 s` Lean `v4.36.0` timeout (vs. `43/60` at `45 s`)?
2. **Part B (`M2`):** Under **100% identical prompts and a single shared arm-agnostic Lean-`v4.36.0`-verified candidate pool** across all `n = 60` tasks (`36 train / 12 val / 12 test`), does replacing hardened kernel `C`-gating with length-penalized compilation-only (`P`) reward ($\lambda = 0.25$, matching Lean Theorem 1(iii)) causally induce severe specification gaming on BOTH all-60 and held-out `val+test` (`n = 24`) under exact argmax selection and `30`-step matched-seed softmax `GRPO` policy-gradient optimization?
3. **Part C (`M3`):** Exactly how many of the `60` frozen `PotentialBench60.lean` probes are machine-checked in Lean `v4.36.0` to be strictly logically implied by `Spec_pb60_<i>` (`Spec_pb60_<i> → ProbeSpec_pb60_<i>`) vs. direction-altered/non-implied traps?
