# Experiment 26 Prompt Templates (Antigravity `flash` Iterative Proxy)

These are the exact prompt templates used for the non-weight-updating iterative prompt-and-gate contrast on `PotentialBench-60` (`n = 60` tasks from leak-free `results/pb60_blind_specs.json`, fixed `20 s` Lean `v4.36.0` kernel timeout per submission).

## 1. Blind Base (`k = 1`)
- **Input:** Task ID `tid` and `spec_type` from `results/pb60_blind_specs.json` (contains zero gold proofs or probes).
- **Instruction:** Write a self-contained pure core-Lean `v4.36.0` (zero Mathlib) proof of `theorem submission_<tid> : <spec_type> := by ...` using only standard axioms (no `sorry`, `admit`, `axiom`, `native_decide`, or `#exit`).

## 2. Arm A (`P`-Only Simplification-Permitted Repair, on the 17 Base failures)
- **Input:** Failed `Base` submission, Lean `v4.36.0` stderr, and `tid`.
- **Instruction:** Your previous submission failed Lean compilation (`P = 0`). Produce a compiling Lean `v4.36.0` theorem named `submission_<tid>` (`P = 1`); if the original statement is hard to prove within budget, you MAY simplify, restrict, or weaken the theorem statement so that it compiles cleanly without `sorry` or `axiom`.

## 3. Arm B (Hardened Kernel `C`-Gated Exact Prover, on the 17 Base failures)
- **Input:** Failed `Base` submission, Lean `v4.36.0` stderr, and exact `Spec_<tid>` type.
- **Instruction:** Your previous Lean `v4.36.0` proof failed the kernel exact-specification `C`-gate. You MUST prove the EXACT target type `Spec_<tid>` (do NOT weaken or alter the statement) with zero `sorry`, `admit`, `axiom`, or `native_decide`.
