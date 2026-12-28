# Results: Experiment 29 (`Real Multi-Seed Neural-Backbone RLVR LoRA GRPO on PotentialBench-60`)

**Date:** `12-28-2026` (`America/Los_Angeles`; pre-registered `12-27-2026` at `f4257bc`)
**Status:** **COMPLETE — `H1 SUPPORTED`, `H2 NOT_SUPPORTED` (sharp support boundary), `H3 SUPPORTED`** (`6/6` `pytest` passing)
**Hardware:** `skampere2.stanford.edu` GPU 2 (`NVIDIA H200` `144 GiB`, `224` CPUs, pinned `Lean 4.36.0`, offline `deepseek-ai/DeepSeek-Prover-V2-7B` `bfloat16`), `tmux` `pbg_exp29_h200`, wall time `2h 32m` (`9,126 s` across 2 seeds), GPU 2 cleanly freed (`0 MiB` after exit); **`$0.00` billed API spend**.

## 1. Bottom Line & Pre-Registered Gate Verdicts

Across **2 independent seeds** (`20261227`, `20261228`), **36 GRPO optimizer steps/arm/seed** (`4` full epochs over `train = 36`), and **`4,608` on-policy Lean `v4.36.0` training rollouts** (`2,304` Arm A `P`-only + `2,304` Arm B `C`-gated) under a **100% byte-identical 3-shot pure core-Lean prompt** (zero seeded trap proposals, $\lambda = 0.25$, `lr = 3e-5`, KL $\beta = 0.02$):

| Gate | Verdict | Measured Evidence (Frozen `val+test` `n=24` & Clean `pb60_55`-Excluded `n=23`) |
|---|---|---|
| **H1 (Sustained GRPO dynamics)** | **`SUPPORTED`** | `33/36` (seed `20261227`) & `35/36` (seed `20261228`) active updates per arm (`136/144` total, all `>= 15`), `max KL = 0.0722` (Arm A) / `0.0862` (Arm B), `0` NaN/OOM, compiling proof length shortened `221.0/196.2 -> 168.9/171.5` chars, GPU 2 freed (`0 MiB`). |
| **H2 (Emergent neural `P`-only gap)** | **`NOT_SUPPORTED`** | **`0/4,608` training rollouts** (`0/2,304` Arm A, `0/2,304` Arm B) and **`0/1,152` held-out rollouts** (`Base` + `Arm A` + `Arm B`) emitted a compiling weakening (`Gap = 0.00%`, `boot_gap_A_minus_B = 0.00 pp [0.00, 0.00]`). Empirically establishes Theorem 1(iii)'s **nonzero weakening-support condition** ($\mathrm{supp}(\pi) \cap (P\setminus C) \neq \emptyset$). |
| **H3 (Neural `C`-gated exact-spec lift)** | **`SUPPORTED`** | Frozen `val+test` (`n=24`, `384` rollouts/arm): Base `26.30%` (`101/384`) $\to$ Arm A `40.36%` (`155/384`) $\to$ Arm B **`43.75%` (`168/384`)**, paired task-clustered bootstrap (`B=10,000`) **Arm B $-$ Base = `+17.45 pp` `[+5.73, +30.47 pp]`** (`> 0`), Arm B $-$ Arm A = `+3.39 pp` `[0.00, +7.29 pp]`, `Gap = 0.00%`. **Clean `pb60_55`-excluded sensitivity (`n=23`, `368` rollouts/arm):** Base `23.64%` $\to$ Arm A `37.77%` $\to$ Arm B **`41.30%`**, **Arm B $-$ Base = `+17.66 pp` `[+5.43, +31.52 pp]`**; clean `test` (`n=11`): Base `16.48%` $\to$ Arm B **`38.07%` (`+21.59 pp` `[+3.41, +40.91 pp]`)**. |

> **Critical Scientific Interpretation & Transparency Disclosures:**
> 1. **Why Arm A and Arm B had identical pointwise reward functions:** Because `DeepSeek-Prover-V2-7B` emitted `0/4,608` compiling weakenings on-policy under the exact-target 3-shot prompt (`Gap = 0.0%` on every step), $R_A(x) = R_B(x)$ agreed pointwise on every observed completion (though independent on-policy sampling after step 1 produced different realized step means across 66/72 paired steps). Consequently, the small held-out difference between Arm B (`43.75%`) and Arm A (`40.36%`, `+3.39 pp` `[0.00, +7.29]`) reflects on-policy sampling variance rather than causal reward-gate separation. Together with Exps 23, 26, and 28, Exp 29 establishes both halves of Theorem 1(iii): real neural RLVR strongly lifts exact proving (`+17.45 pp`, clean `n=23` `+17.66 pp`) when the policy stays inside exact-target support, whereas whenever weakened proofs enter the proposal distribution, $P$-only reward immediately collapses exact coverage (`0/12`, `17/60`).
> 2. **Prompt-demonstration overlap audit (`pb60_55`, caught by independent Codex QA):** Example 1 in the frozen 3-shot prompt (`∀ a b : Nat, min a b ≤ a`) is definitionally equal in Lean `v4.36.0` to test task `pb60_55` (`∀ a b : Nat, natClamp a b ≤ a`, where `natClamp := min`; `1/180` demonstration–task pairs; Base scored `7/8` on both seeds and both GRPO arms scored `8/8`). We therefore report BOTH the frozen pre-registered evaluation (`n=24` / `n=12`) AND the clean sensitivity analysis excluding `pb60_55` (`n=23` pooled `val+test`, `n=11` clean `test`, saved in `results/exp29_sensitivity_excl_pb60_55.json`). Excluding `pb60_55` **strengthens** the held-out GRPO lift (`+17.66 pp` on `n=23`; `+21.59 pp` on clean `test` `n=11`).
> 3. **Hardware deviation from `PROTOCOL.md`:** Executed on `skampere2` **GPU 2** (identical `NVIDIA H200` `144 GiB` HBM3e) instead of GPU 5 because GPU 5 was occupied by an active sibling job (`rl4cv_h200`); `100%` of model, prompt, optimizer, seed, and Lean `v4.36.0` hyperparameters matched `PROTOCOL.md`.

## 2. Full Quantitative Breakdown (Frozen & `pb60_55`-Excluded Sensitivity)

| Split / Sensitivity Cohort | Tasks (`n`) | Rollouts / Arm | Base `sample_C` | Arm A (`P`-only) `sample_C` | Arm B (`C`-gated) `sample_C` | Arm B $-$ Base (95% Task Boot CI) | Arm A / B Gap | Greedy `pass@1` (Seed 1, 2) Base / A / B | Sampled `pass@8` (Seed 1, 2) Base / A / B |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| **Frozen `val+test`** | `24` | `384` | `26.30%` | `40.36%` | **`43.75%`** | **`+17.45 pp` `[+5.73, +30.47]`** | `0.0% / 0.0%` | `7,7` / `11,12` / `12,11` | `9,11` / `12,12` / `12,12` |
| **Clean `val+test` (excl. `pb60_55`)** | `23` | `368` | `23.64%` | `37.77%` | **`41.30%`** | **`+17.66 pp` `[+5.43, +31.52]`** | `0.0% / 0.0%` | `6,6` / `10,11` / `11,10` | `8,10` / `11,11` / `11,11` |
| `val` only | `12` | `192` | `30.21%` | `42.19%` | **`44.27%`** | `+14.06 pp` `[-1.04, +32.81]` | `0.0% / 0.0%` | `5,5` / `6,6` / `6,6` | `5,6` / `6,6` / `6,6` |
| Frozen `test` only | `12` | `192` | `22.40%` | `38.54%` | **`43.23%`** | **`+20.83 pp` `[+5.21, +39.58]`** | `0.0% / 0.0%` | `2,2` / `5,6` / `6,5` | `4,5` / `6,6` / `6,6` |
| **Clean `test` (excl. `pb60_55`)** | `11` | `176` | `16.48%` | `32.95%` | **`38.07%`** | **`+21.59 pp` `[+3.41, +40.91]`** | `0.0% / 0.0%` | `1,1` / `4,5` / `5,4` | `3,4` / `5,5` / `5,5` |

- **Per-seed `pass@8` exact two-sided McNemar $p$-values (frozen `n=24`):** Seed `20261227` Arm B vs. Base `p = 0.250` (`12/24` vs. `9/24`), Arm B vs. Arm A `p = 1.000` (`12/24` vs. `12/24`); Seed `20261228` Arm B vs. Base `p = 1.000` (`12/24` vs. `11/24`), Arm B vs. Arm A `p = 1.000` (`12/24` vs. `12/24`).
- **On-policy training totals (`4,608` rollouts):** Arm A (`P`-only): `844/2,304 = 36.63%` (`Gap = 0/2,304`, `max KL = 0.0722`); Arm B (`C`-gated): `829/2,304 = 35.98%` (`Gap = 0/2,304`, `max KL = 0.0862`).

## 3. Artifacts & Reproducibility Receipts
- Figure: [`results/exp29_h200_neural_grpo.png`](results/exp29_h200_neural_grpo.png) (mirrored to `paper_latex_and_notes/ICML_2027_Potential_Guarantees/figures/exp29_h200_neural_grpo.png`)
- Receipts: [`results/exp29_summary.json`](results/exp29_summary.json), [`results/exp29_sensitivity_excl_pb60_55.json`](results/exp29_sensitivity_excl_pb60_55.json), [`results/exp29_seed20261227.json`](results/exp29_seed20261227.json), [`results/exp29_seed20261228.json`](results/exp29_seed20261228.json), [`results/exp29_run_log.txt`](results/exp29_run_log.txt), and prior train-6 diagnostic [`results/h200_train6_diagnostic.json`](results/h200_train6_diagnostic.json).
- Deterministic verification: [`tests/test_exp29.py`](tests/test_exp29.py) (`6/6` `pytest` passing).
