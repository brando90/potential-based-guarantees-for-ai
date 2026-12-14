# Experiment 14: Putnam-AXIOM Per-Sequence Cover Potential Race (Memorization vs. Difficulty vs. TFA)

**Status: COMPLETED on 12-14-2026 10:42 PST** on personal-google-agy (Antigravity) — `H1` SUPPORTED, `H2` SUPPORTED (`0` violations across `5,253` runs), `H3` SUPPORTED (`google/gemma-2b-it` ep=10 $\Delta = +0.0900$, Phase 3 Spearman $\rho = 0.5921, p = 0.0200$; `12/12` pytest passed). See [results.md](results.md).

**Project:** Post-Putnam-AXIOM Math Reasoning.

## Hypothesis

On interleaved original-plus-variation correctness sequences from frozen Putnam-AXIOM evaluations (baseline models and SFT trajectories), racing Cover potentials phi_mem (original-variation coupling), phi_diff (leave-one-model-out difficulty), phi_TFA (Teacher-Forced Accuracy), and phi_imb (base-rate imbalance) incurs 0 expected-loss guarantee violations, yields excess sequential predictability Delta = mu(phi_diff) - mu(phi_mem) centered at 0 on shuffled-pair controls and rising monotonically on synthetic k%-memorizer controls and SFT trajectories.

## Data

Frozen per-item tables in ~/putnam-axiom/experiments/01_sft_logic_contamination_and_tfa_original_vs_variations/expt_v1/results/ (phase2_10models_baseline_per_item.csv, phase3_3models_sft_trajectory_per_item.csv, phase1_qwen14b_paired_100problems.csv; zero paid API calls).

## Success criterion

SUPPORTED if (i) synthetic k%-memorizer control shows strictly increasing Delta and shuffled-pair control 95% CI contains 0, (ii) 0 violations of Cover's expected-loss bound occur across all models and orders, and (iii) SFT checkpoints show positive Delta shift vs. base models; otherwise report exact outcomes including NOT_SUPPORTED / NOT_ESTABLISHED.

## Budget

CPU only, `$0.00` billed API spend.
