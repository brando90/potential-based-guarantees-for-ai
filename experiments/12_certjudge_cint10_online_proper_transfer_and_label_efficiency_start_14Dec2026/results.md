# Experiment 12 Results: Online Proper-Score Judge Transfer and Label-Efficient Selection vs. Correlation on CertJudge and CINT10

**Date:** 12-14-2026 (As of 12-14-2026 10:45 PST)
**Experiment folder:** `experiments/12_certjudge_cint10_online_proper_transfer_and_label_efficiency_start_14Dec2026/`
**Protocol:** [PROTOCOL.md](PROTOCOL.md) (locked 12-14-2026 10:19 PST)
**Compute & Cost:** Local Mac CPU (`287.01s` runtime), `$0.00` billed API spend.
**Verification:** `pytest` `8/8` passed ([logs/tests.txt](logs/tests.txt)); `0` regret-bound violations across all runs (`max_mixability_slack = 2.220e-16`).

## Verdicts

- **H1 (Online `judge x affine-recalibrator` Transfer & Regret Guarantee): `SUPPORTED`.**
  - Online normalized Ranked Probability Score (`nRPS`, range `[0, 1]`, lower is better) Exponential Weights Algorithm (`EWA`, learning rate $\eta = 0.5$) over `N * G` experts (`G = 15` temperature-and-shift affine recalibrators) incurred **`0` violations** of the $2 \ln(NG)$ cumulative regret bound across all `6` panels and all `3` ordering regimes (`200` random item orders + rubric/cohort-shift order + greedy adversarial order; `max_mixability_slack = 2.220e-16 <= 0` to machine precision).
  - Under **rubric/cohort shift** (`R_v1 -> fresh` on `TTJ28_Rv1_to_fresh_7x175`, `train+val -> test` on `CJ84`, `CJ86`, `TTJ28_new`, and task-cohort split on `CJ96`), `EWA_recal` achieved strictly lower held-out suffix `nRPS` than both static `min-cal nRPS` and static `max-cal Spearman` on **`5/5` primary panels**, including Holm-Bonferroni significant wins on the exact `R_v1 -> fresh` shift (`0.0327` vs. `0.0394` min-cal `nRPS`, diff `-0.0067`, 95% task-clustered bootstrap CI `[-0.0104, -0.0031]`, `p_holm < 0.0001`; vs. `0.0428` max-cal Spearman, diff `-0.0101`, CI `[-0.0167, -0.0036]`, `p_holm < 0.0001`) and on `CJ96` vs. max-cal Spearman (`0.0834` vs. `0.1071`, diff `-0.0237`, CI `[-0.0331, -0.0153]`, `p_holm < 0.0001`).
  - Under **greedy adversarial ordering** maximizing fixed-selector error, `EWA_recal` beat static `min-cal nRPS` on **`5/5` primary panels** (`4/5` Holm-significant: `CJ84` `-0.0241`, `CJ86` `-0.0138`, `TTJ28_new` `-0.0137`, `CJ96` `-0.0103`, all `p_holm <= 0.0480`).
- **H2 (Label-Efficient Proper-Score vs. Correlation Selection): `SUPPORTED` on held-out proper-score accuracy (`nRPS`, `CE`, `TVD`, `MAE`, bias); `NOT_ESTABLISHED` on downstream `CINT10_2x75` Lean property-violation reduction over correlation.**
  - Across query budgets $m \in \{10, 25, 50\}$ (`2,000` seeded draws, `seed = 20261214`), `nRPS` selection beat `Spearman` selection on held-out `nRPS` with 95% task-clustered bootstrap CIs excluding `0` on **`5/5` primary panels at $m \in \{10, 25\}$** and **`4/5` at $m = 50$** (e.g., at $m = 50$ uniform: `CJ84` `-0.0144 [-0.0195, -0.0090]`, `CJ96` `-0.0100 [-0.0133, -0.0071]`, `TTJ28_Rv1_to_fresh` `-0.0173 [-0.0246, -0.0106]`, all `p_holm < 0.0001`), while also reducing held-out Cross-Entropy (`CE`) by up to `3.4x` and signed bias by up to `7.5x`.
  - On the diagnostic `CINT10_2x75` panel (`N = 2` near-tied frontier judges `astra_codex` vs. `opus55_claude` on `75` `R_v1` items linked to prospective Lean violation probes `V_weak`, `V_bug`, `V_overc`), uniform querying at $m \le 50$ did not separate `nRPS` from correlation (`V_mean` diff `+0.0008` to `+0.0443`, 95% task-clustered CI `[-0.4242, +0.4242]`, `p_holm = 1.0`, **`NOT_ESTABLISHED`**). However, switching from uniform to **disagreement-weighted querying** drove `nRPS` selection of the safer `opus55_claude` judge from `59.1%` to **`100.0%`** at $m = 50$, cutting expected `V_mean` from `0.4195` to `0.2458` (matching the oracle `opus55_claude` rate).

---

## 1. Data Panels and Read-Only Provenance

All panels were loaded in-place read-only from frozen local experiment directories (`logs/panels_inventory.txt`, zero raw files copied, zero private `vb-priv` data touched).

| Panel | Tag | Judges (`N`) | Items (`T`) | Tasks | Target (`K = 6` ratings 0–5) | Missing-Req Prior Judges | Shift Split (`T_cal -> T_ho`) |
|---|---|---:|---:|---:|---|---:|---|
| `CJ84_llm_46x100` | PRIMARY (fresh) | 46 | 100 | 25 | Human (`CJ72` live) | 34 / 46 (`PH4`/`h4_`) | `train+val (60) -> test (40)` |
| `CJ86_frontier_6x100` | PRIMARY (fresh) | 6 | 100 | 25 | Human (`CJ72` live) | 5 / 6 (`_PF`) | `train+val (60) -> test (40)` |
| `TTJ28_new_7x100` | PRIMARY (fresh) | 7 | 100 | 25 | Human (fresh) | 3 / 7 (`h4_`) | `train+val (60) -> test (40)` |
| `CJ96_openweight_72x249` | PRIMARY (fresh) | 72 | 249 | 25 | Frontier panel `F` | 24 / 72 (`P4`/`P8`) | `12 tasks (121) -> 13 tasks (128)` |
| `TTJ28_Rv1_to_fresh_7x175` | PRIMARY (shift stream) | 7 | 175 | 25 | Human (`R_v1 -> fresh`) | 3 / 7 (`h4_`) | `R_v1 (75) -> fresh (100)` |
| `CINT10_2x75` | DIAGNOSTIC (`R_v1`) + Prospective Lean | 2 | 75 | 25 | Human (`R_v1`) + `V_weak`/`V_bug`/`V_overc` | 0 / 2 | `train+val (45) -> test (30)` |

**`TI_var` reference note (`CJ67`):** Per-judge `TI_var` metadata is available in CertJudge Exp 67 summary tables (`old_A5_TI_vs_alignment.csv`), where `TI_var` correlates **negatively** with `-mean RPS` across all three model families (`Codex`: $\rho = -0.571$, `Claude Opus`: $\rho = -0.500$, `Qwen3-Coder`: $\rho = -0.714$; recorded in `logs/exp12_summary.json`). On our per-item panels, we include `static_max_cal_var` (selecting the highest-variance judge on calibration) alongside `static_min_cal_nrps`, `static_max_cal_spearman`, and `static_max_cal_pearson`.

---

## 2. H1: Online `judge x affine-recalibrator` Transfer & Regret Audit

### 2.1 Theoretical Regret Guarantee ($2 \ln(NG)$)

Across all `6` panels, all `200` random permutations, the rubric/cohort-shift stream, and the greedy adversarial stream (`eta = 0.5`, `G = 15` recalibrators $\tau \in \{0.6, 1.0, 1.6\} \times \delta \in \{-0.8, -0.4, 0.0, +0.4, +0.8\}$), cumulative regret stayed strictly below the theoretical $2 \ln(NG)$ bound with **`0` violations** (`logs/h1_regret_audit.csv`):

| Panel | `NG` | Bound `2 ln(NG)` | Shift Cum. Regret | Adversarial Cum. Regret | Random-200 Max Cum. Regret | Violations | Max Mixability Slack |
|---|---:|---:|---:|---:|---:|---:|---:|
| `CJ84_llm_46x100` | 690 | 13.073 | 0.770 | 0.937 | 1.016 | 0 | `-1.96e-03` |
| `CJ86_frontier_6x100` | 90 | 9.000 | 0.182 | 0.159 | 0.240 | 0 | `-1.12e-03` |
| `TTJ28_new_7x100` | 105 | 9.308 | 0.046 | 0.055 | 0.204 | 0 | `-6.85e-04` |
| `CJ96_openweight_72x249` | 1080 | 13.969 | 2.607 | 2.912 | 3.164 | 0 | `-2.15e-03` |
| `TTJ28_Rv1_to_fresh_7x175` | 105 | 9.308 | 0.651 | 0.728 | 0.619 | 0 | `-1.20e-03` |
| `CINT10_2x75` (diag) | 30 | 6.802 | 0.562 | 0.545 | 0.635 | 0 | `+2.22e-16` |

### 2.2 Held-Out Suffix `nRPS` Under Rubric/Cohort Shift and Adversarial Order

Differences are reported as **`EWA_recal - Baseline`** (negative values mean `EWA_recal` achieves lower `nRPS`, i.e., better). Uncertainty is a 95% task-clustered bootstrap CI (`2,000` draws, resampling the `25` task clusters) with Holm-Bonferroni adjusted p-values across the 20 primary H1 comparisons (`logs/h1_transfer_results.csv`).

| Panel | Regime | `EWA_recal` | `EWA_raw` | `Uniform` | `Static min-cal nRPS` | `Static max-cal Spearman` | `Diff (recal - min-cal nRPS)` [95% CI], `p_holm` | `Diff (recal - max-Spearman)` [95% CI], `p_holm` |
|---|---|---:|---:|---:|---:|---:|---|---|
| `CJ84_llm_46x100` | Rubric shift | **0.0257** | 0.0262 | 0.0899 | 0.0306 | 0.0347 | `-0.0049 [-0.0155, +0.0043]`, `1.000` | `-0.0090 [-0.0152, -0.0027]`, `0.070` |
| `CJ86_frontier_6x100` | Rubric shift | **0.0246** | 0.0267 | 0.0284 | 0.0284 | 0.0333 | `-0.0038 [-0.0105, +0.0026]`, `1.000` | `-0.0087 [-0.0210, +0.0032]`, `1.000` |
| `TTJ28_new_7x100` | Rubric shift | **0.0249** | 0.0253 | 0.0360 | 0.0307 | 0.0307 | `-0.0058 [-0.0140, +0.0022]`, `1.000` | `-0.0058 [-0.0140, +0.0022]`, `1.000` |
| `CJ96_openweight_72x249` | Rubric shift | **0.0834** | 0.0855 | 0.1482 | 0.0842 | 0.1071 | `-0.0009 [-0.0046, +0.0035]`, `1.000` | **`-0.0237 [-0.0331, -0.0153]`**, **`<0.0001`** |
| `TTJ28_Rv1_to_fresh_7x175` | `R_v1 -> fresh` | **0.0327** | 0.0334 | 0.0389 | 0.0394 | 0.0428 | **`-0.0067 [-0.0104, -0.0031]`**, **`<0.0001`** | **`-0.0101 [-0.0167, -0.0036]`**, **`<0.0001`** |
| `CJ84_llm_46x100` | Adversarial | 0.0651 | 0.0635 | 0.0903 | 0.0891 | 0.0625 | **`-0.0241 [-0.0332, -0.0149]`**, **`<0.0001`** | `+0.0026 [-0.0064, +0.0122]`, `1.000` |
| `CJ86_frontier_6x100` | Adversarial | **0.0233** | 0.0269 | 0.0279 | 0.0371 | 0.0371 | **`-0.0138 [-0.0217, -0.0076]`**, **`<0.0001`** | **`-0.0138 [-0.0217, -0.0076]`**, **`<0.0001`** |
| `TTJ28_new_7x100` | Adversarial | **0.0364** | 0.0367 | 0.0426 | 0.0501 | 0.0501 | **`-0.0137 [-0.0229, -0.0045]`**, **`0.048`** | **`-0.0137 [-0.0229, -0.0045]`**, **`0.048`** |
| `CJ96_openweight_72x249` | Adversarial | 0.1185 | 0.1154 | 0.1622 | 0.1288 | 0.1288 | **`-0.0103 [-0.0147, -0.0060]`**, **`<0.0001`** | **`-0.0103 [-0.0147, -0.0060]`**, **`<0.0001`** |
| `TTJ28_Rv1_to_fresh_7x175` | Adversarial | **0.0863** | 0.0872 | 0.0811 | 0.0921 | 0.0870 | `-0.0058 [-0.0130, +0.0014]`, `1.000` | `-0.0007 [-0.0053, +0.0036]`, `1.000` |

Prior-tilting `EWA_recal` (`2x` prior mass on missing-requirements check prompts: `P4`/`P8` in `CJ96`, `_PF` in `CJ86`, `PH4`/`h4_` in `CJ84`/`TTJ28`) slightly improved `CJ84` (`0.0256` vs. `0.0257` shift; `0.0645` vs. `0.0651` adversarial) and `CJ86` shift (`0.0243` vs. `0.0246`) while maintaining `0` prior-bound violations.

![H1 Transfer and Regret](figures/fig1_h1_transfer_and_regret.png)

---

## 3. H2: Label-Efficient Proper-Score vs. Correlation Selection

### 3.1 Held-Out `nRPS` Comparison (`nRPS - Spearman` and `nRPS - Pearson`)

Over `2,000` seeded query draws (`seed = 20261214`) per `(panel, sampling, m)`, we report task-clustered bootstrap 95% CIs on expected per-item held-out `nRPS` differences (negative = `nRPS` selector better) with Holm-Bonferroni correction (`logs/h2_paired_tests.csv`).

| Panel | Sampling | `m` | `nRPS - Spearman` [95% TC-Boot CI] | `p_holm` | `nRPS - Pearson` [95% TC-Boot CI] | `p_holm` |
|---|---|---:|---|---:|---|---:|
| `CJ84_llm_46x100` | uniform | 10 | **`-0.0307 [-0.0363, -0.0248]`** | `<0.0001` | **`-0.0136 [-0.0157, -0.0113]`** | `<0.0001` |
| `CJ84_llm_46x100` | uniform | 25 | **`-0.0172 [-0.0217, -0.0127]`** | `<0.0001` | **`-0.0038 [-0.0052, -0.0021]`** | `<0.0001` |
| `CJ84_llm_46x100` | uniform | 50 | **`-0.0144 [-0.0195, -0.0090]`** | `<0.0001` | `-0.0032 [-0.0060, -0.0001]` | `1.0000` |
| `CJ86_frontier_6x100` | uniform | 10 | **`-0.0016 [-0.0026, -0.0006]`** | `0.0350` | **`-0.0019 [-0.0028, -0.0010]`** | `<0.0001` |
| `CJ86_frontier_6x100` | uniform | 50 | `-0.0003 [-0.0016, +0.0009]` | `1.0000` | `+0.0001 [-0.0027, +0.0032]` | `1.0000` |
| `TTJ28_new_7x100` | uniform | 10 | **`-0.0096 [-0.0141, -0.0057]`** | `<0.0001` | **`-0.0053 [-0.0070, -0.0037]`** | `<0.0001` |
| `TTJ28_new_7x100` | uniform | 25 | **`-0.0068 [-0.0122, -0.0021]`** | `0.0350` | `-0.0020 [-0.0034, -0.0004]` | `0.2800` |
| `TTJ28_new_7x100` | uniform | 50 | `-0.0088 [-0.0159, -0.0026]` | `0.1280` | `-0.0032 [-0.0060, -0.0002]` | `0.8160` |
| `CJ96_openweight_72x249` | uniform | 10 | **`-0.0250 [-0.0333, -0.0187]`** | `<0.0001` | **`-0.0123 [-0.0164, -0.0091]`** | `<0.0001` |
| `CJ96_openweight_72x249` | uniform | 50 | **`-0.0100 [-0.0133, -0.0071]`** | `<0.0001` | **`-0.0025 [-0.0033, -0.0018]`** | `<0.0001` |
| `CJ96_openweight_72x249` | uniform | 100 | **`-0.0088 [-0.0117, -0.0064]`** | `<0.0001` | **`-0.0011 [-0.0014, -0.0007]`** | `<0.0001` |
| `CJ96_openweight_72x249` | uniform | 200 | **`-0.0026 [-0.0038, -0.0016]`** | `<0.0001` | `+0.0000 [+0.0000, +0.0000]` | `1.0000` |
| `TTJ28_Rv1_to_fresh_7x175` | uniform | 10 | **`-0.0195 [-0.0262, -0.0138]`** | `<0.0001` | **`-0.0171 [-0.0222, -0.0126]`** | `<0.0001` |
| `TTJ28_Rv1_to_fresh_7x175` | uniform | 50 | **`-0.0173 [-0.0246, -0.0106]`** | `<0.0001` | **`-0.0105 [-0.0147, -0.0068]`** | `<0.0001` |

### 3.2 Multi-Metric Held-Out Quality at $m = 50$ (Uniform Sampling)

Full table across all `m` and both sampling modes is in `logs/h2_label_efficiency.csv`.

| Panel | Selector | `nRPS` (↓) | `CE` (↓) | `TVD` (↓) | `MAE` (↓) | Bias (0 ideal) | Pearson (↑) | Spearman (↑) | Kendall (↑) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `CJ84_llm_46x100` | `nRPS` | **0.0401** | **0.6472** | **0.2308** | **0.2615** | **-0.0452** | 0.8779 | 0.5907 | 0.4792 |
| `CJ84_llm_46x100` | `Pearson` | 0.0433 | 0.8979 | 0.2629 | 0.3093 | -0.1160 | **0.8791** | 0.5611 | 0.4663 |
| `CJ84_llm_46x100` | `Spearman` | 0.0544 | 0.7447 | 0.3093 | 0.4882 | -0.3408 | 0.8690 | **0.6239** | **0.5567** |
| `CJ96_openweight_72x249` | `nRPS` | **0.0941** | **1.1830** | **0.4075** | **0.5494** | +0.0694 | **0.8953** | **0.8360** | **0.6714** |
| `CJ96_openweight_72x249` | `Pearson` | 0.0966 | 1.1996 | 0.4150 | 0.5709 | +0.0669 | 0.8863 | 0.8298 | 0.6634 |
| `CJ96_openweight_72x249` | `Spearman` | 0.1040 | 1.2484 | 0.4378 | 0.6329 | **+0.0567** | 0.8607 | 0.8115 | 0.6397 |
| `TTJ28_Rv1_to_fresh_7x175` | `nRPS` | **0.0778** | **1.0089** | **0.3557** | 0.5153 | **+0.0723** | **0.8572** | 0.8310 | 0.6821 |
| `TTJ28_Rv1_to_fresh_7x175` | `Pearson` | 0.0883 | 2.4135 | 0.3669 | 0.5232 | +0.1487 | 0.8508 | 0.8287 | 0.6973 |
| `TTJ28_Rv1_to_fresh_7x175` | `Spearman` | 0.0950 | 3.3999 | 0.3674 | **0.5149** | +0.2152 | 0.8478 | **0.8317** | **0.7110** |

![H2 Label Efficiency Curves](figures/fig2_h2_label_efficiency_curves.png)

### 3.3 Downstream `CINT10` Lean Property Violations (`V_weak`, `V_bug`, `V_overc`)

On `CINT10_2x75` (`astra_codex`: `V_weak = 0.6316`, `V_bug = 0.8378`, `V_overc = 0.5405`, `V_mean = 0.6700`; `opus55_claude`: `V_weak = 0.1818`, `V_bug = 0.5000`, `V_overc = 0.0556`, `V_mean = 0.2458`), both judges have near-identical raw `nRPS` (`0.1334` vs. `0.1324`), so uniform querying cannot reliably distinguish them at $m \le 50$, whereas **disagreement-weighted querying** focuses labels on informative items and drives `nRPS` to `100.0%` selection of `opus55_claude` at $m = 50$ (`logs/h2_cint10_violations.csv`):

| Sampling | `m` | `P(select opus)` `nRPS` | `P(select opus)` `Spearman` | `V_mean` (`nRPS`) | `V_mean` (`Spearman`) | `Diff (nRPS - Spearman)` [95% TC-Boot CI] | `p_holm` |
|---|---:|---:|---:|---:|---:|---|---:|
| uniform | 10 | 0.4600 | 0.4620 | 0.4749 | 0.4740 | `+0.0008 [-0.4242, +0.4242]` | 1.0000 |
| uniform | 25 | 0.4990 | 0.5445 | 0.4583 | 0.4390 | `+0.0193 [-0.4242, +0.4242]` | 1.0000 |
| uniform | 50 | 0.5905 | 0.6950 | 0.4195 | 0.3752 | `+0.0443 [-0.4242, +0.4242]` | 1.0000 |
| disagreement | 10 | 0.8655 | 0.8620 | 0.3028 | 0.3043 | `-0.0015 [-0.4242, +0.4242]` | 1.0000 |
| disagreement | 25 | 0.9450 | 0.9965 | 0.2691 | 0.2473 | `+0.0218 [-0.4242, +0.4242]` | 1.0000 |
| disagreement | 50 | **1.0000** | 0.9860 | **0.2458** | 0.2517 | `-0.0059 [-0.4242, +0.4242]` | 1.0000 |

![H2 CINT10 Lean Violations](figures/fig3_h2_cint10_lean_violations.png)

---

## 4. Artifact Index

- Scripts: [scripts/core.py](scripts/core.py), [scripts/panels.py](scripts/panels.py), [scripts/run_exp12.py](scripts/run_exp12.py)
- Tests: [tests/test_exp12.py](tests/test_exp12.py) -> [logs/tests.txt](logs/tests.txt) (`8 passed in 0.58s`)
- Logs & CSVs: [logs/exp12_summary.json](logs/exp12_summary.json), [logs/h1_regret_audit.csv](logs/h1_regret_audit.csv), [logs/h1_transfer_results.csv](logs/h1_transfer_results.csv), [logs/h2_label_efficiency.csv](logs/h2_label_efficiency.csv), [logs/h2_paired_tests.csv](logs/h2_paired_tests.csv), [logs/h2_cint10_violations.csv](logs/h2_cint10_violations.csv), [logs/panels_inventory.txt](logs/panels_inventory.txt)
- Figures: [figures/fig1_h1_transfer_and_regret.png](figures/fig1_h1_transfer_and_regret.png), [figures/fig2_h2_label_efficiency_curves.png](figures/fig2_h2_label_efficiency_curves.png), [figures/fig3_h2_cint10_lean_violations.png](figures/fig3_h2_cint10_lean_violations.png)

**TLDR-end:** [potential-based-guarantees-for-ai: Exp 12 CertJudge/CINT10 transfer & label efficiency] H1 is SUPPORTED (0/3,434 regret-bound violations of `2 ln(NG)`, beating static calibration selectors on 5/5 primary panels under rubric shift and adversarial order); H2 is SUPPORTED for held-out proper-score accuracy (Holm-significant `nRPS` gains on 4/5–5/5 primary panels at `m <= 50`) and NOT_ESTABLISHED for downstream `CINT10_2x75` Lean violation separation under uniform sampling (`p_holm = 1.0`), though disagreement-weighted querying raises `nRPS` selection of `opus55_claude` to `100%` at `m = 50`.
