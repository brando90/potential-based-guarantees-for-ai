# Experiment 07 Results: Judges as Experts — Regret Curves vs. $2\ln N$ and Label-Free Ambiguity Audit of Mixing Gain

**As of:** 12-26-2026 (PT; updated for QA finding `M12`: strict calibration/held-out separation preserved inside every task-cluster bootstrap draw)
**Experiment folder:** `experiments/07_moj_regret_and_ambiguity_start_14Dec2026/`
**Protocol:** [PROTOCOL.md](PROTOCOL.md) (locked 12-14-2026 10:19 PST)
**Compute & seed:** Local Mac CPU (`$0.00` API spend), Python 3.11.6, deterministic `SEED=20261214`, `100` random permutations (E1), `3,000` random subsets/Dirichlet weightings per panel (E2), `2,000` task-clustered bootstrap draws (`n_tasks = 25` clusters per panel), Holm-Bonferroni correction across panels, smallest effect size of interest (`SESOI`) = `0.005` normalized Ranked Probability Score (`nRPS`).
**Verification:** `pytest` suite [tests/test_exp07.py](tests/test_exp07.py) — **9/9 passed** ([logs/tests.txt](logs/tests.txt)); ambiguity identity verified to $\le 1.53 \times 10^{-15}$ (`< 1e-12`) across all 6 panels; $\eta = 1/2$ mixability slack $\le 10^{-12}$ on every round of every panel.

---

## Executive Verdicts (Pre-Registered Gates)

- **E1 (Exponential Weights Algorithm `EWA` regret vs. $2\ln N$ and per-item gap at $T \le 250$):** **PARTIALLY SUPPORTED** (numerically checked).
  - **Sub-gate E1a ($\mathrm{Reg}_T^J < 2\ln N$ on all panels, both $\eta \in \{0.5, \sqrt{8\ln N/T}\}$, random and adversarial orders):** **SUPPORTED (6/6 panels; 4/4 primary, 2/2 diagnostic).** Worst-case observed EWA ($\eta = 0.5$) cumulative regret is `44.0%` of $2\ln N$ on `CJ96_openweight_72x249` (`3.766 / 8.553`), `10.7%` on `CJ84_llm_46x100` (`0.816 / 7.657`), and **negative** (EWA beats the hindsight best single judge) on `CJ86_frontier_6x100` (`-0.095`), `TTJ28_new_7x100` (`-0.102`), and `CINT10_Rv1_3x60` (`-1.013`).
  - **Sub-gate E1b (Per-item gap at $T \le 250 \ge 10^{-2}$):** **SUPPORTED (6/6)** for the **worst-case theoretical bound** $2\ln N / T$ (`0.0344` to `0.0766`), but **NOT_SUPPORTED (1/6)** for **observed** EWA ($\eta=0.5$) per-item regret $\mathrm{Reg}_T^J / T$ (only `CJ96_openweight_72x249` reaches `0.0151 >= 0.01`; `CJ84_llm_46x100` peaks at `0.0082`, and the small panels are negative). Hindsight optimal convex mixture gain $G_T / T$ on all 4 primary panels is `0.0033` to `0.0056` nRPS — right at `SESOI = 0.005` — and held-out 5-fold task-cross-validated (`5-fold CV`) online-to-batch EWA $\bar{w}$ does not reliably beat the best single judge on any primary panel.
- **E2 (Label-free diversity minus few-label spread $D(w) - \hat{S}_m(w)$ predicting realized mixing gain):** **CONDITIONALLY SUPPORTED** (numerically checked).
  - **Ambiguity identity (T5):** **EXACTLY VERIFIED** ($\max |\bar{L}(p(w)) - (\sum_i w_i \bar{L}(i) - D(w))| \le 1.53 \times 10^{-15}$ across all 6 panels; `100.0%` sign-rule accuracy with oracle $S$).
  - **Few-label gate at $m = 25$ labels (Spearman $\rho \ge 0.7$ with 95% task-clustered bootstrap CI excluding `0.3` and sign-rule accuracy $\ge 80\%$; only diversity $D$ is label-free and calibration/held-out separation is preserved inside every bootstrap draw):**
    - **SUPPORTED** on large heterogeneous pools: `CJ84_llm_46x100` ($\rho = 0.943$ `[0.867, 0.980]`, Holm $p = 0.0030$, sign accuracy `99.0%` `[97.4%, 99.6%]`) and `CJ96_openweight_72x249` ($\rho = 0.868$ `[0.621, 0.966]`, Holm $p = 0.0030$, sign accuracy `98.7%` `[96.9%, 99.5%]`).
    - **BORDERLINE / SUPPORTED at $m=50$** on `TTJ28_new_7x100` ($m=25$: $\rho = 0.814$ `[0.363, 0.968]`, Holm $p = 0.0600$, accuracy `78.2%` `[43.7%, 93.5%]`; $m=50$: $\rho = 0.869$ `[0.604, 0.978]`, Holm $p = 0.0100$, accuracy `80.8%` `[54.4%, 94.6%]`).
    - **NOT_SUPPORTED** on the tightly clustered frontier-only panel `CJ86_frontier_6x100` ($m=25$: $\rho = 0.629$ `[0.233, 0.955]`, Holm $p = 0.0890$, accuracy `63.2%` `[39.8%, 92.7%]`; $m=50$: $\rho = 0.707$ `[0.340, 0.962]`, accuracy `67.2%`) and on the two `DIAGNOSTIC ONLY` `R_v1` panels (`TTJ28_Rv1_old_11x75`: $\rho = 0.764$ `[0.416, 0.936]`, accuracy `68.2%` `[45.9%, 91.6%]`; `CINT10_Rv1_3x60`: $\rho = 0.498$ `[-0.083, 0.967]`, Holm $p = 0.2104$, accuracy `77.5%` `[24.2%, 97.2%]`).
  - **Why the split happens (labels needed for $\pm 0.002$ spread precision):** Estimating $S(w)$ to $\pm 0.002$ at 95% confidence requires a median of `511` (`CJ86`) to `7,854` (`CJ96`) labels (50% error: `61` to `931` labels). On heterogeneous pools, $|D - S| \gg 0.01$, so noisy $\hat{S}_{25}$ still gets the sign right `99%` of the time and prevents `-0.05` nRPS mixing damage; on homogeneous frontier pools, $|D - S| \sim 0.002$, so $\pm 0.003$ estimation noise flips the sign.

---

## 1. Discovered Multi-Judge Forecast Panels (Read-Only In-Place)

Full provenance, judge lists, and source file paths are recorded in [logs/panels.txt](logs/panels.txt) and [logs/panels_manifest.json](logs/panels_manifest.json). All panels use $K = 6$ ordinal rating classes (`0..5`) and `25` task clusters. `/Users/brandomiranda/Putnam2024-Evals/` contained only problem statements and raw solution generations (0 cached judge forecast files).

| Panel | Status | Target | Judges $N$ | Items $T$ | Task Clusters | Mean Ratings/Item | Source |
|---|---|---|---:|---:|---:|---:|---|
| `CJ84_llm_46x100` | **PRIMARY** (fresh) | Human ratings | 46 | 100 | 25 | 3.16 | `cert-judge` Exp 84 (`predictions.npz`, 46 LLM raw setups) + Exp 72 live ratings |
| `CJ86_frontier_6x100` | **PRIMARY** (fresh) | Human ratings | 6 | 100 | 25 | 3.16 | `cert-judge` Exp 86 (6 complete frontier `probs` JSONLs) + Exp 72 live ratings |
| `TTJ28_new_7x100` | **PRIMARY** (fresh) | Human ratings | 7 | 100 | 25 | 2.50 | `trustworthy-theorem-judges` Exp 28 (3 H4 frontier + 2 Qwen3 logit + 2 H2) + `human_ratings_new` |
| `CJ96_openweight_72x249` | **PRIMARY** (non-`R_v1`) | Frontier panel `F` | 72 | 249 | 25 | 10.45 | `cert-judge` Exp 96 (`forecasts_F_all_groups.npz`, 12 models × 6 prompts) |
| `TTJ28_Rv1_old_11x75` | **DIAGNOSTIC ONLY** (`R_v1`) | Human ratings | 11 | 75 | 25 | 2.60 | `trustworthy-theorem-judges` Exp 28 (11 multi-family judges) + `human_ratings_old` (`R_v1`) |
| `CINT10_Rv1_3x60` | **DIAGNOSTIC ONLY** (`R_v1`) | Human ratings | 3 | 60 | 25 | 2.60 | `correlation-is-not-trust` Exp 10 (Astra, Opus 5.5, Grok 4.7) + `R_v1` ratings |

---

## 2. Metric Definitions

- **Expected Normalized Ranked Probability Score (`nRPS`, range `[0, 1]`, lower is better):** For forecast $q \in \Delta_6$ and empirical rating distribution $y \in \Delta_6$ with cumulative vectors $F(q)_k = \sum_{j \le k} q_j$ ($k \in \{0,\dots,4\}$),
  $$\ell(q, y) = \sum_{r=0}^{5} y_r \cdot \frac{1}{5}\bigl\|F(q) - \mathbf{1}_r\bigr\|_2^2 = \frac{1}{5}\bigl\|F(q) - F(y)\bigr\|_2^2 + \frac{1}{5}\sum_{k=0}^{4} F(y)_k(1 - F(y)_k).$$
- **Cumulative regret to best single judge:** $\mathrm{Reg}_T^J = \sum_{t=1}^T \ell(p_t(w_t), y_t) - \min_{i \in [N]} \sum_{t=1}^T \ell(q_{t,i}, y_t)$.
- **Hindsight mixing gain (positive = mixture beats best single judge):** $G_T / T = \min_i \bar{L}(i) - \min_{w \in \Delta_N} \bar{L}(p(w))$.
- **Held-out difference order:** `EWA0.5 - Best1` in 5-fold task-CV (negative = EWA improves over best single judge; positive = EWA is worse).

---

## 3. E1 Results: Regret Curves vs. $2\ln N$ and Online-to-Batch Mixtures

Full table: [logs/e1_table.csv](logs/e1_table.csv) and [logs/e1_summary.json](logs/e1_summary.json).

### 3.1 Cumulative Regret $\mathrm{Reg}_T^J$ vs. $2\ln N$ and Per-Item Gap at $T \le 250$

| Panel | $N$ | $T$ | $2\ln N$ | EWA(0.5) Rand Mean | EWA(0.5) Worst Adv (Order) | Max % of $2\ln N$ | EWA($\eta_{\text{ada}}$) Worst Adv | Uniform Rand Mean | Bound $2\ln N / T$ | Obs Max $\mathrm{Reg}_T^J / T$ | $T_{0.01}$ (Obs / Bound) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `CJ84_llm_46x100` | 46 | 100 | 7.657 | 0.642 | 0.816 (`adv_diff_desc`) | 10.7% | 0.728 | 4.982 | 0.0766 | 0.0082 | 76 / 766 |
| `CJ86_frontier_6x100` | 6 | 100 | 3.584 | -0.137 | -0.095 (`adv_best_worst`) | -2.6% | -0.087 | -0.051 | 0.0358 | -0.0009 | 2 / 359 |
| `TTJ28_new_7x100` | 7 | 100 | 3.892 | -0.146 | -0.102 (`adv_diff_desc`) | -2.2% | -0.089 | 0.471 | 0.0389 | -0.0009 | 5 / 390 |
| `CJ96_openweight_72x249` | 72 | 249 | 8.553 | 3.380 | 3.707 (`adv_best_worst`) | 44.0% | 5.270 | 15.013 | 0.0344 | 0.0151 | >249 / 856 |
| `TTJ28_Rv1_old_11x75` [DIAG] | 11 | 75 | 4.796 | -0.142 | 0.427 (`adv_task_file`) | 8.9% | 0.427 | -0.166 | 0.0639 | 0.0057 | 8 / 480 |
| `CINT10_Rv1_3x60` [DIAG] | 3 | 60 | 2.197 | -1.011 | -1.013 (`adv_task_file`) | -43.1% | -1.026 | -1.057 | 0.0366 | -0.0158 | 1 / 220 |

### 3.2 Online-to-Batch Held-Out 5-Fold Task-CV nRPS vs. Best Single Judge and Hindsight Optimal Mixture

| Panel | Best Single (Full) | Hindsight Opt Mix $w^*$ (`nnz`) | Hindsight Gain $G_T/T$ [95% Task-Boot CI] | 5-Fold CV Best Single | 5-Fold CV EWA(0.5) $\bar{w}$ | 5-Fold CV Uniform | 5-Fold CV `EWA0.5 - Best1` [95% CI] | 5-Fold CV `QP - Best1` [95% CI] |
|---|---:|---:|---|---:|---:|---:|---|---|
| `CJ84_llm_46x100` | 0.0379 (`h4_agy_argon`) | 0.0323 (`5`) | +0.0056 `[+0.0010, +0.0103]` | 0.0405 | 0.0434 | 0.0877 | +0.0029 `[-0.0043, +0.0098]` | -0.0069 `[-0.0118, -0.0026]` |
| `CJ86_frontier_6x100` | 0.0383 (`C01_astra_PF`) | 0.0335 (`3`) | +0.0048 `[+0.0000, +0.0105]` | 0.0422 | 0.0371 | 0.0378 | -0.0051 `[-0.0124, +0.0019]` | -0.0082 `[-0.0135, -0.0030]` |
| `TTJ28_new_7x100` | 0.0342 (`h4_agy_argon`) | 0.0309 (`4`) | +0.0033 `[-0.0000, +0.0069]` | 0.0342 | 0.0331 | 0.0389 | -0.0011 `[-0.0059, +0.0034]` | -0.0020 `[-0.0056, +0.0017]` |
| `CJ96_openweight_72x249` | 0.0920 (`qwen36_27b\|H0`) | 0.0887 (`6`) | +0.0033 `[+0.0002, +0.0068]` | 0.0920 | 0.1052 | 0.1523 | +0.0132 `[+0.0059, +0.0209]` | -0.0011 `[-0.0039, +0.0014]` |
| `TTJ28_Rv1_old_11x75` [DIAG] | 0.1307 (`h4_agy_opus`) | 0.1089 (`5`) | +0.0219 `[+0.0028, +0.0407]` | 0.1339 | 0.1308 | 0.1285 | -0.0031 `[-0.0119, +0.0062]` | -0.0168 `[-0.0353, +0.0025]` |
| `CINT10_Rv1_3x60` [DIAG] | 0.1887 (`grok47_cli`) | 0.1699 (`3`) | +0.0188 `[+0.0052, +0.0333]` | 0.2080 | 0.1718 | 0.1711 | -0.0362 `[-0.0720, -0.0093]` | -0.0354 `[-0.0717, -0.0082]` |

![E1 Regret Curves](plots/e1_regret_curves.png)
![E1 Per-Item Gap and Mixtures](plots/e1_per_item_gap_and_mixtures.png)

**E1 Key Takeaways (numerically checked):**
1. **Constant-regret guarantee holds universally with large slack:** EWA ($\eta = 0.5$) satisfies $\mathrm{Reg}_T^J < 2\ln N$ across all 6 panels, all 100 random permutations, and all 4 adversarial orders (including task-file clustering and best-judge-worst-first), while the uniform pool suffers linear regret up to `15.01` (`CJ96`) and `4.98` (`CJ84`).
2. **Small mixing headroom on fresh panels:** Across all 4 primary panels, the oracle hindsight convex mixture gain $G_T / T$ is only `0.0033`–`0.0056` nRPS, right around `SESOI = 0.005` — closely reproducing the small $10^{-3}$-scale effects in Mixture-of-Graders (`MoG`) Exp 06/07. Interestingly, on `CJ84` and `CJ86`, direct held-out simplex QP (`cv5_qp_minus_best1` = `-0.0069` and `-0.0082`) outperforms EWA's online-to-batch $\bar{w}$ (`+0.0029` and `-0.0051`) because EWA targets the best single judge rather than the optimal convex combination.

---

## 4. E2 Results: Ambiguity Audit Across 3,000 Judge Subsets/Weightings per Panel

Full table across $m \in \{10, 25, 50\}$: [logs/e2_table.csv](logs/e2_table.csv) and [logs/e2_summary.json](logs/e2_summary.json).

### 4.1 Few-Label Prediction ($m = 25$ Labeled Items for $\hat{S}_{25}$, Label-Free $D$ Across All $T$ Items)

> **Bootstrap separation note (QA `M12`):** Only forecast diversity $D(w)$ is label-free (computed over all items in each bootstrap replicate). Calibration spread $\hat{S}_m(w)$ is estimated strictly on $m$ calibration items, and realized mixing gain is evaluated strictly on the disjoint remaining held-out items inside every one of the `2,000` task-clustered bootstrap draws—matching the held-out $T - m$ point-estimate target.

| Panel | Max Identity Err | % Subsets w/ Gain > 0 | Held-Out $\rho$ (`m=25`) | Task-Boot 95% CI ($\rho$) | Holm $p$ ($\rho \le 0.3$) | Held-Out Sign Acc (`m=25`) | Task-Boot 95% CI (Acc) | Rule Gain vs. Always-Mix Gain (nRPS) | Labels $m$ for $\pm 0.002$ (50% / 95% CI) | E2 Gate (`m=25`) |
|---|---:|---:|---:|---|---:|---:|---|---|---:|---|
| `CJ84_llm_46x100` | `3.1e-16` | 1.1% | **0.943** | `[0.867, 0.980]` | 0.0030 | **99.0%** | `[97.4%, 99.6%]` | `-0.00002` vs. `-0.05187` | 406 / 3,425 | **SUPPORTED** |
| `CJ86_frontier_6x100` | `4.2e-17` | 54.2% | 0.629 | `[0.233, 0.955]` | 0.0890 | 63.2% | `[39.8%, 92.7%]` | `+0.00030` vs. `-0.00095` | 61 / 511 | **NOT_SUPPORTED** |
| `TTJ28_new_7x100` | `4.2e-17` | 22.2% | **0.814** | `[0.363, 0.968]` | 0.0600 | 78.2% | `[43.7%, 93.5%]` | `-0.00029` vs. `-0.01131` | 200 / 1,683 | **BORDERLINE** (`SUPPORTED` at `m=50`) |
| `CJ96_openweight_72x249` | `1.5e-15` | 0.6% | **0.868** | `[0.621, 0.966]` | 0.0030 | **98.7%** | `[96.9%, 99.5%]` | `-0.00009` vs. `-0.04991` | 931 / 7,854 | **SUPPORTED** |
| `TTJ28_Rv1_old_11x75` [DIAG] | `2.2e-16` | 52.0% | **0.764** | `[0.416, 0.936]` | 0.0360 | 68.2% | `[45.9%, 91.6%]` | `+0.00535` vs. `-0.00021` | 619 / 5,225 | **NOT_SUPPORTED** (Acc < 80%) |
| `CINT10_Rv1_3x60` [DIAG] | `2.8e-17` | 91.4% | 0.498 | `[-0.083, 0.967]` | 0.2104 | 77.5% | `[24.2%, 97.2%]` | `+0.00870` vs. `+0.00979` | 558 / 4,705 | **NOT_SUPPORTED** |

### 4.2 Sensitivity Across Label Budgets $m \in \{10, 25, 50\}$ (Held-Out Spearman $\rho$ / Sign-Rule Accuracy / $\text{MAE}(\hat{S}_m)$)

| Panel | $m = 10$ | $m = 25$ | $m = 50$ | Exact $S$ ($m = T$) |
|---|---|---|---|---|
| `CJ84_llm_46x100` | `0.891` / `98.4%` / `0.0157` | `0.943` / `99.0%` / `0.0093` | `0.959` / `99.2%` / `0.0051` | `1.000` / `100.0%` / `0.0000` |
| `CJ86_frontier_6x100` | `0.514` / `58.7%` / `0.0047` | `0.629` / `63.2%` / `0.0029` | `0.707` / `67.2%` / `0.0016` | `1.000` / `100.0%` / `0.0000` |
| `TTJ28_new_7x100` | `0.679` / `72.7%` / `0.0105` | `0.814` / `78.2%` / `0.0057` | `0.869` / `80.8%` / `0.0033` | `1.000` / `100.0%` / `0.0000` |
| `CJ96_openweight_72x249` | `0.763` / `98.6%` / `0.0190` | `0.868` / `98.7%` / `0.0126` | `0.926` / `98.9%` / `0.0091` | `1.000` / `100.0%` / `0.0000` |
| `TTJ28_Rv1_old_11x75` [DIAG] | `0.599` / `62.8%` / `0.0194` | `0.765` / `68.2%` / `0.0103` | `0.767` / `69.5%` / `0.0051` | `1.000` / `100.0%` / `0.0000` |
| `CINT10_Rv1_3x60` [DIAG] | `0.412` / `68.8%` / `0.0125` | `0.498` / `77.5%` / `0.0071` | `0.417` / `69.6%` / `0.0028` | `1.000` / `100.0%` / `0.0000` |

![E2 Ambiguity Audit](plots/e2_ambiguity_audit.png)

---

## 5. Limitations and Scope

1. **No Putnam judge-forecast cache on disk:** `/Users/brandomiranda/Putnam2024-Evals/` contains only problem definitions and solution generations, not cached per-judge forecasts; all primary results therefore come from VeriBench `cert-judge` and `trustworthy-theorem-judges` panels.
2. **Proxy target on `CJ96_openweight_72x249`:** Its target `F` is a frontier-panel distribution rather than human ratings; the three other primary panels (`CJ84`, `CJ86`, `TTJ28_new`) use live human ratings.
3. **`R_v1` diagnostic-only splits:** `TTJ28_Rv1_old_11x75` and `CINT10_Rv1_3x60` reuse the previously seen `R_v1` human ratings and are reported strictly as `DIAGNOSTIC ONLY`.
4. **Online-to-batch vs. convex-hull regret:** EWA competes with the best *single* judge (T4); competing online with the best *convex mixture* $w^*$ requires an online Newton / exponentiated-gradient step over the simplex.

**TLDR-end:** [potential-based-guarantees-for-ai: exp07-moj-regret-ambiguity] E1 PARTIALLY SUPPORTED (EWA regret `< 2 ln N` on 6/6 panels and theoretical `2 ln N / T >= 1e-2` on 6/6, but observed per-item regret `< 1e-2` on 5/6 panels); E2 CONDITIONALLY SUPPORTED (ambiguity identity exact `< 1e-15`; `"mix iff D > S_hat"` reaches `98.7–99.0%` accuracy and $\rho = 0.87–0.94$ at `m=25` on heterogeneous pools `CJ84`/`CJ96`, but drops to `63.2%` on tight frontier-only `CJ86` where `|D - S| ~ 0.002` requires `~61–511` labels); 9/9 pytest passed.
