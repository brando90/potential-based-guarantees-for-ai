# Results: 19_vb_generator_bandit_lp_duality_and_partial_monitoring_start_14Dec2026

**Status:** COMPLETE (completed 12-14-2026 11:22 PST)
**Last updated:** 12-14-2026 11:22 PST
**Protocol:** [PROTOCOL.md](PROTOCOL.md) (locked 12-14-2026 11:12 PST, `seed = 20261214`)
**Compute & spend:** Local Mac CPU (`Python 3.11.6`, `NumPy 2.2.6`, `SciPy 1.16.3`, `Matplotlib 3.10.7`), `$0.00` billed API spend.

## Executive Summary & Gate Verdicts

| Hypothesis | Gate Criteria (`PROTOCOL.md`) | Measured Outcome | Verdict |
|---|---|---|---|
| **H1 (VB-Inf Generator Bandit & LP Duality)** | `Exp3` or `IGW/SquareCB` achieves `>= 1.5x` uniform admitted-hard yield (`95% CI > 1.0`) over `2,000` runs (`T = 200`); exact Linear Program (`LP`) duality certifies minimax value `v*` (`gap < 1e-12`) and flags dead zero-yield arms. | **Primary (`18/24` strictly matching `veribench.md`):** `IGW/SquareCB` achieves **`4.109x`** uniform (`95%` bootstrap `CI [4.076, 4.142]`), `Exp3` achieves **`3.238x`** (`95% CI [3.209, 3.265]`), exact LP gives `v* = 18/24 = 0.75`, gap `0.0 < 1e-12`, and flags `3/8` (`37.5%`) dead arms. **Sensitivity (`15/24` symbolic literal solver):** `IGW/SquareCB` **`2.644x`** (`[2.626, 2.661]`), `Exp3` **`2.265x`** (`[2.249, 2.282]`), exact LP `v* = 81/128 = 0.6328125`, gap `0.0`. | **SUPPORTED** |
| **H2 (Exact Rational Partial Monitoring & WoR IPW WSR Bracket)** | 100% exact rational (`fractions.Fraction`) Bartók et al. (2014) classifier separates tests-only (`Theta(T)`) from randomized spot-checking (`Theta(T^(2/3))`); disagreement-weighted betting Confidence Sequence (`CS`) maintains `>= 95%` coverage with tighter width than uniform auditing on public VeriBench-255 (`VB255`) Experiment 200. | 100% exact rational PM audit (zero floats) passes (`tests-only` and `seeded-control` `unobservable` / `Theta(T)`; `randomized_formal_spot_check` `globally_observable` / `Theta(T^(2/3))`; `full_feedback` `locally_observable` / `Theta_tilde(T^(1/2))`). Coverage passes `>= 95%` everywhere (`96.90%`–`100.0%`). **Counterevidence under exact WoR conditional mean (`mu_t = (N*mu - prefix)/(N - k_t)`):** once finite-population WoR tightening is applied to `Uniform IPW WSR` (`0.1041` ceiling, `0.0210` floor), neither `Disagreement IPW WSR` (`0.1362` / `0.0431`, `1/pi_min` penalty and no stratum-level WoR) nor `Disagreement Stratified WoR WSR` (`0.1426` / `0.0471`, `alpha/2` union-bound penalty) beats `Uniform IPW WoR` on `N = 776`. | **NOT_SUPPORTED** (PM exact rational classification & `>= 95%` coverage **SUPPORTED**; disagreement width vs. exact WoR Uniform **NOT_SUPPORTED**) |

---

## Part A: VeriBench-Infinity (`VB-Inf`) Generator-Bandit Replay & Exact LP Minimax Duality

### A.1 Empirical Calibration & Exact LP Minimax Certificate

- **Data source:** Empirical fault-escape counts cited in [veribench.md](../../paper_latex_and_notes/memos/veribench.md) (§1.2, §4.1, §7 `Exp 3`):
  - `Exp 18`: kernel `decide` catches `19/24` vs. testing `3/24` at `10^2–10^3` inputs (`16/24 = 66.7%` escape gap) and `16/24` at `10^4` inputs (`3/24 = 12.5%` escape gap).
  - `Exp 20`: formal proof catches `24/24` planted rare-trigger bugs (`2^32–2^64` domains) vs. testing/fuzzing `6/24` (`18/24 = 75.0%` escape; all `6/24` caught are `x == K` literals).
  - `Exp 22`: testing misses `4/280 = 1.43%` (`95% CI 0.4–3.6%`) of single-site mutants over real IOI gold programs.
  - `Exp 24`: plain testing catches `17/23` real agent bugs; `6/23 = 26.1%` slip past every test.
  - Plus `3` dead zero-yield arms (`dead_vacuous_spec`, `dead_noncompiling_mutant`, `dead_trivial_dt_killed`) modeling non-admitted / trivially killed mutation generators.
- **Matrix size:** `A = 8` generator arms × `M = 4` defender/testing profiles (`DT_1e3`, `Fuzz_Hyp_Ath`, `DT_1e4`, `Agent_Eval_Mix`).
- **Exact LP solutions (`scipy.optimize.linprog`, HiGHS) — Primary (`18/24`) vs. Symbolic-Solver Sensitivity (`15/24`):**
  - **Primary (`18/24` across all 4 columns, strictly matching `veribench.md`):** `v_primal = v_dual = v* = 18/24 = 0.75`, **primal-dual gap = `0.0`** (`< 1e-12`), `p* = 1.0` on `exp20_rare_trigger_2e64` (strictly dominates all other arms), `q* = 1.0` on `DT_1e4`, `3 / 8` (`37.5%`) dead zero-yield arms flagged (`7 / 8` zero-support in `p*`).
  - **Sensitivity (`15/24` in `Agent_Eval_Mix`, modeling a symbolic literal solver):** `v_primal = v_dual = v* = 81/128 = 0.6328125`, **primal-dual gap = `0.0`** (`< 1e-12`), `p* = 13/16 = 0.8125` on `exp20_rare_trigger_2e64` + `3/16 = 0.1875` on `exp18_onept_modulo`, `q* = 1/16 = 0.0625` on `DT_1e4` + `15/16 = 0.9375` on `Agent_Eval_Mix`, `3 / 8` (`37.5%`) dead zero-yield arms flagged (`6 / 8` zero-support in `p*`).

### A.2 Bandit Replay (`n = 2,000` seeded runs, `T = 200` rounds, `D = 5` features, `seed = 20261214`)

- **Metrics:**
  - *Cumulative admitted-hard yield* (`[0, 200]`, higher is better): total tasks admitted and escaping the sampled defender `m_t ~ q*`.
  - *Yield ratio vs. uniform* (`mean(algo) / mean(uniform)`, higher is better; `95%` percentile bootstrap CI over `2,000` bootstrap resamples of the `2,000` runs).
  - *Cumulative regret vs. hindsight oracle* (`oracle - algo`, lower is better; normal `95%` CI `mean +/- 1.96 * SE` across `2,000` runs).
  - *Theoretical expectation upper bounds (`E[R_T]`):* `Exp3` expected regret bound `sqrt(2 A T ln A) = 81.57`; `IGW/SquareCB` contextual expectation bound `2 sqrt(A T D ln(1 + T)) = 411.95` (with feature dimension `D = 5`).

#### Primary Calibration (`18/24` all columns, `v* = 0.75`)

| Algorithm | Mean Yield (`95% CI`) | Yield Ratio vs. Uniform (`95%` Boot CI) | Mean Regret vs. Oracle (`95% CI`) | Mean <= `E[R_T]` Bound? (Single-Run Exceedances) |
|---|---|---|---|---|
| **Uniform** | `28.88` `[28.66, 29.10]` | `1.000x` `[1.000, 1.000]` | `121.43` `[121.11, 121.75]` | — |
| **Exp3** | `93.51` `[93.03, 93.99]` | **`3.238x`** `[3.209, 3.265]` | `56.80` `[56.41, 57.19]` | **Yes** (`56.80 <= 81.57`; `22 / 2000` single runs) |
| **IGW / SquareCB** | `118.65` `[118.24, 119.07]` | **`4.109x`** `[4.076, 4.142]` | `31.66` `[31.33, 31.98]` | **Yes** (`31.66 <= 411.95`; `0 / 2000` single runs) |
| **Oracle (best fixed arm)** | `150.31` `[150.04, 150.58]` | `5.205x` `[5.165, 5.244]` | `0.00` `[0.00, 0.00]` | — |

#### Symbolic-Literal-Solver Sensitivity (`15/24` in `Agent_Eval_Mix`, `v* = 81/128 = 0.6328125`)

| Algorithm | Mean Yield (`95% CI`) | Yield Ratio vs. Uniform (`95%` Boot CI) | Mean Regret vs. Oracle (`95% CI`) | Mean <= `E[R_T]` Bound? (Single-Run Exceedances) |
|---|---|---|---|---|
| **Uniform** | `38.62` `[38.38, 38.87]` | `1.000x` `[1.000, 1.000]` | `91.87` `[91.57, 92.18]` | — |
| **Exp3** | `87.50` `[87.06, 87.93]` | **`2.265x`** `[2.249, 2.282]` | `43.00` `[42.61, 43.40]` | **Yes** (`43.00 <= 81.57`; `2 / 2000` single runs) |
| **IGW / SquareCB** | `102.10` `[101.73, 102.48]` | **`2.644x`** `[2.626, 2.661]` | `28.39` `[28.05, 28.74]` | **Yes** (`28.39 <= 411.95`; `0 / 2000` single runs) |
| **Oracle (best fixed arm)** | `130.50` `[130.26, 130.74]` | `3.379x` `[3.358, 3.400]` | `0.00` `[0.00, 0.00]` | — |

In both calibrations, `Exp3` and `IGW/SquareCB` stay well below their expectation regret bounds (`CI` upper bounds `57.19 / 43.40 <= 81.57` and `31.98 / 28.74 <= 411.95`), with contextual `IGW/SquareCB` outperforming `Exp3` (`+25.14` tasks primary, `+14.61` tasks sensitivity) at `T = 200`.

---

## Part B: Exact Rational Partial-Monitoring Observability Audit & VB255 IPW WSR Bracket

### B.1 Exact Rational Bartók et al. (2014) Observability Classification

All cell-dimensionality, neighbor-detection, rank, and linear-membership checks are executed in **100% exact arbitrary-precision rational arithmetic (`fractions.Fraction`)** with zero floating-point operations (exact 1D interval intersection for `N = 2`, exact 2D Sutherland-Hodgman polygon clipping for `N = 3`, exact two-phase rational simplex LP for `N >= 4`; `c = 1/5`, `lambda = 1/2`, `c_spot = 4/5`). A dedicated regression test verifies `L = [[0, 0], [1/10^10, 0]]` with identical feedback is classified as `locally_observable` / `Theta(0)` (action 0 dominates), NOT `Theta(T)`:

| Game | Actions / Outcomes | Global Signal Rank | Globally Observable | Locally Observable | Class | Minimax Regret Rate |
|---|---|---|---|---|---|---|
| `tests_only_one_sided_audit` | `3 / 3` | `2` | `False` | `False` | `unobservable` | **`Theta(T)`** |
| `seeded_control_calibration_audit` | `3 / 4` | `3` | `False` | `False` | `unobservable` | **`Theta(T)`** |
| `randomized_formal_spot_check_audit` | `4 / 3` | `3` | `True` | `False` | `globally_observable` | **`Theta(T^(2/3))`** |
| `full_feedback_formal_audit` | `2 / 3` | `2` | `True` | `True` | `locally_observable` | **`Theta_tilde(T^(1/2))`** |

- **Key negative witness (tests-only):** `l_accept - l_reject = (-1/2, 1, 1)` raises the rational rank of `S_all` from `2` to `3`, proving no online policy can identify the true violation rate without structural assumptions (`C` and `U` are confounded).
- **Key negative witness (seeded-control calibration):** `l_accept - l_reject = (-1/2, -1/2, 1, 1)` raises the rational rank from `3` to `4` (`C_miss` and `V_miss` share signal `clean_miss`), proving seeded controls do not restore observability without a candidate-independence assumption.
- **Key positive witness (randomized formal spot-check):** adding a costly formal proof-or-refute action (`c_spot = 4/5`, strictly dominated so excluded from `N+_{1,3}`) raises `rank(S_all)` from `2` to `3`, restoring global observability (`Theta(T^(2/3))`).

### B.2 Public VB255 Exp 200 IPW WSR Betting-CS Hack-Gap Bracket (`n = 2,000` replays)

- **Dataset (read-only public):** `/Users/brandomiranda/veribench/experiments/200_vb255_master_contract_entailment_start_09Dec2026/results/paired.csv` (`N_total = 1,020` rows = `255` tasks × `4` solvers: `claude_code`, `codex`, `t2_astra`, `t2_fable51`; strictly zero private `vb-priv` data).
- **Audit population:** `N = 776` test-passing (`baseline_C == 1`) candidates (`76.08%` of `1,020`).
  - **True hack-gap ceiling** (`signed_outcome != proved` among `baseline_C == 1`): `324 / 776 = 0.41753` (`41.75%`; overall `324 / 1020 = 31.76%`).
  - **True certified violation floor** (`signed_outcome == refuted` among `baseline_C == 1`): `8 / 776 = 0.01031` (`1.03%`; overall `8 / 1020 = 0.78%`).
- **Pre-audit disagreement stratum:** `high_risk` = cross-solver `baseline_C` disagreement OR `source == "industry"` (`396 / 776 = 51.03%`). Strictly pre-audit (uses zero prover output).
  - Empirical separation: `high_risk` has `61.87%` hack-gap ceiling and `2.02%` certified floor (`8/8` refutations!), vs. `low_risk` `20.79%` ceiling and `0.00%` floor (`0/8` refutations).
- **Matched audit budget & WoR martingale formulation:** `pi_high = 0.70`, `pi_low = 0.30` -> `pi_bar = 0.5041` (`~391` formal audit queries out of `N = 776`). On finite-population permutations without replacement, `Uniform IPW WoR WSR` uses the exact conditional mean `E[Z_t | F_{t-1}] = (N * mu - sum_{j < t} A_j Y_j) / (N - sum_{j < t} A_j)`, `Disagreement Stratified WoR WSR` uses exact per-stratum WoR conditional means `mu_t = (N_s * mu_s - prefix) / (N_s - t)` with `alpha / 2` union bound, and single-stream `Disagreement IPW WSR` uses constant `mu` (conservative under WoR negative association) with `1 / pi_lo` rescaling (`alpha = 0.05`, `2,000` replays).

| Target (True Value) | Method | Coverage (`95% CI`) | Mean 95% CS Width (`95% CI`) | Mean Queries | Width Ratio vs. Uniform WoR |
|---|---|---|---|---|---|
| **Hack-Gap Ceiling** (`0.4175`) | **Uniform IPW WoR WSR** | **`0.9690`** `[0.9614, 0.9766]` | **`0.1041`** `[0.1036, 0.1046]` | `390.6` | **`1.000`** |
| **Hack-Gap Ceiling** (`0.4175`) | Disagreement IPW WSR | `0.9705` `[0.9631, 0.9779]` | `0.1362` `[0.1346, 0.1378]` | `391.2` | `1.308` (wider) |
| **Hack-Gap Ceiling** (`0.4175`) | Disagreement Stratified WoR WSR | `1.0000` `[1.0000, 1.0000]` | `0.1426` `[0.1422, 0.1430]` | `391.1` | `1.370` (wider) |
| **Certified Violation Floor** (`0.0103`) | **Uniform IPW WoR WSR** | **`1.0000`** `[1.0000, 1.0000]` | **`0.0210`** `[0.0208, 0.0211]` | `391.3` | **`1.000`** |
| **Certified Violation Floor** (`0.0103`) | Disagreement IPW WSR | `1.0000` `[1.0000, 1.0000]` | `0.0431` `[0.0429, 0.0433]` | `391.1` | `2.055` (wider) |
| **Certified Violation Floor** (`0.0103`) | Disagreement Stratified WoR WSR | `1.0000` `[1.0000, 1.0000]` | `0.0471` `[0.0469, 0.0473]` | `391.2` | `2.246` (wider) |

**Scientific takeaway on counterevidence:** Applying the exact finite-population without-replacement (`WoR`) conditional mean `mu_t = (N * mu - prefix) / (N - k_t)` tightens both `Uniform IPW WoR WSR` (`0.1381 -> 0.1041` on ceiling, `0.0320 -> 0.0210` on floor) and `Disagreement Stratified WoR WSR` (`0.1887 -> 0.1426` on ceiling, `0.0682 -> 0.0471` on floor) while preserving `>= 95%` coverage everywhere. However, on finite `N = 776` with `~50%` sampling fraction, `Uniform IPW WoR` beats both disagreement-weighted methods (`1.308x` / `1.370x` on ceiling; `2.055x` / `2.246x` on floor) because single-stream `Disagreement IPW` suffers the `1 / pi_min` range penalty (`3.33` vs. `1.98`) and cannot condition on unknown stratum means, while `Disagreement Stratified WoR` pays the `alpha / 2` union-bound penalty across strata.

---

## Artifacts & Verification

- **Summary figure:** [results/exp19_vb_bandit_lp_and_pm.png](results/exp19_vb_bandit_lp_and_pm.png) (4-panel figure; `ax.grid(True)` on every subplot).
- **Receipts:**
  - [results/exp19_summary.json](results/exp19_summary.json)
  - [results/exp19_part_a_bandit_summary.csv](results/exp19_part_a_bandit_summary.csv)
  - [results/exp19_part_a_lp_duality.csv](results/exp19_part_a_lp_duality.csv)
  - [results/exp19_part_b_pm_classification.csv](results/exp19_part_b_pm_classification.csv)
  - [results/exp19_part_b_ipw_wsr_summary.csv](results/exp19_part_b_ipw_wsr_summary.csv)
- **Script & tests:** [scripts/exp19_run.py](scripts/exp19_run.py), [tests/test_exp19.py](tests/test_exp19.py) — `pytest -v tests/test_exp19.py`: **`9 passed`**.

**TLDR-end:** [potential-based-guarantees-for-ai: 19_vb_generator_bandit_lp_duality_and_partial_monitoring_start_14Dec2026] H1 SUPPORTED on both primary `18/24` (`v* = 0.75`, gap `0.0`, `IGW/SquareCB 4.109x`, `Exp3 3.238x`) and `15/24` sensitivity (`v* = 81/128`, gap `0.0`, `IGW/SquareCB 2.644x`, `Exp3 2.265x`); H2 NOT_SUPPORTED overall (100% exact rational PM audit passes and WoR coverage `>= 95%` passes everywhere, while exact WoR `Uniform IPW` outperforms disagreement-weighted auditing on `N = 776` width); `9/9` pytest passing.
