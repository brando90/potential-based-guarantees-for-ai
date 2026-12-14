# Results: 19_vb_generator_bandit_lp_duality_and_partial_monitoring_start_14Dec2026

**Status:** COMPLETE (completed 12-14-2026 11:22 PST)
**Last updated:** 12-14-2026 11:22 PST
**Protocol:** [PROTOCOL.md](PROTOCOL.md) (locked 12-14-2026 11:12 PST, `seed = 20261214`)
**Compute & spend:** Local Mac CPU (`Python 3.11.6`, `NumPy 2.2.6`, `SciPy 1.16.3`, `Matplotlib 3.10.7`), `$0.00` billed API spend.

## Executive Summary & Gate Verdicts

| Hypothesis | Gate Criteria (`PROTOCOL.md`) | Measured Outcome | Verdict |
|---|---|---|---|
| **H1 (VB-Inf Generator Bandit & LP Duality)** | `Exp3` or `IGW/SquareCB` achieves `>= 1.5x` uniform admitted-hard yield (`95% CI > 1.0`) over `2,000` runs (`T = 200`); exact Linear Program (`LP`) duality certifies minimax value `v*` (`gap < 1e-12`) and flags dead zero-yield arms. | `IGW/SquareCB` achieves **`2.644x`** uniform (`95%` bootstrap `CI [2.626, 2.661]`); `Exp3` achieves **`2.265x`** uniform (`95% CI [2.249, 2.282]`). Exact LP gives `v* = 81/128 = 0.6328125`, primal-dual gap `0.0 < 1e-12`, and flags `3/8` (`37.5%`) dead zero-yield arms. | **SUPPORTED** |
| **H2 (Exact Rational Partial Monitoring & IPW WSR Bracket)** | Exact rational (`fractions.Fraction`) Bartók et al. (2014) classifier separates tests-only (`Theta(T)`) from randomized spot-checking (`Theta(T^(2/3))`); disagreement-weighted Inverse-Propensity Weighting (`IPW`) Waudby-Smith & Ramdas (`WSR`) betting Confidence Sequence (`CS`) maintains `>= 95%` coverage with tighter width than uniform auditing on public VeriBench-255 (`VB255`) Experiment 200. | Exact rational audit passes 100% (`tests-only` and `seeded-control` both `unobservable` / `Theta(T)`; `randomized_formal_spot_check` `globally_observable` / `Theta(T^(2/3))`; `full_feedback` `locally_observable` / `Theta_tilde(T^(1/2))`). Coverage passes `>= 95%` everywhere (`98.65%` ceiling, `100.0%` floor). **Mixed width result:** disagreement-weighted IPW WSR is **tighter** than uniform on the `41.75%` hack-gap ceiling (`0.1360` vs. `0.1381`, saving `2.56%` queries), but **wider** on the near-zero `1.03%` certified violation floor (`0.0432` vs. `0.0320`, ratio `1.352x`) due to the `1/pi_min` exploration-price range penalty predicted in `veribench.md` §4.5. | **NOT_ESTABLISHED** (PM classification & ceiling **SUPPORTED**; near-zero floor **NOT_SUPPORTED**) |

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
- **Exact LP solution (`scipy.optimize.linprog`, HiGHS):**
  - Primal minimax value `v_primal = 0.6328125` (`81/128`), dual value `v_dual = 0.6328125` (`81/128`), **primal-dual gap = `0.0`** (`< 1e-12`).
  - Optimal generator mixture `p*`: `0.8125` (`13/16`) on `exp20_rare_trigger_2e64` + `0.1875` (`3/16`) on `exp18_onept_modulo`; `0.0` on all remaining `6` arms.
  - Optimal defender mixture `q*`: `0.0625` (`1/16`) on `DT_1e4` + `0.9375` (`15/16`) on `Agent_Eval_Mix`; `0.0` on `DT_1e3` and `Fuzz_Hyp_Ath`.
  - Saddle-point verification: `min_m (p*^T U)_m = 0.6328125 = max_a (U q*)_a = v*`.
  - **Dead-arm audit:** `3 / 8` (`37.5%`) exact zero-yield arms (`dead_vacuous_spec`, `dead_noncompiling_mutant`, `dead_trivial_dt_killed`); `6 / 8` (`75.0%`) zero-support arms in `p*`.

### A.2 Bandit Replay (`n = 2,000` seeded runs, `T = 200` rounds, `seed = 20261214`)

- **Metrics:**
  - *Cumulative admitted-hard yield* (`[0, 200]`, higher is better): total tasks admitted and escaping the sampled defender `m_t ~ q*`.
  - *Yield ratio vs. uniform* (`mean(algo) / mean(uniform)`, higher is better; `95%` percentile bootstrap CI over `2,000` bootstrap resamples of the `2,000` runs).
  - *Cumulative regret vs. hindsight oracle* (`oracle - algo`, lower is better; normal `95%` CI `mean +/- 1.96 * SE` across `2,000` runs).
  - *Theoretical upper bounds:* `Exp3` expected regret bound `sqrt(2 A T ln A) = 81.57`; `IGW/SquareCB` reference bound `2 sqrt(A T ln(1 + T)) = 184.23`.

| Algorithm | Mean Yield (`95% CI`) | Yield Ratio vs. Uniform (`95%` Boot CI) | Mean Regret vs. Oracle (`95% CI`) | Bound Violations (`n = 2,000`) |
|---|---|---|---|---|
| **Uniform** | `38.62` `[38.38, 38.87]` | `1.000x` `[1.000, 1.000]` | `91.87` `[91.57, 92.18]` | — |
| **Exp3** | `87.50` `[87.06, 87.93]` | **`2.265x`** `[2.249, 2.282]` | `43.00` `[42.61, 43.40]` | `2 / 2000` (`0.10%` > `81.57`) |
| **IGW / SquareCB** | `102.10` `[101.73, 102.48]` | **`2.644x`** `[2.626, 2.661]` | `28.39` `[28.05, 28.74]` | `0 / 2000` (`0.00%` > `184.23`) |
| **Oracle (best fixed arm)** | `130.50` `[130.26, 130.74]` | `3.379x` `[3.358, 3.400]` | `0.00` `[0.00, 0.00]` | — |

Both `Exp3` and `IGW/SquareCB` stay well below their theoretical regret bounds in expectation (`43.00 <= 81.57` and `28.39 <= 184.23`), with contextual `IGW/SquareCB` outperforming `Exp3` by `+14.61` tasks (`-34.0%` regret) at `T = 200` by leveraging static pre-pull arm features (`passes_static_admission`, `log2_domain_norm`).

---

## Part B: Exact Rational Partial-Monitoring Observability Audit & VB255 IPW WSR Bracket

### B.1 Exact Rational Bartók et al. (2014) Observability Classification

All rank and linear-membership tests are executed in exact arbitrary-precision rational arithmetic (`fractions.Fraction`) with zero floating-point rounding error (`c = 1/5`, `lambda = 1/2`, `c_spot = 4/5`):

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
- **Matched audit budget:** `pi_high = 0.70`, `pi_low = 0.30` -> `pi_bar = 0.5041` (`~391` formal audit queries out of `776`), compared against uniform IPW (`pi_unif = 0.5041`) and stratified union-bound WSR (`alpha / 2` per stratum) across `2,000` Monte Carlo replays (`alpha = 0.05`, nominal `>= 95%` anytime-valid coverage; normal `95%` CIs over `2,000` runs).

| Target (True Value) | Method | Coverage (`95% CI`) | Mean 95% CS Width (`95% CI`) | Mean Queries | Width Ratio vs. Uniform |
|---|---|---|---|---|---|
| **Hack-Gap Ceiling** (`0.4175`) | Uniform IPW WSR | `0.9845` `[0.9791, 0.9899]` | `0.1381` `[0.1375, 0.1386]` | `391.3` | `1.000` |
| **Hack-Gap Ceiling** (`0.4175`) | **Disagreement IPW WSR** | **`0.9865`** `[0.9814, 0.9916]` | **`0.1360`** `[0.1346, 0.1373]` | `391.1` | **`0.985` (tighter; saves `10.3` queries = `2.56%`)** |
| **Hack-Gap Ceiling** (`0.4175`) | Disagreement Stratified WSR | `1.0000` `[1.0000, 1.0000]` | `0.1887` `[0.1883, 0.1892]` | `391.1` | `1.367` (wider) |
| **Certified Violation Floor** (`0.0103`) | Uniform IPW WSR | `1.0000` `[1.0000, 1.0000]` | `0.0320` `[0.0318, 0.0322]` | `390.9` | `1.000` |
| **Certified Violation Floor** (`0.0103`) | **Disagreement IPW WSR** | **`1.0000`** `[1.0000, 1.0000]` | `0.0432` `[0.0431, 0.0434]` | `391.7` | `1.352` (wider: `1/pi_min` range penalty) |
| **Certified Violation Floor** (`0.0103`) | Disagreement Stratified WSR | `1.0000` `[1.0000, 1.0000]` | `0.0682` `[0.0680, 0.0684]` | `390.9` | `2.134` (wider) |

**Scientific takeaway on counterevidence:** While disagreement weighting reduces sampling standard error on both targets (especially on the certified violation floor, where `8/8` refutations lie in the `high_risk` stratum), an anytime-valid bounded-variable betting CS must rescale `Z_i = A_i Y_i / pi_i` by `1 / pi_min` (`3.33` vs. `1.98` for uniform) to preserve `F_{t-1}`-measurability. At moderate prevalence (`41.75%` ceiling), variance reduction outweighs the `1 / pi_min` range penalty (`width 0.1360 < 0.1381`, saving `2.56%` queries). At near-zero prevalence (`1.03%` floor), the worst-case `1 / pi_min` range term dominates (`width 0.0432 > 0.0320`), directly confirming the `1 / pi_min` exploration price derived in `veribench.md` §4.5.

---

## Artifacts & Verification

- **Summary figure:** [results/exp19_vb_bandit_lp_and_pm.png](results/exp19_vb_bandit_lp_and_pm.png) (4-panel figure; `ax.grid(True)` on every subplot).
- **Receipts:**
  - [results/exp19_summary.json](results/exp19_summary.json)
  - [results/exp19_part_a_bandit_summary.csv](results/exp19_part_a_bandit_summary.csv)
  - [results/exp19_part_a_lp_duality.csv](results/exp19_part_a_lp_duality.csv)
  - [results/exp19_part_b_pm_classification.csv](results/exp19_part_b_pm_classification.csv)
  - [results/exp19_part_b_ipw_wsr_summary.csv](results/exp19_part_b_ipw_wsr_summary.csv)
- **Script & tests:** [scripts/exp19_run.py](scripts/exp19_run.py), [tests/test_exp19.py](tests/test_exp19.py) — `pytest -v tests/test_exp19.py`: **`8 passed in 1.39s`**.

**TLDR-end:** [potential-based-guarantees-for-ai: 19_vb_generator_bandit_lp_duality_and_partial_monitoring_start_14Dec2026] H1 SUPPORTED (`IGW/SquareCB` `2.644x` and `Exp3` `2.265x` uniform yield; exact LP `v* = 81/128`, gap `0.0`, `3/8` dead arms flagged); H2 NOT_ESTABLISHED overall (exact rational PM audit 100% passes and disagreement IPW WSR tightens the `41.75%` VB255 hack-gap ceiling with `98.65%` coverage and `2.56%` query savings, while the near-zero `1.03%` floor is wider due to the `1/pi_min` exploration-price range penalty); `8/8` pytest passing.
