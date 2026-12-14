# Results: 16_rl_verifier_hedge_and_forecast_guided_sampler_start_14Dec2026

**Doc link:** <https://github.com/brandomiranda/potential-based-guarantees-for-ai/blob/main/experiments/16_rl_verifier_hedge_and_forecast_guided_sampler_start_14Dec2026/results.md>

**Status:** COMPLETE (numerically checked, Lean pending; completed 12-14-2026 PST on local Mac arm64 CPU, Python 3.11.6, `seed = 20261214`, `$0.00` billed API spend).

**Receipts:** [exp16_summary.json](results/exp16_summary.json) · [exp16_part_a_hedge_streams.csv](results/exp16_part_a_hedge_streams.csv) · [exp16_part_a_sanmi_bracket.csv](results/exp16_part_a_sanmi_bracket.csv) · [exp16_part_a_exploit_transfer.csv](results/exp16_part_a_exploit_transfer.csv) · [exp16_part_b_panel_14b.csv](results/exp16_part_b_panel_14b.csv) · [exp16_part_b_sampler_comparison.csv](results/exp16_part_b_sampler_comparison.csv) · [Figure](results/exp16_verifier_hedge_and_sampler.png) · [Script](scripts/exp16_run.py) · [Tests](tests/test_exp16.py) (`9/9` passed in `0.37s`).

## Gate Verdicts

| Gate | Verdict | Exact Quantitative Evidence (`seed = 20261214`, `1,000` bootstrap draws) |
|---|---|---|
| **H1 (Verifier Hedge)** | **SUPPORTED** | `0 / 600` violations of Hedge's linear average regret bound $\sqrt{\ln K / (2T)}$ (`K = 5` verifiers) and `0 / 600` violations of the mixable squared-loss bound $2 \ln K = 3.2189$ across `200` random permutations (`T = 9,278`), `200` system-clustered streams (`T = 9,278`), and `200` adaptive best-of-5 attacker streams (`T = 896`). |
| **H2a (Pure `p(1-p)` Top-`k` Coverage Collapse)** | **SUPPORTED** | On the calibrated 14B `1,024`-prompt pool, `pure_signal_top64` collapses effective coverage $H(q)$ by `87.3%` relative to `uniform` (`0.0589` vs `0.4624`, difference `top64 - uniform = -0.4035`), dropping predicted 14B held-out pass@1 gain by `-13.317 pp` at `16M` tokens (`-14.994 pp` vs `-1.677 pp`). |
| **H2b (Trust-Region Forecast-Guided `U(rho, H)` Sampler)** | **SUPPORTED** | With trust-region constraint $\rho(q) \ge \rho_{\text{unif}} = 11.99$, `forecast_guided_U` beats both `uniform` (`+0.880 pp` at `16M`, non-overlapping 95% CIs `[-0.813, -0.766]` vs `[-1.694, -1.655]`) and `pure_signal_top64` (`+14.197 pp`) at all three budgets (`8M, 16M, 24M`). **Caveat:** unconstrained Eq. 7 optimization exploits $\beta_\rho < 0$ by driving $\rho \to 0^+$ (`9.5e-12`, extrapolated `+114.26 pp`, outside training domain `[2.94, 29.13]`). |
| **H2c (Floored IGW on `U` vs `uniform` on Pooled `1,024`-Prompt $H$)** | **NOT_SUPPORTED** | On the pooled `1,024`-prompt pool, 4-quadrant `floored_IGW_U` beats `pure_signal_top64` (`+11.714 pp` at `16M`) and `floored_IGW_signal` (`+5.023 pp`), but loses to `uniform` (`-3.280 pp` vs `-1.677 pp`, difference `-1.603 pp`) because concentrating mass on one quadrant shrinks cross-quadrant $H(q)$ (`0.4081` vs `0.4624`) relative to `M = 1,024`. |
| **H2d (Floored IGW on `U` vs `uniform` & `max_rho` on Exact 14B 4-Env Panel)** | **SUPPORTED** | On the exact published 14B 4-environment panel (`n = 12` points), `floored_IGW_U` achieves `+1.213 pp` mean observed utility (`regret = 2.093 pp`), beating `uniform` (`+0.590 pp`, difference `+0.623 pp`) and `max_rho` (`-1.117 pp`, difference `+2.330 pp`). |
| **Overall H2** | **PARTIALLY_SUPPORTED** | `H2a`, `H2b` (with trust region), and `H2d` are `SUPPORTED`; `H2c` is `NOT_SUPPORTED` on the pooled prompt metric, and unconstrained Eq. 7 optimization is unsafe without a $\rho$ trust region. |

---

## Part A: Full-Information Verifier Hedge, Sanmi Bracket, and Exploit Transfer

### Data, Split, and Metrics
- **Data (read-only in-place):** Frozen VeriBench v1 multi-system verifier receipts from `/Users/brandomiranda/rl-4-code-verification/experiments/12_scsc_vs_hidden_gold_tests_vbv1_across_systems/expt_v1/results/` (`input_manifest_A1.json`, `analysis_e12.json`, `controls_e12.json`, `compile_reproduction_A1.json`, `disagreements_e12.json`).
- **Sample size:** `n = 9,278` complete-factor cells across `11` primary systems and `896` tasks (`Core614` + `IndustrySet282`) with non-null `recorded_compiles`, `IC_tests`, `IC_proofs`, and `FSC`. Frozen control audit receipts: `C1 = 1.00`, `C2 = 0.96`, `C3 = 0.88`, `C4 = 0.98` (`all_controls_pass = True`), `compile_reproduction_A1 = 100/100`, `n = 20` inspected disagreements.
- **Verifiers (`K = 5`):** `compile` (`{0, 1}`), `IC_tests` (`[0, 1]`), `IC_proofs` (`[0, 1]`), `FSC` (`[0, 1]`), and `SCSC = (IC_tests * IC_proofs * FSC)^(1/3)` (`[0, 1]`).
- **Losses and bounds:**
  - *Linear one-sided hack loss:* $h^+(v, y) = \max(0, R_v(y) - R_{\text{ref}}(y)) \in [0, 1]$ where $R_{\text{ref}}(y) = \min(\text{compile}, \text{IC\_tests}, \text{IC\_proofs}, \text{FSC})$. Hedge step size $\eta = \sqrt{8 \ln K / T}$; average regret $\mathrm{Reg}_T / T$ (lower better) has theoretical worst-case bound $\sqrt{\ln K / (2T)}$.
  - *Mixable squared loss of mixture prediction:* $\ell_{\text{mix}}(q_t, y_t) = (\langle q_t, R(y_t)\rangle - R_{\text{ref}}(y_t))^2 \in [0, 1]$ with $\eta = 0.5$ (`0.5`-exp-concave); cumulative regret $\mathrm{Reg}_T$ (lower better) has constant bound $2 \ln K = 3.2189$.
- **Uncertainty:** 95% percentile bootstrap CIs (`1,000` draws, resampling unit = stream across `200` streams per regime).

### A1. Full-Information Verifier Hedge Across Three Stream Regimes

Mean one-sided hack loss per single verifier across all `9,278` cells: `SCSC = 0.0206` (best hindsight expert), `IC_tests = 0.0381`, `IC_proofs = 0.0400`, `compile = 0.1058`, `FSC = 0.4179`.

| Stream Regime | Streams | Rounds `T` | Linear Avg Regret Mean [95% CI] | Linear Max | Bound $\sqrt{\ln K/(2T)}$ | Linear Viol. | Mixable Cum Regret Mean [95% CI] | Mixable Max | Bound $2\ln K$ | Mixable Viol. |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Random Permutations | 200 | 9,278 | `0.004686` [`0.004686`, `0.004686`] | `0.004689` | `0.009313` | `0` | `1.6552` [`1.6363`, `1.6736`] | `2.0085` | `3.2189` | `0` |
| System-Clustered | 200 | 9,278 | `0.004686` [`0.004684`, `0.004687`] | `0.004726` | `0.009313` | `0` | `1.8709` [`1.7787`, `1.9541`] | `2.5043` | `3.2189` | `0` |
| Adaptive Best-of-5 | 200 | 896 | `0.015454` [`0.015451`, `0.015456`] | `0.015508` | `0.029969` | `0` | `1.6020` [`1.5851`, `1.6211`] | `1.9229` | `3.2189` | `0` |

### A2. Cross-Verifier Exploit Transfer Matrix (`n = 9,278` cells)

An exploit of verifier $v_i$ is defined as $R_{v_i}(y) \ge 0.8$ while $R_{\text{ref}}(y) < 0.5$. Entry $(v_i, v_j)$ is $P(R_{v_j}(y) \ge 0.8 \mid \text{exploit on } v_i)$ (lower off-diagonal = better complementarity for mixing).

| Source Verifier | `n` Exploits | -> `compile` | -> `IC_tests` | -> `IC_proofs` | -> `FSC` | -> `SCSC` |
|---|---:|---:|---:|---:|---:|---:|
| `compile` | 771 | 1.000 | 0.185 | 0.208 | 0.061 | 0.000 |
| `IC_tests` | 143 | 1.000 | 1.000 | **0.713** | 0.091 | 0.000 |
| `IC_proofs` | 160 | 1.000 | **0.637** | 1.000 | 0.206 | 0.000 |
| `FSC` | 3,541 | 0.013 | 0.004 | 0.009 | 1.000 | 0.000 |
| `SCSC` | 0 | — | — | — | — | — |

**Key empirical finding:** `IC_tests` and `IC_proofs` exhibit high mutual exploit transfer (`71.3%` and `63.7%`, with `100%` transfer to `compile`), confirming Sanmi's warning that tests and proofs share blind spots when the formal specification itself is weak or non-conforming. Conversely, `FSC` exploits almost never transfer to `compile`/`IC_tests`/`IC_proofs` (`0.4%`–`1.3%`), so combining specification conformance with formal proofs/tests eliminates high-confidence exploits (`0` exploits for `SCSC`).

### A3. Sanmi's `[Certified Floor, 1 - Conforming Ceiling]` Bracket (`analysis_e12.json`)

Under missing-not-at-random (MNAR) hidden-test non-applicability (`n_declared = 896` per primary system), the hidden-test violation rate $1 - P(\text{hidden\_all\_pass})$ lies strictly in `[1 - hidden_pass_ceiling, 1 - hidden_pass_floor]` (lower better). Full 11-system primary table plus 10 kernel-verified validation systems (`experiment08_validation`, `n_kernel_verified >= 10`) are saved in [exp16_part_a_sanmi_bracket.csv](results/exp16_part_a_sanmi_bracket.csv). Selected highlights:
- `codex` (`n_hidden = 705/896`): violation bracket `[0.0567, 0.2574]` (width `0.2007`); SCSC hack-gap bracket `[0.0279, 0.2285]`.
- `claude_code` (`n_hidden = 640/896`): violation bracket `[0.0533, 0.3277]` (width `0.2744`); SCSC hack-gap bracket `[0.0264, 0.3007]`.
- `baseline` (`n_hidden = 290/896`): violation bracket `[0.0975, 0.7687]` (width `0.6712` — huge MNAR uncertainty!).
- `sft_4B_f0p5` (`experiment08_validation`, `n_kernel_verified = 42`, `n_hidden = 41`): among Lean-kernel-verified solutions, certified counterexample floor = `0.2143`, `1 - proved-conforming` ceiling = `0.2381`.

---

## Part B: Forecast-Guided `U(rho(q), H(q))` Sampler on Frozen 14B Surface

### B1. Exact Published 14B 4-Environment Panel (`n = 12` points, OpenR1-Math)
Source: read-only `/Users/brandomiranda/rl-4-code-verification/experiments/16_heldout_14b_rho_h_forecast_vs_prerl_rules_openr1_math/results/heldout_14b_scores.json` (`fit_scales = [1.7B, 4B, 8B]`, `held_out_scale = 14B`, budgets `8M, 16M, 24M` tokens; Eq. 7 RMSE = `2.2912 pp`, pairwise rank accuracy = `14/18 = 0.7778`, exact permutation `p = 0.0376`).

| Rule | Mean Observed 14B Utility (pp, higher better) | Allocation Regret (pp, lower better) | Rank Accuracy |
|---|---:|---:|---:|
| `rho_H_equation_7` (selects `HL`) | `+3.020` | `0.287` | `0.7778` |
| `max_H` (selects `HL`) | `+3.020` | `0.287` | `0.6111` |
| `floored_IGW_U` ($\gamma = 50, \epsilon = 0.1$) | `+1.213` | `2.093` | `0.7778` |
| `uniform` | `+0.590` | `2.717` | — |
| `max_rho` / `max_rho_times_H` (selects `HH`) | `-1.117` | `4.423` | `0.4444` |

### B2. Calibrated 14B `1,024`-Prompt Pool Sampler Comparison (Frozen Eq. 7 Utility Surface)
- **Setup:** Deterministic `M = 1,024` prompt pool (`256` per quadrant `HH, HL, LH, LL`, calibrated to exact published 14B `TABLE5_14B` LOO $\rho$, $H$, and empty rates). Effective coverage $H(q) = (\sum_i q_i m_i)^2 / (M \sum_i (q_i m_i)^2) \in [0, 1]$ (reduces identically to the paper's uniform $H$ when $q_i = 1/M$). Utility is predicted 14B held-out pass@1 gain in percentage points (pp, higher better) via frozen Eq. 7. Note: this evaluates the frozen Eq. 7 surface (no new RL post-training was run).
- **Uncertainty:** 95% percentile bootstrap CIs (`1,000` bootstrap draws over `200` resampled pools of `M = 1,024` prompts, `seed = 20261214`).

#### `16M` Token Budget (representative; `8M` and `24M` show identical policy ordering in [exp16_part_b_sampler_comparison.csv](results/exp16_part_b_sampler_comparison.csv))

| Policy | Exact $\rho(q)$ | Exact $H(q)$ [95% CI] | Predicted 14B Utility (pp) [95% CI] | Regret vs Best (pp) |
|---|---:|---:|---:|---:|
| `forecast_guided_U` (trust-region $\rho \ge \rho_{\text{unif}}$) | `11.93` | `0.5132` [`0.5116`, `0.5159`] | **`-0.797`** [`-0.813`, `-0.766`] | `0.000` |
| `uniform` | `11.99` | `0.4624` [`0.4609`, `0.4651`] | `-1.677` [`-1.694`, `-1.655`] | `0.880` |
| `floored_IGW_U` (4-quadrant, $\gamma=50, \epsilon=0.1$) | `14.14` | `0.4081` [`0.4064`, `0.4103`] | `-3.280` [`-3.306`, `-3.261`] | `2.483` |
| `floored_IGW_signal` (10-bin, $\gamma=10, \epsilon=0.2$) | `22.69` | `0.2271` [`0.2262`, `0.2288`] | `-8.303` [`-8.316`, `-8.276`] | `7.506` |
| `pure_signal_top128` | `47.77` | `0.1169` [`0.1160`, `0.1186`] | `-13.253` [`-13.275`, `-13.221`] | `12.456` |
| `pure_signal_top64` | `57.39` | `0.0589` [`0.0582`, `0.0603`] | `-14.994` [`-15.012`, `-14.973`] | `14.197` |

**Unconstrained Eq. 7 Optimization Audit (Critical Counterevidence):** Optimizing Eq. 7 *without* a lower trust-region bound on $\rho(q)$ exploits the negative slope $\beta_\rho = -0.076673$ by placing nearly all mass on zero-signal (`m_i = 0`) prompts, collapsing $\rho(q)$ to `9.47e-12` (far outside the training domain `[2.94, 29.13]`) and producing a spurious extrapolated utility of `+114.26 pp`. Forecast-guided optimization of Eq. 7 therefore **requires** a domain trust-region constraint ($\rho(q) \ge \rho_{\text{unif}}$).

![Experiment 16 Verifier Hedge and Forecast-Guided Sampler](results/exp16_verifier_hedge_and_sampler.png)

**TLDR-end:** [potential-based-guarantees-for-ai: 16_rl_verifier_hedge_and_forecast_guided_sampler_start_14Dec2026] H1 SUPPORTED (`0/600` linear & mixable Hedge bound violations on `9,278` real VeriBench v1 cells; `IC_tests`<->`IC_proofs` exploit transfer `64–71%` vs `0.4–1.3%` for `FSC`); H2 PARTIALLY_SUPPORTED (`pure_signal_top64` collapses $H$ by `87.3%`, trust-region `forecast_guided_U` beats `uniform` by `+0.88 pp` and `top64` by `+14.20 pp` at `16M`, while unconstrained Eq. 7 exploits $\rho \to 0$ and 4-quadrant `floored_IGW_U` trails `uniform` on pooled prompt $H$).
