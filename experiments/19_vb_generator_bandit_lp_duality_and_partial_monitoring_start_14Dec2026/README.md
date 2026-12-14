# Experiment 19: VeriBench-Infinity Generator-Bandit LP Duality and Exact Rational Partial-Monitoring Observability Audit

**Status: COMPLETE (12-14-2026 11:22 PST)** on personal-google-agy (Antigravity).

**Project:** VeriBench / VeriBench-Infinity (`VB-Inf`).

## Research Question & Hypotheses

See locked pre-registration in [PROTOCOL.md](PROTOCOL.md) (`seed = 20261214`):

- **H1 (Generator Bandit & LP Duality):** Calibrated to `VB-Inf` Exp 18/20/22/24 fault-escape rates, `Exp3` or `IGW/SquareCB` achieves `>= 1.5x` uniform admitted-hard-task yield (`95% CI > 1.0`) over `2,000` replays (`T = 200`), while exact Linear Program (`LP`) duality certifies minimax value `v*` (`gap < 1e-12`) and flags dead zero-yield mutation arms.
- **H2 (Partial Monitoring & IPW Bracket):** An exact rational (`fractions.Fraction`) Bartók et al. (2014) rank audit classifies tests-only as unobservable (`Theta(T)`) and randomized spot-checking as globally observable (`Theta(T^(2/3))`), and disagreement-weighted Inverse-Propensity Weighting (`IPW`) Waudby-Smith & Ramdas (`WSR`) betting Confidence Sequences (`CS`) maintain `>= 95%` coverage of the public VeriBench-255 (`VB255`) Experiment 200 true hack-rate bracket with tighter width than uniform auditing.

## Key Results

Full tables, intervals, and analysis are in [results.md](results.md) and [results/exp19_vb_bandit_lp_and_pm.png](results/exp19_vb_bandit_lp_and_pm.png).

- **H1 — SUPPORTED:**
  - `IGW/SquareCB`: `2.644x` uniform yield (`95%` bootstrap `CI [2.626, 2.661]`), mean regret `28.39` (`0/2,000` theoretical bound violations).
  - `Exp3`: `2.265x` uniform yield (`95% CI [2.249, 2.282]`), mean regret `43.00` (`2/2,000` violations vs. `sqrt(2 A T ln A) = 81.57`).
  - Exact LP minimax duality: `v* = 81/128 = 0.6328125`, primal-dual gap `0.0 < 1e-12`, `3/8` (`37.5%`) dead zero-yield arms flagged.
- **H2 — NOT_ESTABLISHED (PM audit & ceiling SUPPORTED; near-zero floor NOT_SUPPORTED):**
  - Exact rational Bartók et al. (2014) classifier separates `tests_only_one_sided_audit` (`Theta(T)`) and `seeded_control_calibration_audit` (`Theta(T)`) from `randomized_formal_spot_check_audit` (`Theta(T^(2/3))`) and `full_feedback_formal_audit` (`Theta_tilde(T^(1/2))`).
  - On public `VB255` Exp 200 (`N = 776` test-passing rows out of `1,020`), disagreement-weighted IPW WSR maintains `98.65%` coverage on the `41.75%` hack-gap ceiling and `100.0%` on the `1.03%` certified violation floor. It is **tighter** than uniform on the ceiling (`0.1360` vs. `0.1381`, saving `2.56%` queries), but **wider** on the near-zero floor (`0.0432` vs. `0.0320`, ratio `1.352x`) due to the `1/pi_min` exploration-price range penalty.

## Data & Hygiene

- Empirical fault-escape counts from [veribench.md](../../paper_latex_and_notes/memos/veribench.md) (§1.2, §4.1, §7).
- Read-only public sibling dataset: `/Users/brandomiranda/veribench/experiments/200_vb255_master_contract_entailment_start_09Dec2026/results/paired.csv` (strictly zero private `vb-priv` data).

## Reproducibility

```bash
python3 scripts/exp19_run.py
pytest -v tests/test_exp19.py
```

- Verified: `8 passed in 1.39s`.

## Budget

Local Mac CPU, `$0.00` billed API spend.
