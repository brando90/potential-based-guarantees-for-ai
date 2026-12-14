# Experiment 16: Full-Information Verifier Hedge (Hack-Gap Bracket) and Forecast-Guided U(rho, H) Pre-RL Sampler

**Status: COMPLETE (12-14-2026 PST)** on personal-google-agy (Antigravity, local Mac arm64 CPU, `$0.00` billed API spend).

**Project:** RL Environments / Reward-Hacking Defense.

## Summary of Verdicts

- **H1 (Verifier Hedge): SUPPORTED.** Zero violations (`0 / 600` linear $\sqrt{\ln K / (2T)}$, `0 / 600` mixable $2 \ln K$) across `200` random permutations (`T = 9,278`), `200` system-clustered streams (`T = 9,278`), and `200` adaptive best-of-5 attacker streams (`T = 896`) on the frozen VeriBench v1 multi-system verifier matrix (`Exp 12`). Cross-verifier exploit transfer confirms `IC_tests` <-> `IC_proofs` share blind spots (`71.3%` / `63.7%` transfer) whereas `FSC` exploits transfer at only `0.4%`–`1.3%`.
- **H2 (Forecast-Guided `U(rho, H)` Sampler): PARTIALLY_SUPPORTED.**
  - `H2a` (**SUPPORTED**): Pure `p(1-p)` `top-64` collapses effective coverage $H(q)$ by `87.3%` (`0.0589` vs `0.4624` uniform) and drops predicted 14B utility by `-13.32 pp` at `16M`.
  - `H2b` (**SUPPORTED** with trust-region caveat): Trust-region `forecast_guided_U` ($\rho(q) \ge \rho_{\text{unif}}$) beats `uniform` (`+0.880 pp` at `16M`) and `top-64` (`+14.197 pp`) across all three budgets (`8M, 16M, 24M`). Unconstrained Eq. 7 optimization exploits $\beta_\rho < 0$ by driving $\rho \to 0^+$ (outside training domain).
  - `H2c` (**NOT_SUPPORTED**): 4-quadrant `floored_IGW_U` beats `top-64` (`+11.71 pp`) and `floored_IGW_signal` (`+5.02 pp`) but trails `uniform` (`-3.280 pp` vs `-1.677 pp`) on pooled `1,024`-prompt $H(q)$.
  - `H2d` (**SUPPORTED**): On the exact published 14B 4-environment panel (`n = 12` points), `floored_IGW_U` (`+1.213 pp`) beats `uniform` (`+0.590 pp`) and `max_rho` (`-1.117 pp`).

## Reproduction

```bash
python3 experiments/16_rl_verifier_hedge_and_forecast_guided_sampler_start_14Dec2026/scripts/exp16_run.py
pytest -v experiments/16_rl_verifier_hedge_and_forecast_guided_sampler_start_14Dec2026/tests/test_exp16.py
```

## Key Files

- [PROTOCOL.md](PROTOCOL.md) — frozen pre-registered protocol.
- [results.md](results.md) — complete numerical tables, CIs, Sanmi brackets, exploit transfer matrix, and caveats.
- [scripts/exp16_run.py](scripts/exp16_run.py) — deterministic analysis and plotting script (`seed = 20261214`).
- [tests/test_exp16.py](tests/test_exp16.py) — deterministic pytest suite (`9/9` passing).
- [results/exp16_summary.json](results/exp16_summary.json) & [results/exp16_verifier_hedge_and_sampler.png](results/exp16_verifier_hedge_and_sampler.png) — structured receipts and 4-panel figure.
