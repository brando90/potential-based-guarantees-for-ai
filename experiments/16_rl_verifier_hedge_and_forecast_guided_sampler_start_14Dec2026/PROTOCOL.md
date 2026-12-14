# Pre-Registered Protocol: 16_rl_verifier_hedge_and_forecast_guided_sampler_start_14Dec2026

**Doc link:** <https://github.com/brando90/potential-based-guarantees-for-ai/blob/main/experiments/16_rl_verifier_hedge_and_forecast_guided_sampler_start_14Dec2026/PROTOCOL.md>

**Date locked:** 12-14-2026 11:12 PST (committed prior to measured runs)

## 1. Research Question

On real VeriBench v1 multi-system verifier outputs (rl-4-code-verification Exp 12), does full-information Hedge over verifiers stay within sqrt(ln N / (2T)) of the best hindsight verifier under random and adaptive best-of-k attacks, and on the 14B rho-H utility surface (Exp 16), does forecast-guided U(rho(q), H(q)) avoid the coverage collapse of pure p(1-p) signal maximization?

## 2. Hypotheses

H1 (Verifier Hedge): 0 violations of Hedge's sqrt(ln N / (2T)) hack-gap regret bound across 200 random, system-clustered, and adaptive-attacker streams; quantify Sanmi's [certified floor, 1 - conforming ceiling] bracket and cross-verifier exploit transfer. H2 (Forecast-guided sampler): Pure p(1-p) top-k collapses effective coverage H relative to uniform, whereas forecast-guided U(rho(q), H(q)) / floored IGW achieves higher predicted 14B utility.

## 3. Metrics, Uncertainty, and Seed

Hack-gap regret vs. sqrt(ln N / (2T)) (lower better), certified floor / ceiling bracket, exploit transfer matrix, effective coverage H, usable signal rho, and predicted 14B held-out pass@1 utility (pp, higher better) with 95% bootstrap CIs (seed=20261214).

## 4. Data and Splits

In-place read-only ~/rl-4-code-verification/experiments/12_scsc_vs_hidden_gold_tests_vbv1_across_systems/ and 16_heldout_14b_rho_h_forecast_vs_prerl_rules_openr1_math/ plus public Anarres pre-RL summaries in experiments/01_.../ & 02_.../.

## 5. Decision Rules

Evaluate H1 and H2 independently; report SUPPORTED / NOT_SUPPORTED / NOT_ESTABLISHED transparently.

## 6. Budget and Hygiene

- Compute: Local Mac CPU / core Lean v4.36.0 (`$0.00` billed API spend).
- Public-repo rule: No private `vb-priv` / `veribench-6857-private-receipts` data or raw course PDFs committed.
