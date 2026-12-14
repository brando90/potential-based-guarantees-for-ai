# Experiment 06 Results: Anytime-Valid Betting Audit vs Fixed-q Audits on Frozen Fleet Data

**Date:** 12-14-2026 (America/Los_Angeles) · **Status:** COMPLETED · **Primary Verdict (`eps_tol = 0.05`, `delta = 0.05`):** **`NOT_SUPPORTED`**

**Protocol:** [PROTOCOL.md](PROTOCOL.md) · **Scripts:** [regression_exp02.py](scripts/regression_exp02.py), [run_exp06.py](scripts/run_exp06.py), [plot_exp06.py](scripts/plot_exp06.py) · **Tests:** [test_exp06.py](tests/test_exp06.py) (`7/7` passed, [logs/tests.txt](logs/tests.txt)) · **Logs:** [logs/regression.txt](logs/regression.txt), [logs/exp06_run.log](logs/exp06_run.log), [logs/exp06_main_results.csv](logs/exp06_main_results.csv), [logs/exp06_summary.json](logs/exp06_summary.json)

---

## 1. Executive Summary & Pre-Registered Decision-Rule Verdict

**Primary Pre-Registered Verdict (`eps_tol = 0.05`, `delta = 0.05`):** **`NOT_SUPPORTED`** `[numerically checked + analytical]`.

The Waudby-Smith & Ramdas (WSR) 4-component hedged / predictable empirical-Bernstein (`PrPl-EB`) betting Confidence Sequence (`CS`) auditor **passes** time-uniform two-sided CS coverage (`>= 0.9604` across all cells vs. nominal `0.95`) and **passes** anytime-valid Type-I error (`<= 0.05` under continuous monitoring) on all with-replacement (`WR`) arms (`TTJ28`: `0.0295`, `VB200`: `0.0305`) and on the ideal-verifier without-replacement (`WoR`) arm (`VB200`: `0.0352`). However, **every primary arm fails the `E[q] <= 91/2 = 45.5` clean-fleet speed gate** at `eps_tol = 0.05`, for a provable **information-theoretic reason**: even a fixed-horizon Neyman–Pearson oracle with an ideal judge (`s = 1, alpha = 0`) requires at least **`q = 52`** queries on `VB200` (`N = 255`, WoR hypergeometric floor) and **`q = 49`** on `TTJ28` (`N = 175`, ideal WoR floor; **`173.5`** Wald WR lower bound under `TTJ28` noisy judge `s = 0.6341, alpha = 0.0104`) to certify `eps* < 0.05` at `delta = 0.05`.

Furthermore, `TTJ28__betting_cs_wor` **fails the Type-I gate against `eps* >= 0.05`** (`0.3432`, 95% Wilson CI `[0.3340, 0.3526]`) despite achieving valid **`0.9663`–`0.9853` time-uniform CS coverage of the realized finite-population judge-flag mean `mu_fleet`**. On a finite `N = 175` fleet with noisy judge (`s = 0.6341, alpha = 0.0104`), `B = 9` defects produce a realized flag count `F` with mean `7.43` and standard deviation `1.95`, so `mu_fleet = F / 175` falls below `p_tol = 0.0416` on roughly half of fleets even when `eps* = 0.0514 >= 0.05`. This exposes a concrete methodological distinction: **WoR betting CS certifies the finite-population judge-flag rate `mu_fleet`, which equals `eps*` for an ideal verifier (`VB200`) but diverges from `eps*` when finite-population judge-noise variance `O(1/N)` is non-negligible (`TTJ28`).**

In the **secondary regime-boundary diagnostic** at `eps_tol = 0.30` (the live-backtest tolerance used in `sublinear-scalable-oversight` Exp 02), **both** valid betting arms **pass both gates**: `TTJ28__betting_cs_wr` achieves max Type-I `0.0428 <= 0.05` and clean-fleet `E[q] = 27.00` in `1.22` batches (`3.37x` fewer than `q = 91`, `100%` power); `VB200__betting_cs_wor` achieves max Type-I `0.0392 <= 0.05` and clean-fleet `E[q] = 32.00` in `1.00` batch (`2.84x` fewer than `q = 91`; `11.00` under `B = inf`, `8.27x` fewer, `100%` power).

### Primary Arm-by-Arm Verdicts (`eps_tol = 0.05`, `delta = 0.05`, `n = 10,000` bootstrap fleets/cell, `seed = 20261214`)

| Arm | Max Type-I (`eps* >= 0.05`, `B=inf`) [95% Wilson CI] | Gate 1 (`T1 <= 0.05`) | Clean-Fleet `E[q]` (`B=4`) / (`B=inf`) | Clean-Fleet Power (`B=4`) | Clean-Fleet Rounds (`B=4`) | Gate 2 (`E[q] <= 45.5` in `<= 4` batches) | Min 2-Sided CS Coverage (`B=inf`) | Arm Verdict |
|---|---|---|---|---|---|---|---|---|
| `TTJ28__betting_cs_wr` | `0.0295` `[0.0264, 0.0330]` | **PASS** | `175.00` / `136.81` | `0.4576` | `4.00` | **FAIL** (Wald WR LB = `173.53`) | `0.9647` | **`NOT_SUPPORTED`** |
| `TTJ28__betting_cs_wor` | `0.3432` `[0.3340, 0.3526]` | **FAIL** (judge-noise `Var(mu_fleet)`) | `139.95` / `101.33` | `0.9972` | `3.60` | **FAIL** (Ideal WoR LB = `49`) | `0.9663` | **`NOT_SUPPORTED`** |
| `VB200__betting_cs_wr` | `0.0305` `[0.0273, 0.0341]` | **PASS** | `128.00` / `74.00` | `1.0000` | `3.00` | **FAIL** (Wald WR LB = `58.40`) | `0.9621` | **`NOT_SUPPORTED`** |
| `VB200__betting_cs_wor` | `0.0352` `[0.0318, 0.0390]` | **PASS** | `64.00` / `64.00` | `1.0000` | `2.00` | **FAIL** (Ideal WoR LB = `52`) | `0.9604` | **`NOT_SUPPORTED`** |

---

## 2. Step A Regression: Exact Reproduction of `sublinear-scalable-oversight` Exp 02

Script: [scripts/regression_exp02.py](scripts/regression_exp02.py) · Full output: [logs/regression.txt](logs/regression.txt) · Status: **`PASS`** `[numerically checked]`.

- **Frozen input provenance:** `9/9` source files matched SHA-256 digests in `/Users/brandomiranda/sublinear-scalable-oversight/experiments/02_empirical_dt_real_judges_and_lean_v2_start_14Dec2026/results/input_provenance.json` (read in-place read-only).
- **TTJ28 primary split** (`n = 175` items, `445` human ratings; defective `human_mean <= 2.5`: `n = 41`; valid `human_mean >= 4.5`: `n = 96`; judge flag `<= 3`):
  - `gemini-4-argon`: `s = 27/41 = 0.658537`, `alpha = 1/96 = 0.010417`, implied 1-strike FR@`q=91` = `0.614374` (exact match).
  - `claude-opus-5-5`: `s = 25/41 = 0.609756`, `alpha = 1/96 = 0.010417`, implied 1-strike FR@`q=91` = `0.614374` (exact match).
  - `gpt-6-astra`: `s = 26/41 = 0.634146`, `alpha = 4/96 = 0.041667`, implied 1-strike FR@`q=91` = `0.979203` (exact match).
  - `majority_2of3`: `s = 26/41 = 0.634146`, `alpha = 1/96 = 0.010417`, implied 1-strike FR@`q=91` = `0.614374` (exact match).
- **TTJ28 held-out 5-fold CV backtest** (`eps = 0.30`, `q = 91`, `n = 5,000` trials, `seed = 20261214`):
  - `majority_2of3`: 1-strike FR = `966/5000` (`0.1932`), 1-strike miss = `116/5000` (`0.0232`), 2-sided FR = `1/5000` (`0.0002`), 2-sided miss = `1029/5000` (`0.2058`) — bit-for-bit exact match across all 4 judges.
- **VB200 sublinear fleet backtest** (`N = 255` tasks, `n = 5,000` trials, without replacement): exact match across all 6 query budgets (`q in {10, 20, 40, 60, 80, 120}`). At `q = 91`, exact hypergeometric 1-strike miss rates are `0.068451` on `codex` sparse refuted (`6/255`), `0.0` on `t2_fable51` dense non-proved (`126/255`), and `0.0` false-reject on an ideal clean fleet.

---

## 3. Step B Main Study: Four-Auditor Comparison (`eps_tol = 0.05`, `delta = 0.05`)

**Data & Bootstrap Setup:**
- **TTJ28 (`N = 175`)**: Frozen `majority_2of3` (`flag <= 3`) pools (`s = 26/41 = 0.634146`, `alpha = 1/96 = 0.010417`, signal gap `s - alpha = 0.623730`, `p_tol = 0.041603`, midpoint `tau = 0.026010`).
- **VB200 (`N = 255`)**: Frozen `t2_fable51` ideal Lean verifier pools (`s = 1.0`, `alpha = 0.0`, `p_tol = 0.050000`, midpoint `tau = 0.025000`).
- **Resampling:** `10,000` seeded bootstrap fleets per `(dataset, eps*)` cell (`seed = 20261214`), `B = 0` for `eps* = 0` and `B = ceil(eps* * N)` otherwise.
- **Metrics:** Certification rate (higher is better for `eps* = 0` = power; lower is better for `eps* >= eps_tol` = Type-I error, target `<= 0.05`), expected queries `E[q]` (lower is better), rounds/batches (lower is better), and time-uniform two-sided CS coverage under continuous monitoring `B = inf` (range `[0, 1]`, target `>= 0.95`). Intervals: 95% Wilson CI for rates; 95% normal CI for `E[q]` and `E[rounds]`.
- **Compute:** Local Mac CPU (`numpy 2.2.6`, `16.86s` total wall time, `\$0.00` API spend).

### 3.1 Clean-Fleet Power (`eps* = 0`) vs. Boundary Type-I Error (`eps* = 0.05`)

| Dataset | Auditor | Batches | Clean Power (`eps*=0`) [95% CI] | Boundary Type-I (`eps*=0.05`) [95% CI] | Clean `E[q]` | Clean Rounds | Type-I `<= 0.05`? |
|---|---|---|---|---|---|---|---|
| TTJ28 (`N=175`) | `one_strike_q91` (Lean v1) | `1` | `0.3923` `[0.3828, 0.4019]` | `0.0087` `[0.0071, 0.0107]` | `91.00` | `1.00` | PASS (60.8% false reject) |
| TTJ28 (`N=175`) | `two_sided_midpoint_q91` (Lean v2) | `1` | `0.9292` `[0.9240, 0.9341]` | `0.2062` `[0.1984, 0.2142]` | `91.00` | `1.00` | **FAIL** (needs `q=3,280`) |
| TTJ28 (`N=175`) | `hoeffding_q91` | `1` | `0.0000` `[0.0000, 0.0004]` | `0.0000` `[0.0000, 0.0004]` | `91.00` | `1.00` | PASS (vacuous; needs `q=1,541`) |
| TTJ28 (`N=175`) | `betting_cs_wr` | `4` / `inf` | `0.4576` / `0.5850` | `0.0050` / `0.0295` | `175.00` / `136.81` | `4.00` / `136.81` | **PASS** |
| TTJ28 (`N=175`) | `betting_cs_wor` | `4` / `inf` | `0.9972` / `0.9966` | `0.3326` / `0.3432` | `139.95` / `101.33` | `3.60` / `101.33` | **FAIL** (certifies `mu_fleet`, not `eps*`) |
| VB200 (`N=255`) | `one_strike_q91` (Lean v1) | `1` | `1.0000` `[0.9996, 1.0000]` | `0.0028` `[0.0019, 0.0040]` | `91.00` | `1.00` | PASS |
| VB200 (`N=255`) | `two_sided_midpoint_q91` (Lean v2) | `1` | `1.0000` `[0.9996, 1.0000]` | `0.1034` `[0.0976, 0.1095]` | `91.00` | `1.00` | **FAIL** (needs `q=1,520`) |
| VB200 (`N=255`) | `hoeffding_q91` | `1` | `0.0000` `[0.0000, 0.0004]` | `0.0000` `[0.0000, 0.0004]` | `91.00` | `1.00` | PASS (vacuous; needs `q=600`) |
| VB200 (`N=255`) | `betting_cs_wr` | `4` / `inf` | `1.0000` / `1.0000` | `0.0120` / `0.0305` | `128.00` / `74.00` | `3.00` / `74.00` | **PASS** |
| VB200 (`N=255`) | `betting_cs_wor` | `4` / `inf` | `1.0000` / `1.0000` | `0.0215` / `0.0352` | `64.00` / `64.00` | `2.00` / `64.00` | **PASS** (`1.42x` vs `91`, `9.4x` vs Hoeffding) |

### 3.2 Batch Schedule Trade-Off (`B in {1, 2, 4, 8, inf}`, Clean Fleet `eps* = 0`, `eps_tol = 0.05`)

| Dataset | Auditor | `B=1` `E[q]` (rds) | `B=2` `E[q]` (rds) | `B=4` `E[q]` (rds) | `B=8` `E[q]` (rds) | `B=inf` `E[q]` (rds) |
|---|---|---|---|---|---|---|
| TTJ28 | `betting_cs_wr` | `175.00` (`1.00`) | `175.00` (`2.00`) | `175.00` (`4.00`) | `174.98` (`8.00`) | `136.81` (`136.81`) |
| TTJ28 | `betting_cs_wor` | `175.00` (`1.00`) | `139.95` (`1.60`) | `139.95` (`3.60`) | `139.86` (`7.59`) | `101.33` (`101.33`) |
| VB200 | `betting_cs_wr` | `255.00` (`1.00`) | `128.00` (`1.00`) | `128.00` (`3.00`) | `128.00` (`7.00`) | `74.00` (`74.00`) |
| VB200 | `betting_cs_wor` | `255.00` (`1.00`) | `128.00` (`1.00`) | `64.00` (`2.00`) | `64.00` (`6.00`) | `64.00` (`64.00`) |

### 3.3 Information-Theoretic Lower Bounds & Secondary Regime Boundary (`eps_tol in {0.05, 0.10, 0.30}`)

| `eps_tol` | Dataset | `p_0` | `p_tol` | Wald WR LB (`ln(1/delta)/KL`) | Ideal WoR Floor | Hoeffding UCB `q` | Lean v2 Chebyshev `q` | Betting Clean `E[q]` (`B=4` / `B=inf`) | Betting Max Type-I (`B=inf`) | `>= 2x` vs `q=91` in `<= 4` batches? |
|---|---|---|---|---|---|---|---|---|---|---|
| `0.05` (Primary) | TTJ28 (`WR`) | `0.0104` | `0.0416` | `173.53` | `49` | `1,541` | `3,280` | `175.00` / `136.81` | `0.0295` | **NO** (impossible by Wald LB) |
| `0.05` (Primary) | VB200 (`WoR`) | `0.0000` | `0.0500` | `58.40` | `52` | `600` | `1,520` | `64.00` / `64.00` | `0.0352` | **NO** (impossible by WoR floor `52`) |
| `0.10` (Secondary) | TTJ28 (`WR`) | `0.0104` | `0.0728` | `67.82` | `26` | `386` | `1,388` | `108.72` / `75.01` | `0.0331` | **NO** (Wald LB `67.82 > 45.5`) |
| `0.10` (Secondary) | VB200 (`WoR`) | `0.0000` | `0.1000` | `28.43` | `27` | `150` | `720` | `64.00` / `34.00` | `0.0344` | `B=inf` YES (`2.68x`); `B=4` NO (`64.00`) |
| `0.30` (Secondary) | TTJ28 (`WR`) | `0.0104` | `0.1975` | `16.95` | `9` | `43` | `363` | `27.00` / `19.63` | `0.0428` | **YES** (`3.37x` in `1.22` batches) |
| `0.30` (Secondary) | VB200 (`WoR`) | `0.0000` | `0.3000` | `8.40` | `9` | `17` | `187` | `32.00` / `11.00` | `0.0392` | **YES** (`2.84x` in `1.00` batch; `8.27x` `B=inf`) |

---

## 4. Figures

![Auditor comparison across TTJ28 and VB200](figures/exp06_auditor_comparison.png)

![Batching trade-offs, regime boundary, and time-uniform CS coverage](figures/exp06_batches_and_regime_boundary.png)

---

## 5. Limitations & Scientific Takeaways

1. **Why fixed `q = 91` could not be beaten by `2x` at `eps_tol = 0.05`:** `q = 91` was originally calibrated for an idealized **one-sided** noisy judge (`s = 0.66, alpha = 0`) at `eps_tol = 0.05`. Once `alpha > 0` (`TTJ28`) or even `alpha = 0` (`VB200`), any valid `delta = 0.05` auditor must respect the Neyman–Pearson / Wald / hypergeometric lower bound (`52` on `VB200` WoR, `173.5` on `TTJ28` WR). Against valid variance-unaware baselines (`Hoeffding` `q = 600`–`1,541` and `Lean v2 Chebyshev` `q = 1,520`–`3,280`), the betting CS cuts query cost by **`9.4x`–`24x`**.
2. **Finite-population WoR under noisy judges (`TTJ28`):** A WoR martingale certifies the realized finite-population flag mean `mu_fleet = (1/N) sum J_i`, NOT the latent defect rate `eps* = B/N`. To certify `eps* < eps_tol` on a small finite fleet with a noisy judge, either use the WR superpopulation martingale or inflate the null threshold to account for finite-population judge-noise variance (`O(sqrt(p_tol / N))`).
3. **Known `(s, alpha)` calibration:** This experiment uses the empirical frozen `(s, alpha)` rates; in deployment, `(s, alpha)` are estimated with uncertainty `delta_DT`, requiring the union-bound bridge (`delta + delta_DT`) from `scalable-oversight.md` §4(e).

**TLDR-end:** [potential-based-guarantees-for-ai: exp06-anytime-valid-audit] Step A regression reproduces Exp 02 bit-for-bit (`9/9` SHA-256, `7/7` pytest PASS); primary `eps_tol = 0.05` verdict is **`NOT_SUPPORTED`** because clean-fleet `E[q] <= 45.5` is information-theoretically impossible (`VB200` WoR floor `52`, `TTJ28` WR Wald LB `173.5`), while betting CS passes time-uniform CS coverage (`>= 0.9604`) and anytime Type-I (`<= 0.0352`) on WR & ideal WoR, exposes a finite-population noisy-judge WoR pitfall on `TTJ28` (`T1 = 0.3432`), and passes both gates at secondary `eps_tol = 0.30` (`2.84x`–`3.37x` fewer queries than `q = 91` in `<= 2` batches).
