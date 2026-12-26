# Experiment 04 Results: Bandit Replay over Formal-Verification Environments from Anarres' Vero Repeated Measurement

**Experiment folder:** `experiments/04_rl_formal_verification_env_bandit_replay_start_14Dec2026/`
**Date:** 12-14-2026 (As of 12-26-2026, local Mac CPU, `\$0.00` billed API spend; updated for QA finding `M10`: full 2-replicate pairwise token/turn cost accounting)
**Pre-registered protocol:** [PROTOCOL.md](PROTOCOL.md)
**Final Pre-Registered Verdict:** **`NOT_SUPPORTED`** — **H1 PASS** (exact regression reproduction), **H2 PASS** (contextual Inverse Gap Weighting reaches **1.55x** uniform yield at budget 16, 95% bootstrap confidence interval `[1.52x, 1.58x]`), **H3 FAIL** (50/50 split-half best-arm stability is **77.78%** exact independent and **66.67%** synchronized on mixed-group count, below the 80% gate, exposing severe concentration fragility).

---

## 1. Executive Summary & Decision-Rule Evaluation

All claims below are **numerically checked** from deterministic seeded scripts (`seed=20261214`, `n=2,000` replays, `n=2,000` bootstrap resamples) over public Anarres Vero grade receipts read in-place from `/Users/brandomiranda/anarres/data/formal-verification/vero/results/repeated-measurement.codex-sol-v2/` (harness: Python 3.11.6, NumPy 2.2.6, Matplotlib 3.10.7, pytest 9.0.3; compute: local Apple Silicon CPU, ~35 s wall time).

| Gate | Pre-Registered Criterion ([PROTOCOL.md](PROTOCOL.md)) | Measured Value (Exact `n`, 95% CI) | Status | Claim Label |
|---|---|---|---|---|
| **H1 (Regression)** | Reproduce `1,653 / 2,776` strict passes & `289` mixed specification groups | `1,653 / 2,776` (`59.55%`), `289 / 694` mixed groups (`0` diffs at `tol=1e-12` vs `measurement.json`) | **PASS** | numerically checked |
| **H2 (Yield Ratio at B=16)** | Bandit yield ratio `>= 1.5x` uniform with 95% CI excluding `1.0` at budget `T = 16` | **IGW**: `1.55x` (`[1.52x, 1.58x]`, `31.52` vs `20.32` mixed groups/attempt, `n = 2,000` replays). Secondary per-spec binary replay: `1.58x` (`[1.53x, 1.62x]`). Non-contextual `Exp3.S` (`1.15x`) & `discounted_UCB` (`1.15x`) do not reach `1.5x`. | **PASS** | numerically checked |
| **H3 (Split-Half Stability)** | Best-arm identity stable in `>= 80%` of 50/50 split halves | Primary (`mixed_count`): **77.78%** exact independent (`1,008 / 1,296`), **76.60%** MC (`[74.70%, 78.55%]`, `n = 2,000`), **66.67%** synchronized (`2 / 3`). `mixed_rate`: **67.90%** exact independent, **33.33%** synchronized. *(Sensitivity: token-normalized $\rho$: **83.33%** exact indep., **66.67%** sync.)* | **FAIL** | numerically checked |
| **Secondary (Cover Potential)** | Expected mistake rate $\ell(A; y) \le \phi(y)$ on every realized signal sequence | **0 / 40,000** primary violations (and **0 / 40,000** secondary violations); `max(loss - phi) = 0.00e+00`. Non-vacuous on `94.2%` of IGW sequences at `T = 32` (`mean phi = 0.3464 < 0.50`). | **PASS** | numerically checked (exact enumeration for `n=4,8`; Lean core in `lean/CoverPotential.lean`) |
| **Overall Verdict** | `SUPPORTED` iff H1 AND H2 AND H3 pass | **H1 PASS, H2 PASS, H3 FAIL** -> **`NOT_SUPPORTED`** (concentration fragility) | **`NOT_SUPPORTED`** | numerically checked |

---

## 2. Step A: Regression Check & Data Granularity

Running [scripts/run_regression.py](scripts/run_regression.py) invokes Anarres' frozen aggregator (`aggregate_codex_sol_measurements.py`) read-only on `results/repeated-measurement.codex-sol-v2/grades/` and compares the output against `measurement.json` ([logs/regression.txt](logs/regression.txt)):

- **Exact match:** `0` differences across all fields (`tol=1e-12`).
- **Headline counts:** `32` attempts (`31` scored, `1` policy-caused integrity failure `arithmetic-v2-proof-sol-v2-r02` due to `native_decide`), `1,653 / 2,776` strict specification passes (`0.595461`), `289` mixed specification groups (`151` proof + `138` codeproof out of `694` total groups), `177.798M` total model tokens, `3.742` agent wall hours, `\$134.54` planning USD.
- **Signal concentration across the 4 development repositories:** 100% of mixed specification groups come from 2 of 4 repositories (`arithmetic-v2` and `verified-bitmasks`); `piggybank-v2` (`92/92` passes in both modes) and `primepy` (`36/36` passes in both modes) contribute `0` mixed groups.

### Released Granularity & Arms (`K = 8` arms = 4 repositories × 2 modes)

The release includes full **per-attempt, per-specification** binary strict outcomes (`0` or `1`) and per-attempt cost (`model_tokens`, `turns`, `tool_calls`, `agent_wall_seconds`) for all `32` attempts (`8` arms × `4` replicates `r01..r04`).

| Arm (`repository:mode`) | Specs ($S_a$) | Full Mixed ($G=4$) | Mean Pairwise Mixed ($G=2$) | Pairwise Mixed Rate | Mean Tokens (M) | Mean Turns | Signal Repo? |
|---|---:|---:|---:|---:|---:|---:|---|
| `arithmetic-v2:proof` | 191 | 112 | 65.33 | 0.3421 | 7.254 | 100.0 | Yes |
| `arithmetic-v2:codeproof` | 191 | 96 | 54.50 | 0.2853 | 7.584 | 100.0 | Yes |
| `verified-bitmasks:codeproof` | 124 | 42 | 22.83 | 0.1841 | 7.912 | 100.0 | Yes |
| `verified-bitmasks:proof` | 124 | 39 | 20.50 | 0.1653 | 6.966 | 100.0 | Yes |
| `piggybank-v2:proof` | 23 | 0 | 0.00 | 0.0000 | 2.724 | 60.8 | No |
| `piggybank-v2:codeproof` | 23 | 0 | 0.00 | 0.0000 | 2.805 | 64.0 | No |
| `primepy:proof` | 9 | 0 | 0.00 | 0.0000 | 3.650 | 72.0 | No |
| `primepy:codeproof` | 9 | 0 | 0.00 | 0.0000 | 5.554 | 84.0 | No |

### Oblivious Offline Replay Model & Documented Approximation Bias

- **Primary replay (Per-Attempt Pairwise-Replicate Mixed-Group Yield):** Pulling arm $a$ at attempt $t$ samples one of the $\binom{4}{2} = 6$ distinct replicate pairs $(r, r')$ uniformly and observes $M_t = \sum_{s=1}^{S_a} \mathbf{1}[y_{a,r,s} \neq y_{a,r',s}]$ mixed-outcome specifications (normalized reward $r_t = M_t / 191 \in [0, 1]$). By identity, $\mathbb{E}[M_t] = \frac{1}{4}\,\text{AdvantageMass}(a)$, directly matching Anarres' frozen leave-one-out advantage-mass estimand.
- **Secondary replay (Per-Specification Binary Indicator):** Pulling arm $a$ samples one specification $s \sim \text{Unif}(1\dots S_a)$ and observes $r_t = \mathbf{1}[0 < k_{a,s} < 4] \in \{0, 1\}$.
- **Oblivious approximation bias (documented):** (1) **Static policy:** All 32 Vero attempts were generated by a fixed hosted policy (`GPT-5.6 Sol`); online RL would update the policy after each step, creating non-stationarity absent from static replay. (2) **Resampling with replacement from $G = 4$ replicates:** Sampling from 6 empirical replicate pairs per arm reuses finite empirical draws; variance reflects within-arm replicate heterogeneity (including the single `native_decide` integrity failure in `arithmetic-v2:proof` `r02`) rather than fresh policy rollouts. (3) **Pre-RL feature advantage for IGW:** `IGW` uses 3 static features known from `probe-queue.codex-sol-v2.json` before any rollout (`[1.0, z(log(S_a)), is_proof]`); because repository size $S_a$ strongly correlates with mixed-group yield on this 4-repo panel, structured contextual generalization (`d = 3 < K = 8`) gives `IGW` a large finite-budget advantage over unstructured `Exp3.S` and `discounted_UCB`, which may not generalize if a future large repository is either trivial (`100%` pass) or impossible (`0%` pass).

---

## 3. Step B & C: Offline Bandit Replay Results

Full logs: [logs/replay.txt](logs/replay.txt), [logs/replay_summary.json](logs/replay_summary.json), [logs/replay_summary.csv](logs/replay_summary.csv).
Metric definitions: **Yield/Attempt** = mean mixed-outcome specification groups found per attempt (higher is better); **Ratio vs. Uniform** = Policy Yield / Uniform Yield (higher is better, 95% paired bootstrap CI over `n = 2,000` replays); **Cum. Regret** = $T \cdot \mu^\star - \sum_{t=1}^T M_t$ vs. oracle best fixed arm `arithmetic-v2:proof` (`65.33` mixed groups/attempt; lower is better); **Signal Share** = fraction of attempts on `{arithmetic-v2, verified-bitmasks}` (range `[0, 1]`); **Mixed / Mtok** and **Mixed / 100 Turns** charge the full 2-replicate pair cost (`tokens[r1] + tokens[r2]` and `turns[r1] + turns[r2]`, since observing a pairwise disagreement requires running both replicates; QA `M10` fix correcting an earlier `0.5*(r1+r2)` 2x undercharge).

### Primary Replay Table (Pairwise-Replicate Mixed Groups per Attempt, `n = 2,000` replays, `seed = 20261214`)

| Budget ($T$) | Policy | Yield / Attempt [95% CI] | Ratio vs. Uniform [95% CI] | Cum. Regret (mixed grps) | Signal-Repo Share | Mixed / Mtok | Mixed / 100 Turns |
|---:|---|---:|---:|---:|---:|---:|---:|
| 4 | `uniform` | 20.27 `[19.65, 20.92]` | 1.00x `[1.00, 1.00]` | 180.3 | 0.5035 | 1.82 | 11.89 |
| 4 | `Exp3.S` | 21.29 `[20.57, 21.98]` | 1.05x `[1.01, 1.10]` | 176.2 | 0.5125 | 1.90 | 12.44 |
| 4 | `discounted_UCB` | 20.38 `[19.87, 20.93]` | 1.01x `[0.97, 1.05]` | 179.8 | 0.4993 | 1.84 | 11.98 |
| 4 | `IGW` | 23.61 `[22.83, 24.31]` | 1.16x `[1.11, 1.22]` | 166.9 | 0.5474 | 2.06 | 13.64 |
| 4 | `oracle_best_arm` | 65.37 `[64.72, 66.01]` | 3.23x `[3.12, 3.34]` | -0.2 | 1.0000 | 4.51 | 32.69 |
| 8 | `uniform` | 20.70 `[20.26, 21.13]` | 1.00x `[1.00, 1.00]` | 357.1 | 0.5079 | 1.85 | 12.13 |
| 8 | `Exp3.S` | 22.39 `[21.87, 22.89]` | 1.08x `[1.05, 1.11]` | 343.6 | 0.5262 | 1.98 | 13.04 |
| 8 | `discounted_UCB` | 20.35 `[20.12, 20.59]` | 0.98x `[0.96, 1.01]` | 359.8 | 0.5000 | 1.83 | 11.96 |
| 8 | `IGW` | 27.16 `[26.55, 27.77]` | 1.31x `[1.27, 1.36]` | 305.4 | 0.5927 | 2.31 | 15.49 |
| 8 | `oracle_best_arm` | 65.79 `[65.35, 66.21]` | 3.18x `[3.11, 3.25]` | -3.6 | 1.0000 | 4.53 | 32.89 |
| **16** | `uniform` | 20.32 `[20.03, 20.62]` | 1.00x `[1.00, 1.00]` | 720.1 | 0.4978 | 1.83 | 11.95 |
| **16** | `Exp3.S` | 23.41 `[23.00, 23.82]` | 1.15x `[1.13, 1.18]` | 670.7 | 0.5469 | 2.04 | 13.53 |
| **16** | `discounted_UCB` | 23.46 `[23.21, 23.68]` | 1.15x `[1.13, 1.18]` | 670.0 | 0.5438 | 2.05 | 13.57 |
| **16** | **`IGW`** | **31.52 `[31.05, 31.98]`** | **1.55x `[1.52, 1.58]`** | **541.1** | **0.6575** | **2.58** | **17.57** |
| **16** | `oracle_best_arm` | 65.76 `[65.44, 66.09]` | 3.24x `[3.18, 3.29]` | -6.9 | 1.0000 | 4.53 | 32.88 |
| 32 | `uniform` | 20.21 `[19.99, 20.43]` | 1.00x `[1.00, 1.00]` | 1443.9 | 0.4956 | 1.83 | 11.90 |
| 32 | `Exp3.S` | 24.82 `[24.53, 25.10]` | 1.23x `[1.21, 1.25]` | 1296.5 | 0.5706 | 2.13 | 14.23 |
| 32 | `discounted_UCB` | 25.76 `[25.59, 25.93]` | 1.27x `[1.26, 1.29]` | 1266.5 | 0.5822 | 2.20 | 14.71 |
| 32 | `IGW` | 36.44 `[36.11, 36.80]` | 1.80x `[1.78, 1.83]` | 924.5 | 0.7232 | 2.87 | 19.88 |
| 32 | `oracle_best_arm` | 65.48 `[65.27, 65.70]` | 3.24x `[3.20, 3.28]` | -4.6 | 1.0000 | 4.51 | 32.74 |

![Bandit Yield and Ratio](figures/fig1_bandit_yield_and_regret.png)

### Secondary Sensitivity Check at Budget 16 (Per-Specification Binary Indicator, `n = 2,000` replays)

Under binary per-specification mixed-group indicator rewards ($r_t \in \{0, 1\}$), the exact same ranking holds at `T = 16`: `IGW` achieves `0.3435` (`[0.3368, 0.3504]`) vs. `uniform` `0.2177` (`[0.2132, 0.2221]`), a **1.58x** ratio (`[1.53x, 1.62x]`), with `70.10%` of budget on signal-bearing repositories. `Exp3.S` (`1.25x`) and `discounted_UCB` (`1.28x`) remain below `1.5x`.

---

## 4. Concentration Fragility: 50/50 Split-Half Best-Arm Stability (H3)

Partitioning each arm's 4 attempts into two disjoint 2-attempt halves (`(r01, r02)` vs `(r03, r04)`, etc.) measures how often the identity of the best arm flips across random 50% splits of the attempts:

| Ranking Criterion | Exact Independent Agreement (`n = 1,296`) | MC Independent Agreement (`n = 2,000`, 95% CI) | Synchronized Agreement (`n = 3`) | Exact Half-Winner Share |
|---|---:|---:|---:|---|
| **Mixed-group count (Primary)** | **0.7778** (`1,008 / 1,296`) | 0.7660 `[0.7470, 0.7855]` | **0.6667** (`2 / 3`) | `arith:proof` 63.7%, `arith:codeproof` 33.3%, `bitmasks:*` 2.9% |
| **Mixed-group rate** | **0.6790** (`880 / 1,296`) | 0.6650 `[0.6445, 0.6845]` | **0.3333** (`1 / 3`) | `arith:proof` 62.5%, `arith:codeproof` 27.5%, `bitmasks:*` 10.0% |
| **Token-normalized $\rho$ (`/Mtok`)** *(sensitivity)* | 0.8333 (`1,080 / 1,296`) | 0.8295 `[0.8130, 0.8445]` | **0.6667** (`2 / 3`) | `arith:proof` 66.9%, `arith:codeproof` 30.6%, `bitmasks:*` 2.5% |

**Finding (Concentration Fragility):** Even though `arithmetic-v2:proof` is the hindsight-best arm over all 4 attempts, its lead over `arithmetic-v2:codeproof` is fragile under 2-vs-2 splits: in `arithmetic-v2:proof`, splitting `(r01, r02)` vs `(r03, r04)` yields only `37` vs `19` mixed specs (because `r02` is the `native_decide` `0/191` integrity failure), whereas `(r02, r04)` yields `103`. Consequently, best-arm identity flips in **22.2%** of independent 50/50 splits on mixed-group count and **32.1%** on mixed-group rate, failing the pre-registered `80%` stability gate.

![Concentration and Split-Half Stability](figures/fig2_concentration_and_stability.png)

---

## 5. Secondary Table: Cover (1965) Potential-Based Per-Sequence Mistake Bound

For each realized attempt sequence, let $y_t = +1$ if attempt $t$ yielded nonzero mixed-group signal ($M_t > 0$) and $y_t = -1$ otherwise. We evaluate Cover's exact equalizer predictor $q_t = T(\phi_t(y_{1:t-1}, -1) - \phi_t(y_{1:t-1}, +1))$ using the exact $1/T$-stable potential $\phi(y) = \frac{\min(k, T-k)}{T} + c_T$ with exact shift $c_T = \frac{1}{2} - \mathbb{E}[\min(K, T-K)/T]$ so $\mathbb{E}_{\epsilon \sim \text{Unif}(\{\pm 1\}^T)}[\phi(\epsilon)] = \frac{1}{2}$ (full table in [logs/cover_summary.csv](logs/cover_summary.csv)).

| Budget ($T$) | Policy | Mean Signal Rate | Mean $\ell(A; y)$ | Mean $\phi(y)$ | $\max(\ell - \phi)$ | Violations (`/2,000`) | Non-Vacuous ($\phi < 0.5$) |
|---:|---|---:|---:|---:|---:|---:|---:|
| 4 | `uniform` | 0.5035 | 0.50025 | 0.50025 | `0.00e+00` | 0 | 62.5% |
| 4 | `IGW` | 0.5474 | 0.48037 | 0.48037 | `0.00e+00` | 0 | 66.0% |
| 4 | `oracle_best_arm` | 1.0000 | 0.18750 | 0.18750 | `0.00e+00` | 0 | 100.0% |
| 16 | `uniform` | 0.4978 | 0.50003 | 0.50003 | `0.00e+00` | 0 | 45.4% |
| 16 | `Exp3.S` | 0.5469 | 0.48144 | 0.48144 | `0.00e+00` | 0 | 52.9% |
| 16 | `discounted_UCB` | 0.5438 | 0.55435 | 0.55435 | `0.00e+00` | 0 | 5.7% |
| 16 | `IGW` | 0.6575 | 0.42135 | 0.42135 | `0.00e+00` | 0 | 73.7% |
| 16 | `oracle_best_arm` | 1.0000 | 0.09819 | 0.09819 | `0.00e+00` | 0 | 100.0% |
| 32 | `uniform` | 0.4956 | 0.50074 | 0.50074 | `0.00e+00` | 0 | 36.8% |
| 32 | `Exp3.S` | 0.5706 | 0.47263 | 0.47263 | `0.00e+00` | 0 | 53.7% |
| 32 | `discounted_UCB` | 0.5822 | 0.48780 | 0.48780 | `0.00e+00` | 0 | 59.5% |
| 32 | `IGW` | 0.7232 | 0.34643 | 0.34643 | `0.00e+00` | 0 | 94.2% |
| 32 | `oracle_best_arm` | 1.0000 | 0.06997 | 0.06997 | `0.00e+00` | 0 | 100.0% |

Every single sequence across all 40,000 primary replays and 40,000 secondary replays satisfies $\ell(A; y) = \phi(y)$ with **0 bound violations**. As `IGW` concentrates attempts on signal-bearing repositories (`72.3%` at `T = 32`), the Cover per-sequence bound drops well below `0.50` (`0.3464`, non-vacuous on `94.2%` of sequences).

![Cover Potential Bound](figures/fig3_cover_potential_bound.png)

---

## 6. Verification & Artifacts

- **Deterministic unit tests:** `8 / 8` passed ([tests/test_exp04.py](tests/test_exp04.py), output in [logs/tests.txt](logs/tests.txt)).
- **Scripts:** [scripts/run_regression.py](scripts/run_regression.py), [scripts/run_bandit_replay.py](scripts/run_bandit_replay.py), [scripts/generate_figures.py](scripts/generate_figures.py).
- **Logs & aggregates:** [logs/regression.txt](logs/regression.txt), [logs/replay.txt](logs/replay.txt), [logs/replay_summary.json](logs/replay_summary.json), [logs/replay_summary.csv](logs/replay_summary.csv), [logs/cover_summary.csv](logs/cover_summary.csv), [logs/tests.txt](logs/tests.txt).

**TLDR-end:** [potential-based-guarantees-for-ai: Experiment 04] Reproduced Anarres Vero's `1,653/2,776` strict passes and `289` mixed groups with zero diffs; contextual IGW achieves `1.55x` uniform yield at budget 16 (`[1.52x, 1.58x]`, H2 PASS) with `0/40,000` Cover potential bound violations, but 50/50 split-half best-arm stability is only `77.78%` (`< 80%`, H3 FAIL), yielding final pre-registered verdict **`NOT_SUPPORTED`** (concentration fragility).
