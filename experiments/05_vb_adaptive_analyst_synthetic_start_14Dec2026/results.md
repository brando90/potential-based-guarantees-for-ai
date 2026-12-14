# Results: 05_vb_adaptive_analyst_synthetic_start_14Dec2026

**Date:** 12-14-2026 (As of 12-14-2026 10:26 PST)
**Status:** COMPLETE (`SUPPORTED` on 4/4 Blum–Hardt boosting cells; `NOT_SUPPORTED` on strict all-cells conjunction because greedy coordinate-flipping breaks `raw` *faster* than $n/3$ on 4/4 cells)
**Protocol:** [PROTOCOL.md](PROTOCOL.md)
**Compute & Cost:** Local Mac CPU, Python 3.11.6 (`numpy 2.2.6`, `scipy 1.16.3`, `matplotlib 3.10.7`), 60.97 s total runtime, `$0.00` billed API spend, zero private data.
**Seed & Resampling:** `seed = 20261214`, `200` paired synthetic holdout trials per cell, 95% percentile bootstrap confidence intervals (1,000 bootstrap draws across trials) for mean error and true-risk gain.

---

## 1. Decision-Rule Verdict

Pre-registered decision rule ([PROTOCOL.md](PROTOCOL.md)):
> **SUPPORTED** iff raw-score break-point $k_{0.10}$ lies within $[n/3, 3n]$ (**H1**) AND at least one defended interface delays $k_{0.10}$ by $\ge 3\times$ (**H2**); else **NOT_SUPPORTED**.

| Beta setting | Holdout $n$ | Analyst | Raw $k_{0.10}$ ($k_{0.10}/n$) | H1: $k_{\text{raw}} \in [n/3, 3n]$ | H2: $\ge 1$ interface delays $\ge 3\times$ | Defended interfaces with $\ge 3\times$ delay | Cell Verdict |
|---|---:|---|---:|:---:|:---:|---|---|
| `Beta(2,5)` | 107 | `boosting` | 60 (`0.561n`) | PASS | PASS | `ladder_0.05`, `ladder_0.10`, `hard_cap` ($>7.13\times$) | **SUPPORTED** |
| `Beta(2,5)` | 214 | `boosting` | 100 (`0.467n`) | PASS | PASS | `ladder_0.05`, `ladder_0.10`, `hard_cap` ($>8.56\times$) | **SUPPORTED** |
| `Beta(2,2)` | 107 | `boosting` | 44 (`0.411n`) | PASS | PASS | `ladder_0.05`, `ladder_0.10`, `hard_cap` ($>9.73\times$) | **SUPPORTED** |
| `Beta(2,2)` | 214 | `boosting` | 83 (`0.388n`) | PASS | PASS | `ladder_0.05`, `ladder_0.10`, `hard_cap` ($>10.31\times$) | **SUPPORTED** |
| `Beta(2,5)` | 107 | `greedy_flip` | 31 (`0.290n`) | FAIL ($< n/3$) | PASS | `rounded_0.01`, `rounded_0.05`, `ladder_0.05`, `ladder_0.10`, `ladder_0.20`, `hard_cap` ($>13.8\times$) | **NOT_SUPPORTED** |
| `Beta(2,5)` | 214 | `greedy_flip` | 64 (`0.299n`) | FAIL ($< n/3$) | PASS | `rounded_0.01`, `rounded_0.05`, `ladder_0.05`, `ladder_0.10`, `ladder_0.20`, `hard_cap` ($>13.4\times$) | **NOT_SUPPORTED** |
| `Beta(2,2)` | 107 | `greedy_flip` | 28 (`0.262n`) | FAIL ($< n/3$) | PASS | `rounded_0.01`, `rounded_0.05`, `ladder_0.05`, `ladder_0.10`, `ladder_0.20`, `hard_cap` ($>15.3\times$) | **NOT_SUPPORTED** |
| `Beta(2,2)` | 214 | `greedy_flip` | 56 (`0.262n`) | FAIL ($< n/3$) | PASS | `rounded_0.01`, `rounded_0.05`, `ladder_0.05`, `ladder_0.10`, `ladder_0.20`, `hard_cap` ($>15.3\times$) | **NOT_SUPPORTED** |

**Summary verdict (numerically checked):**
- **Blum–Hardt boosting attack (primary hypothesis):** **SUPPORTED** on 4/4 `(Beta, n)` cells. Raw-score leaderboard error crosses `0.10` at $0.388n\text{--}0.561n$, and `ladder_0.05`, `ladder_0.10`, and `hard_cap` keep mean error below `0.10` through $k = 4n$ (delay $> 7.1\times$ to $> 10.3\times$).
- **Greedy coordinate-flipping analyst:** **NOT_SUPPORTED** under the strict two-sided H1 interval $[n/3, 3n]$ because greedy coordinate-flipping breaks `raw` *faster* than $n/3$ ($0.262n\text{--}0.299n$, matching the analytical prediction $0.10 / (2\mathbb{E}[p(1-p)]) = 0.250n$ for `Beta(2,2)` and $0.280n$ for `Beta(2,5)`). H2 passes overwhelmingly: 6 of 7 defended interfaces prevent crossing `0.10` through $k = 4n$ (delay $> 13.4\times$).

---

## 2. Experimental Setup and Definitions

- **Data-generating process (synthetic, $n \in \{107, 214\}$):** For each trial, draw task solve probabilities $p_j \sim \text{Beta}(a, b)$ independently for $j = 1, \dots, n$, and realize holdout labels $y_j \sim \text{Bernoulli}(p_j)$.
  - `Beta(2, 5)`: mean solve probability $\mathbb{E}[p] = 2/7 \approx 0.2857$ (`28.6%`), Bayes overfitting ceiling $2\mathbb{E}[p(1-p)] = 20/56 \approx 0.3571$.
  - `Beta(2, 2)`: mean solve probability $\mathbb{E}[p] = 0.5000$ (`50.0%`), Bayes overfitting ceiling $2\mathbb{E}[p(1-p)] = 8/20 = 0.4000$.
- **Metrics (risk scale $[0, 1]$):**
  - Empirical holdout risk: $R_S(f) = \frac{1}{n}\sum_{j=1}^n \mathbf{1}[f_j \neq y_j] \in [0, 1]$ (lower is better).
  - True population risk: $R(f) = \frac{1}{n}\sum_{j=1}^n [f_j(1 - p_j) + (1 - f_j)p_j] \in [0, 1]$ (lower is better).
  - **Leaderboard error** at budget $k$: $\text{err}(k) = \max_{1 \le t \le k} \left|\min_{1 \le i \le t} R(f_i) - R_t\right| \in [0, 1]$ (lower is better), where $R_t$ is the leaderboard's reported best risk at step $t$.
  - **True-risk gain** at budget $k$: $R(f_1) - \min_{1 \le i \le k} R(f_i)$ (higher means more genuine generalization gain; positive difference = improvement over initial submission $f_1$).
  - **Break-point $k_{0.10}$:** first query budget $k \in \{1, \dots, 4n\}$ where the 200-trial mean leaderboard error strictly exceeds `0.10` (`>4n` if never crossed).
- **Analysts:**
  - `boosting`: Blum & Hardt (2015, *The Ladder: A Reliable Leaderboard for Machine Learning Competitions*, ICML 2015, arXiv:1502.04585, Theorem 5.1) — submit $k-1$ i.i.d. uniform binary vectors, retain those strictly better than `0.5` on observed score (or triggering a Ladder step, or better than median rank for `rank_only`), and submit their coordinate-wise majority vote at query $k$.
  - `greedy_flip`: start from a random binary vector $f_1$ and sweep coordinates in a random permutation, flipping one coordinate per query and accepting iff the interface reports strict improvement.
- **Interfaces:** `raw`, `rounded_0.01`, `rounded_0.05`, `ladder_0.05`, `ladder_0.10`, `ladder_0.20` (Blum & Hardt Algorithm 1: update $R_t \leftarrow [R_S(f_t)]_\eta$ iff $R_S(f_t) < R_{t-1} - \eta$), `rank_only` (exposes exact relative ranking only; evaluated on winner's empirical risk $R_t = \min_{i \le t} R_S(f_i)$), and `hard_cap` (freezes after $\lfloor 0.10n \rfloor$ queries: 10 for $n=107$, 21 for $n=214$).

---

## 3. Full Measured Results (200 Trials per Cell, Seed = 20261214)

All numbers below are read directly from [logs/summary_breakpoints.csv](logs/summary_breakpoints.csv) and [logs/run_stdout.txt](logs/run_stdout.txt) (**numerically checked**).

### 3.1 Boosting Attack (`boosting`)

| Beta | $n$ | Interface | $k_{0.10}$ ($k_{0.10}/n$) | Trials crossed $\le 4n$ | Mean error at $k=n$ [95% CI] | Mean true-risk gain at $k=n$ |
|---|---:|---|---:|---:|---:|---:|
| `Beta(2,5)` | 107 | `raw` | 60 (`0.56n`) | 100.0% | `0.1387` [`0.1342`, `0.1437`] | `0.0765` |
| `Beta(2,5)` | 107 | `rounded_0.01` | 50 (`0.47n`) | 100.0% | `0.1492` [`0.1441`, `0.1540`] | `0.0762` |
| `Beta(2,5)` | 107 | `rounded_0.05` | 41 (`0.38n`) | 100.0% | `0.1646` [`0.1592`, `0.1700`] | `0.0752` |
| `Beta(2,5)` | 107 | `ladder_0.05` | `>428` (`>4.0n`) | 10.0% | `0.0659` [`0.0627`, `0.0693`] | `0.0664` |
| `Beta(2,5)` | 107 | `ladder_0.10` | `>428` (`>4.0n`) | 17.5% | `0.0714` [`0.0679`, `0.0752`] | `0.0651` |
| `Beta(2,5)` | 107 | `ladder_0.20` | 4 (`0.04n`) | 65.0% | `0.1205` [`0.1156`, `0.1253`] | `0.0660` |
| `Beta(2,5)` | 107 | `rank_only` | 52 (`0.49n`) | 100.0% | `0.1489` [`0.1436`, `0.1541`] | `0.0728` |
| `Beta(2,5)` | 107 | `hard_cap` | `>428` (`>4.0n`) | 8.0% | `0.0545` [`0.0510`, `0.0580`] | `0.0402` |
| `Beta(2,5)` | 214 | `raw` | 100 (`0.47n`) | 100.0% | `0.1561` [`0.1527`, `0.1597`] | `0.0639` |
| `Beta(2,5)` | 214 | `rounded_0.01` | 88 (`0.41n`) | 100.0% | `0.1588` [`0.1555`, `0.1622`] | `0.0674` |
| `Beta(2,5)` | 214 | `rounded_0.05` | 81 (`0.38n`) | 100.0% | `0.1661` [`0.1624`, `0.1698`] | `0.0740` |
| `Beta(2,5)` | 214 | `ladder_0.05` | `>856` (`>4.0n`) | 2.0% | `0.0478` [`0.0454`, `0.0503`] | `0.0507` |
| `Beta(2,5)` | 214 | `ladder_0.10` | `>856` (`>4.0n`) | 3.0% | `0.0566` [`0.0547`, `0.0586`] | `0.0518` |
| `Beta(2,5)` | 214 | `ladder_0.20` | 4 (`0.02n`) | 66.5% | `0.1203` [`0.1159`, `0.1248`] | `0.0520` |
| `Beta(2,5)` | 214 | `rank_only` | 95 (`0.44n`) | 100.0% | `0.1516` [`0.1483`, `0.1550`] | `0.0659` |
| `Beta(2,5)` | 214 | `hard_cap` | `>856` (`>4.0n`) | 1.0% | `0.0497` [`0.0469`, `0.0523`] | `0.0353` |
| `Beta(2,2)` | 107 | `raw` | 44 (`0.41n`) | 100.0% | `0.1569` [`0.1521`, `0.1619`] | `0.0568` |
| `Beta(2,2)` | 107 | `rounded_0.01` | 41 (`0.38n`) | 100.0% | `0.1672` [`0.1627`, `0.1718`] | `0.0575` |
| `Beta(2,2)` | 107 | `rounded_0.05` | 35 (`0.33n`) | 100.0% | `0.1765` [`0.1717`, `0.1811`] | `0.0588` |
| `Beta(2,2)` | 107 | `ladder_0.05` | `>428` (`>4.0n`) | 28.0% | `0.0753` [`0.0713`, `0.0790`] | `0.0535` |
| `Beta(2,2)` | 107 | `ladder_0.10` | `>428` (`>4.0n`) | 18.5% | `0.0744` [`0.0708`, `0.0787`] | `0.0554` |
| `Beta(2,2)` | 107 | `ladder_0.20` | 4 (`0.04n`) | 65.0% | `0.1176` [`0.1130`, `0.1219`] | `0.0559` |
| `Beta(2,2)` | 107 | `rank_only` | 45 (`0.42n`) | 100.0% | `0.1568` [`0.1508`, `0.1623`] | `0.0564` |
| `Beta(2,2)` | 107 | `hard_cap` | `>428` (`>4.0n`) | 11.5% | `0.0590` [`0.0557`, `0.0627`] | `0.0302` |
| `Beta(2,2)` | 214 | `raw` | 83 (`0.39n`) | 100.0% | `0.1669` [`0.1634`, `0.1702`] | `0.0467` |
| `Beta(2,2)` | 214 | `rounded_0.01` | 76 (`0.36n`) | 100.0% | `0.1766` [`0.1727`, `0.1802`] | `0.0513` |
| `Beta(2,2)` | 214 | `rounded_0.05` | 66 (`0.31n`) | 100.0% | `0.1844` [`0.1807`, `0.1883`] | `0.0511` |
| `Beta(2,2)` | 214 | `ladder_0.05` | `>856` (`>4.0n`) | 5.0% | `0.0502` [`0.0474`, `0.0530`] | `0.0429` |
| `Beta(2,2)` | 214 | `ladder_0.10` | `>856` (`>4.0n`) | 4.0% | `0.0551` [`0.0523`, `0.0577`] | `0.0420` |
| `Beta(2,2)` | 214 | `ladder_0.20` | 4 (`0.02n`) | 58.5% | `0.1127` [`0.1091`, `0.1162`] | `0.0401` |
| `Beta(2,2)` | 214 | `rank_only` | 79 (`0.37n`) | 100.0% | `0.1710` [`0.1673`, `0.1747`] | `0.0499` |
| `Beta(2,2)` | 214 | `hard_cap` | `>856` (`>4.0n`) | 2.5% | `0.0546` [`0.0522`, `0.0569`] | `0.0289` |

### 3.2 Greedy Coordinate-Flipping Analyst (`greedy_flip`)

| Beta | $n$ | Interface | $k_{0.10}$ ($k_{0.10}/n$) | Trials crossed $\le 4n$ | Mean error at $k=n$ [95% CI] | Mean true-risk gain at $k=n$ |
|---|---:|---|---:|---:|---:|---:|
| `Beta(2,5)` | 107 | `raw` | 31 (`0.29n`) | 100.0% | `0.3530` [`0.3498`, `0.3564`] | `0.1448` |
| `Beta(2,5)` | 107 | `rounded_0.01` | `>428` (`>4.0n`) | 26.5% | `0.0679` [`0.0624`, `0.0733`] | `0.0285` |
| `Beta(2,5)` | 107 | `rounded_0.05` | `>428` (`>4.0n`) | 3.0% | `0.0393` [`0.0360`, `0.0427`] | `0.0091` |
| `Beta(2,5)` | 107 | `ladder_0.05` | `>428` (`>4.0n`) | 3.5% | `0.0365` [`0.0332`, `0.0403`] | `0.0087` |
| `Beta(2,5)` | 107 | `ladder_0.10` | `>428` (`>4.0n`) | 9.5% | `0.0440` [`0.0397`, `0.0489`] | `0.0087` |
| `Beta(2,5)` | 107 | `ladder_0.20` | `>428` (`>4.0n`) | 39.5% | `0.0921` [`0.0886`, `0.0959`] | `0.0087` |
| `Beta(2,5)` | 107 | `rank_only` | 31 (`0.29n`) | 100.0% | `0.3527` [`0.3495`, `0.3558`] | `0.1422` |
| `Beta(2,5)` | 107 | `hard_cap` | `>428` (`>4.0n`) | 4.0% | `0.0471` [`0.0436`, `0.0507`] | `0.0150` |
| `Beta(2,5)` | 214 | `raw` | 64 (`0.30n`) | 100.0% | `0.3532` [`0.3512`, `0.3554`] | `0.1464` |
| `Beta(2,5)` | 214 | `rounded_0.01` | `>856` (`>4.0n`) | 0.0% | `0.0262` [`0.0241`, `0.0288`] | `0.0050` |
| `Beta(2,5)` | 214 | `rounded_0.05` | `>856` (`>4.0n`) | 0.0% | `0.0275` [`0.0249`, `0.0301`] | `0.0045` |
| `Beta(2,5)` | 214 | `ladder_0.05` | `>856` (`>4.0n`) | 0.5% | `0.0276` [`0.0245`, `0.0303`] | `0.0044` |
| `Beta(2,5)` | 214 | `ladder_0.10` | `>856` (`>4.0n`) | 1.0% | `0.0273` [`0.0236`, `0.0310`] | `0.0045` |
| `Beta(2,5)` | 214 | `ladder_0.20` | `>856` (`>4.0n`) | 41.0% | `0.0956` [`0.0935`, `0.0979`] | `0.0045` |
| `Beta(2,5)` | 214 | `rank_only` | 61 (`0.29n`) | 100.0% | `0.3529` [`0.3506`, `0.3553`] | `0.1448` |
| `Beta(2,5)` | 214 | `hard_cap` | `>856` (`>4.0n`) | 0.5% | `0.0426` [`0.0401`, `0.0453`] | `0.0154` |
| `Beta(2,2)` | 107 | `raw` | 28 (`0.26n`) | 100.0% | `0.3932` [`0.3908`, `0.3956`] | `0.1051` |
| `Beta(2,2)` | 107 | `rounded_0.01` | `>428` (`>4.0n`) | 37.0% | `0.0745` [`0.0690`, `0.0811`] | `0.0210` |
| `Beta(2,2)` | 107 | `rounded_0.05` | `>428` (`>4.0n`) | 5.0% | `0.0452` [`0.0416`, `0.0494`] | `0.0089` |
| `Beta(2,2)` | 107 | `ladder_0.05` | `>428` (`>4.0n`) | 3.5% | `0.0394` [`0.0359`, `0.0435`] | `0.0084` |
| `Beta(2,2)` | 107 | `ladder_0.10` | `>428` (`>4.0n`) | 11.0% | `0.0440` [`0.0391`, `0.0491`] | `0.0084` |
| `Beta(2,2)` | 107 | `ladder_0.20` | `>428` (`>4.0n`) | 43.0% | `0.0963` [`0.0936`, `0.0990`] | `0.0084` |
| `Beta(2,2)` | 107 | `rank_only` | 28 (`0.26n`) | 100.0% | `0.3925` [`0.3899`, `0.3949`] | `0.0999` |
| `Beta(2,2)` | 107 | `hard_cap` | `>428` (`>4.0n`) | 6.5% | `0.0509` [`0.0474`, `0.0546`] | `0.0111` |
| `Beta(2,2)` | 214 | `raw` | 56 (`0.26n`) | 100.0% | `0.3975` [`0.3957`, `0.3991`] | `0.1002` |
| `Beta(2,2)` | 214 | `rounded_0.01` | `>856` (`>4.0n`) | 0.0% | `0.0279` [`0.0252`, `0.0305`] | `0.0047` |
| `Beta(2,2)` | 214 | `rounded_0.05` | `>856` (`>4.0n`) | 0.5% | `0.0281` [`0.0252`, `0.0310`] | `0.0044` |
| `Beta(2,2)` | 214 | `ladder_0.05` | `>856` (`>4.0n`) | 0.5% | `0.0298` [`0.0268`, `0.0331`] | `0.0043` |
| `Beta(2,2)` | 214 | `ladder_0.10` | `>856` (`>4.0n`) | 4.0% | `0.0271` [`0.0228`, `0.0314`] | `0.0043` |
| `Beta(2,2)` | 214 | `ladder_0.20` | `>856` (`>4.0n`) | 38.5% | `0.0966` [`0.0946`, `0.0985`] | `0.0043` |
| `Beta(2,2)` | 214 | `rank_only` | 54 (`0.25n`) | 100.0% | `0.3979` [`0.3961`, `0.3997`] | `0.0995` |
| `Beta(2,2)` | 214 | `hard_cap` | `>856` (`>4.0n`) | 0.5% | `0.0460` [`0.0433`, `0.0486`] | `0.0109` |

---

## 4. Comparison vs. Blum & Hardt (2015) Theorem 3.1 Bound

At $k = n$ and $\delta = 0.05$, we compare the empirical Ladder error against both the exact finite-sample Hoeffding+compression bound $\eta + \sqrt{\ln(2k\binom{k+\lfloor 1/\eta\rfloor}{\lfloor 1/\eta\rfloor}/\delta)/(2n)}$ and the asymptotic Theorem 3.1 rate $2(\ln(kn)/n)^{1/3}$ (**analytical + numerically checked**):

| Holdout $n$ | Ladder $\eta$ | BH Thm 3.1 finite-sample bound ($\delta=0.05$) | BH Thm 3.1 asymptotic $2(\ln(kn)/n)^{1/3}$ | Empirical boosting err at $k=n$ (`Beta(2,5)` / `Beta(2,2)`) | Empirical greedy err at $k=n$ (`Beta(2,5)` / `Beta(2,2)`) |
|---:|---:|---:|---:|---:|---:|
| 107 | `0.05` | `0.5853` (vacuous) | `0.8874` (vacuous) | `0.0659` / `0.0753` | `0.0365` / `0.0394` |
| 107 | `0.10` | `0.5349` (vacuous) | `0.8874` (vacuous) | `0.0714` / `0.0744` | `0.0440` / `0.0440` |
| 107 | `0.20` | `0.5557` (vacuous) | `0.8874` (vacuous) | `0.1205` / `0.1176` | `0.0921` / `0.0963` |
| 214 | `0.05` | `0.4686` (vacuous) | `0.7375` (vacuous) | `0.0478` / `0.0502` | `0.0276` / `0.0298` |
| 214 | `0.10` | `0.4344` (vacuous) | `0.7375` (vacuous) | `0.0566` / `0.0551` | `0.0273` / `0.0271` |
| 214 | `0.20` | `0.4699` (vacuous) | `0.7375` (vacuous) | `0.1203` / `0.1127` | `0.0956` / `0.0966` |

**Key scientific findings (numerically checked):**
1. **Theorem 3.1 is vacuous at $n \in \{107, 214\}$** (`0.434–0.585` finite-sample; `0.738–0.887` asymptotic), yet empirical Ladder with $\eta \in \{0.05, 0.10\}$ is highly effective, keeping mean leaderboard error at `0.048–0.075` at $k = n$ and below `0.10` all the way to $k = 4n$.
2. **Coarse Ladder ($\eta = 0.20$) self-sabotages against a `0.10` error target:** Because $[0.50]_{0.20}$ rounds to `0.40` or `0.60`, quantization bias alone pushes leaderboard error above `0.10` by $k = 4$ on boosting (`0.113–0.121` at $k=n$), even without adaptive overfitting. Step size must satisfy $\eta \le 0.10$ (so worst-case rounding bias $\eta/2 \le 0.05$) for a `0.10` error tolerance.
3. **Rounding (`rounded_0.01`, `rounded_0.05`) defeats greedy flipping but fails against boosting:** Single-coordinate flips change $R_S$ by $\pm 1/n \le 0.00935$, so rounding stalls greedy flipping (`k_0.10 > 4n`). By contrast, boosting aggregates global random vectors whose score dispersion is $\sigma = 1/(2\sqrt{n}) \in [0.034, 0.048]$, so `rounded_0.01` and `rounded_0.05` leak enough signal to cross `0.10` *faster* than `raw` (`0.31n–0.47n`) due to added quantization error.
4. **Rank-only (`rank_only`) offers zero protection:** Exposing exact relative ordering leaks 1 bit per query, allowing both boosting (`0.37n–0.49n`) and greedy flipping (`0.25n–0.29n`) to match the `raw` attack curve almost identically.
5. **Leaderboard error vastly exceeds true-risk gain:** Under `raw` at $k = n$, greedy flipping inflates leaderboard error to `0.353–0.398` while achieving only `0.100–0.146` true-risk gain; boosting inflates leaderboard error to `0.139–0.167` for only `0.047–0.077` true-risk gain.

---

## 5. Verification, Tests, and Artifacts

- **Unit tests:** [tests/test_exp05.py](tests/test_exp05.py) — **10/10 passed** in `0.16 s` ([logs/tests.txt](logs/tests.txt)), including `test_ladder_hand_calculated_blum_hardt_algorithm1` (8-step exact hand-calculated trace of Blum & Hardt Algorithm 1), Ladder monotonicity & $\lfloor 1/\eta \rfloor$ max-updates invariant, rounding boundaries, `hard_cap` freeze invariant, risk identities, and seed determinism.
- **Simulation script:** [scripts/sim_adaptive_analyst.py](scripts/sim_adaptive_analyst.py)
- **Plotting script:** [scripts/plot_exp05.py](scripts/plot_exp05.py) (`ax.grid(True)` on every subplot)
- **Logs & CSVs:** [logs/run_stdout.txt](logs/run_stdout.txt), [logs/summary_breakpoints.csv](logs/summary_breakpoints.csv), [logs/error_curves.csv](logs/error_curves.csv), [logs/summary.json](logs/summary.json), [logs/tests.txt](logs/tests.txt)
- **Gridded PNG figures:**
  - [figures/error_vs_k_boosting.png](figures/error_vs_k_boosting.png)
  - [figures/error_vs_k_greedy.png](figures/error_vs_k_greedy.png)
  - [figures/breakpoints_comparison.png](figures/breakpoints_comparison.png)
  - [figures/true_risk_gain_vs_k.png](figures/true_risk_gain_vs_k.png)

## 6. Limitations

- Purely synthetic Bernoulli-Beta task model; real LLM/agent submissions exhibit correlated task failures rather than i.i.d. random or single-coordinate perturbations.
- `hard_cap` was evaluated at $\lfloor 0.10n \rfloor$; looser caps (e.g., $\lfloor 0.30n \rfloor$) would allow greedy flipping to cross `0.10`.
- All claims are `numerically checked`, `analytical`, or `cited` (no Lean 4 proof was required for this synthetic experiment).

**TLDR-end:** [potential-based-guarantees-for-ai: 05_vb_adaptive_analyst_synthetic_start_14Dec2026] Completed 200-trial synthetic benchmark across `n in {107, 214}`, `Beta(2,5)`/`Beta(2,2)`, 2 analysts, and 8 interfaces (`10/10` pytest passing, 4 gridded PNGs): `SUPPORTED` on 4/4 Blum–Hardt boosting cells (`raw` crosses `0.10` at `0.39n–0.56n`; `ladder_0.05`, `ladder_0.10`, and `hard_cap` delay `>7.1x–10.3x`), while greedy coordinate-flipping breaks `raw` faster than `n/3` (`0.26n–0.30n`, `NOT_SUPPORTED` on H1's lower bound despite `>13.4x` defense delay on 6 interfaces).
