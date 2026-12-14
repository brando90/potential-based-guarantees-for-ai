# Results: Experiment 00 (Cover lemma numerical check)

Run on `12-14-2026` with `python3 scripts/cover_lemma_check.py`. Data: all $2^n$ binary sequences for $n\in\{4,6,8,10\}$ (16, 64, 256, 1024 sequences), enumerated exhaustively, so there is no sampling and no uncertainty interval.

| $n$ | Potential | $\mathbb E\phi$ | stability $\times n$ | $\max |q_t|$ | max identity error | deterministic vs randomized gap |
|---|---|---|---|---|---|---|
| 4 | imbalance, $C=1$ | 0.8125 | 1.0 | 1.0 | 0 | 0 |
| 4 | constant $1/2$ | 0.5 | 0.0 | 0 | 0 | 0 |
| 6 | imbalance, $C=1$ | 0.752 | 1.0 | 1.0 | $3.9\times10^{-16}$ | $2.2\times10^{-16}$ |
| 6 | constant $1/2$ | 0.5 | 0.0 | 0 | $5.6\times10^{-17}$ | 0 |
| 8 | imbalance, $C=1$ | 0.7168 | 1.0 | 1.0 | $2.2\times10^{-16}$ | 0 |
| 8 | constant $1/2$ | 0.5 | 0.0 | 0 | 0 | 0 |
| 10 | imbalance, $C=1$ | 0.6932 | 1.0 | 1.0 | $1.3\times10^{-15}$ | $3.3\times10^{-16}$ |
| 10 | constant $1/2$ | 0.5 | 0.0 | 0 | $5.6\times10^{-17}$ | 0 |

- For $n=10$, $\mathbb E\min\{\bar y,1-\bar y\}=0.377$, so the imbalance potential needs $C\approx 0.389$ to reach $\mathbb E\phi\ge 1/2$.
- A deterministic predictor can be forced to make $n$ mistakes by the adversary $y_t=-\operatorname{sign}(\hat y_t)$.

**Verdict:** `SUPPORTED` for the checked range ($n\le 10$): the identity and the deterministic-equals-randomized equality hold to floating-point precision. Not a proof; Lean formalization pending.

Raw output:

```
imbalance {'n': 4, 'Ephi': 0.8125, 'stab_x_n': 1.0, 'max_abs_q': 1.0, 'max_identity_err': 0, 'det_vs_rand': 0}
const {'n': 4, 'Ephi': 0.5, 'stab_x_n': 0.0, 'max_abs_q': 0, 'max_identity_err': 0, 'det_vs_rand': 0}
imbalance {'n': 6, 'Ephi': 0.752, 'stab_x_n': 1.0, 'max_abs_q': 1.0, 'max_identity_err': 3.885780586188048e-16, 'det_vs_rand': 2.220446049250313e-16}
const {'n': 6, 'Ephi': 0.5, 'stab_x_n': 0.0, 'max_abs_q': 0, 'max_identity_err': 5.551115123125783e-17, 'det_vs_rand': 0}
imbalance {'n': 8, 'Ephi': 0.7168, 'stab_x_n': 1.0, 'max_abs_q': 1.0, 'max_identity_err': 2.220446049250313e-16, 'det_vs_rand': 0}
const {'n': 8, 'Ephi': 0.5, 'stab_x_n': 0.0, 'max_abs_q': 0, 'max_identity_err': 0, 'det_vs_rand': 0}
imbalance {'n': 10, 'Ephi': 0.6932, 'stab_x_n': 1.0, 'max_abs_q': 1.0, 'max_identity_err': 1.3322676295501878e-15, 'det_vs_rand': 3.3306690738754696e-16}
const {'n': 10, 'Ephi': 0.5, 'stab_x_n': 0.0, 'max_abs_q': 0, 'max_identity_err': 5.551115123125783e-17, 'det_vs_rand': 0}
n=10 E min = 0.377 needed C = 0.3891
det adversary: y_t=-sign(yhat_t) gives n mistakes
```
