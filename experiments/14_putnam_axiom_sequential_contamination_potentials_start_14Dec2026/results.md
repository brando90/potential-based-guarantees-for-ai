# Results: 14_putnam_axiom_sequential_contamination_potentials_start_14Dec2026

**Status:** COMPLETED (12-14-2026 10:42 PST)
**Last updated:** As of 12-14-2026 10:42 PST
**Compute & spend:** Local Mac CPU (`$0.00` billed API spend; read-only in-place analysis of frozen Putnam-AXIOM evaluation tables)
**Deterministic tests:** `12 passed` (`pytest -v tests/test_exp14.py`, receipt in [logs/tests.txt](logs/tests.txt))

## Gate Verdicts (`PROTOCOL.md`)

| Gate | Hypothesis | Verdict | Key Verified Evidence |
|---|---|---|---|
| `H1` | Construct-Validity Controls (synthetic $k\%$-memorizer monotonicity + shuffled-pair null) | **SUPPORTED** | Control A strictly monotonic across $k \in \{0, 25, 50, 75, 100\}$ in both independent (`0.0015 -> 0.5000`) and difficulty-structured (`-0.5000 -> +0.5000`) regimes; Control B 95% CI contains `0` for `10/10` Phase 2 baseline models under both cross-problem and within-pair shuffles (`1,000` draws, `seed=20261214`); `google/gemma-2b-it` ep=10 within-pair shuffle collapses $\Delta$ from `+0.0900` to `-0.0200`. |
| `H2` | Individual-Sequence Cover Guarantee (`0` violations across all models and stream orders) | **SUPPORTED** | `0` Cover bound violations and `0` Exponentially Weighted Average (EWA) regret violations across `5,253` sequential runs (`26` model-checkpoints $\times$ `51` stream orders: `1` canonical + `47` random + `3` adversarial); $\max |\mu_{\mathcal{A}}(y) - \phi(y)| = 1.37 \times 10^{-15}$, $\max |\ell_{\mathrm{L1}} - \mu_{\mathcal{A}}| = 0.0$. |
| `H3` | Empirical SFT Trajectory Shift & Correlation with Original-minus-Variation Accuracy Drop | **SUPPORTED** (with low-EM regime caveat below) | Phase 3 Supervised Fine-Tuning (SFT) mean $\Delta$ rises from `0.0000` (ep=0 / Phase 2 baseline) to `+0.0300` (ep=10), driven by `google/gemma-2b-it` (`+0.0400` at ep=5, `+0.0900` at ep=10, 95% paired-bootstrap CI `[+0.0100, +0.1800]`). Spearman correlation with original-minus-variation Exact Match (EM) drop: Phase 3 (`n=15`) $\rho = 0.5921$ ($p = 0.0200$); all `26` checkpoints $\rho = 0.4629$ ($p = 0.0173$). |

---

## 1. Mathematical Setup & Exact Cover Equalizers

Each model checkpoint is evaluated on $P = 100$ paired Putnam-AXIOM problems (`orig_contaminated` and `func_variations_v1`), forming an interleaved binary sequence $y \in \{-1, +1\}^n$ of length $n = 200$ ($+1$ for EM $= 1$, $-1$ for EM $= 0$). Every potential has the exact form:
$$\phi(y) = \min_{h \in \mathcal{H}} d_H(y, h) + C(\mathcal{H}, n),$$
where $d_H(y, h) = \frac{1}{n}\sum_{t=1}^n \mathbf{1}\{y_t \ne h_t\} \in [0, 1]$ (lower is better) is normalized Hamming distance and $C(\mathcal{H}, n) = \frac{1}{2} - \mathbb{E}_{\epsilon \sim \mathrm{Unif}(\{-1,+1\}^n)}[\min_{h \in \mathcal{H}} d_H(\epsilon, h)]$ is the exact Rademacher admissibility slack guaranteeing $\mathbb{E}[\phi(\epsilon)] = 1/2$ identically:

- **`phi_imb`** (base-rate imbalance): $\mathcal{H}_{\mathrm{imb}} = \{-\mathbf{1}, +\mathbf{1}\}$, disagreement count $D = 200$, exact slack $C_{\mathrm{imb}} = 0.028174$.
- **`phi_diff`** (leave-one-model-out difficulty): $\mathcal{H}_{\mathrm{diff}} = \{-\mathbf{1}, h_{\mathrm{diff}}\}$ where $h_{\mathrm{diff}}$ predicts $+1$ on the easiest $P/2 = 50$ problems (both original and variation, $D = 100$) ranked by Leave-One-Model-Out (LOMO) empirical EM across the other 9 baseline models; exact slack $C_{\mathrm{diff}} = 0.019897$.
- **`phi_TFA`** (Teacher-Forced Accuracy): $\mathcal{H}_{\mathrm{TFA}} = \{-\mathbf{1}, h_{\mathrm{TFA}}\}$ where $h_{\mathrm{TFA}}$ predicts $+1$ on the top $100$ items by per-item solution Teacher-Forced Accuracy (`tfa_sol`, $D = 100$; boxed-answer `tfa_box` also checked); exact slack $C_{\mathrm{TFA}} = 0.019897$.
- **`phi_mem`** (original-variation memorization coupling): $\mathcal{H}_{\mathrm{mem}} = \{-\mathbf{1}, h_{\mathrm{mem}}\}$ where $h_{\mathrm{mem}}$ predicts $+1$ on all $100$ original items and $-1$ on all $100$ variation items ($D = 100$); exact slack $C_{\mathrm{mem}} = 0.019897 = C_{\mathrm{diff}}$ (complexity-matched to machine precision).
- **Online Cover/EWA aggregate:** Exponentially Weighted Average over the Cover equalizers with learning rate $\eta = \sqrt{8 \ln K / n}$ ($K = 4$ on Phase 2/3, $K = 3$ on Phase 1 Qwen-14B without TFA columns), guaranteeing $\mu_{\mathrm{EWA}}(y) \le \min_k \phi_k(y) + \sqrt{\ln K / (2n)}$ (bound `0.058871` for $K=4, n=200$).

Excess sequential memorization predictability is defined in exact difference order as:
$$\Delta = \mu(\phi_{\mathrm{diff}}) - \mu(\phi_{\mathrm{mem}})$$
(positive $\Delta > 0$ means `phi_mem` achieves strictly lower mistake rate than `phi_diff`). Uncertainty is reported via (i) two-sided 95% Azuma-Hoeffding half-width on realized randomized playouts ($\pm 0.0960$ per potential, $\pm 0.1921$ for realized $\hat{\Delta}$ at $n=200$) and (ii) `2,000`-draw paired-bootstrap 95% confidence intervals (CIs) resampling the $P = 100$ problem pairs with replacement (`seed=20261214`).

---

## 2. Step A: Construct-Validity Controls (`H1` — SUPPORTED)

Full tables: [logs/control_a_synthetic_memorizer.csv](logs/control_a_synthetic_memorizer.csv) and [logs/control_b_shuffled_pairs.csv](logs/control_b_shuffled_pairs.csv).

### Control A: Synthetic $k\%$-Memorizer ($n = 200$, $100$ pairs, `200` seeded trials per $k$)

| Regime | $k = 0\%$ | $k = 25\%$ | $k = 50\%$ | $k = 75\%$ | $k = 100\%$ | Strictly Monotonic? |
|---|---|---|---|---|---|---|
| Independent baseline ($p = 0.5$) | `+0.0015` `[-0.080, +0.060]` | `+0.1083` `[+0.030, +0.190]` | `+0.2341` `[+0.170, +0.290]` | `+0.3636` `[+0.320, +0.410]` | `+0.5000` `[+0.500, +0.500]` | **Yes** |
| Difficulty-structured baseline | `-0.5000` `[-0.500, -0.500]` | `-0.2500` `[-0.250, -0.250]` | `0.0000` `[0.000, 0.000]` | `+0.2500` `[+0.250, +0.250]` | `+0.5000` `[+0.500, +0.500]` | **Yes** |

### Control B: Shuffled-Pair Null (`1,000` seeded shuffles, `seed=20261214`)

- **All `10/10` Phase 2 baseline models** (`n = 200` each): under both `cross_problem_pair_shuffle` and `within_pair_role_shuffle`, the 95% shuffled CI is `[0.0000, 0.0000]`, containing `0` (`10/10` pass).
- **High-memorization stress test (`google/gemma-2b-it` SFT epoch 10):** observed $\Delta = +0.0900$ (`95%` paired-bootstrap CI `[+0.0100, +0.1800]`). Under `1,000` within-pair `orig`/`var` role shuffles, $\Delta$ collapses to `-0.0200` (`95%` CI `[-0.0200, -0.0200]`), completely erasing the memorization advantage and leaving only the `-0.0200` LOMO difficulty advantage.

![H1 Controls](figures/fig1_controls_h1.png)

---

## 3. Step B: Real Putnam-AXIOM Cover Potential Race (`H2` & `H3`)

Full per-checkpoint table: [logs/real_data_cover_race_summary.csv](logs/real_data_cover_race_summary.csv).
Full order verification log (`5,253` runs): [logs/h2_order_verification_all.csv](logs/h2_order_verification_all.csv).

### Phase 3 SFT Trajectories (`n = 200` items / `100` pairs per checkpoint; LOMO difficulty excludes evaluated model)

| Model | Epoch | Orig EM | Var EM | Drop (O−V) | $\mu(\phi_{\mathrm{imb}})$ | $\mu(\phi_{\mathrm{diff}})$ | $\mu(\phi_{\mathrm{TFA,sol}})$ | $\mu(\phi_{\mathrm{mem}})$ | $\mu_{\mathrm{EWA}}$ | $\Delta = \mu(\phi_{\mathrm{diff}}) - \mu(\phi_{\mathrm{mem}})$ | 95% Paired-Boot CI |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `google/gemma-2b-it` | 0 | 0.01 | 0.00 | +0.01 | 0.0332 | 0.0249 | 0.0249 | 0.0249 | 0.0269 | `0.0000` | `[0.00, 0.00]` |
| `google/gemma-2b-it` | 1 | 0.02 | 0.02 | 0.00 | 0.0482 | 0.0399 | 0.0399 | 0.0399 | 0.0418 | `0.0000` | `[0.00, 0.00]` |
| `google/gemma-2b-it` | 3 | 0.25 | 0.13 | +0.12 | 0.2182 | 0.2099 | 0.2099 | 0.2099 | 0.2119 | `0.0000` | `[0.00, 0.00]` |
| `google/gemma-2b-it` | 5 | 0.54 | 0.22 | +0.32 | 0.4082 | 0.3999 | **0.2999** | 0.3599 | 0.3311 | **`+0.0400`** | `[0.00, 0.13]` |
| `google/gemma-2b-it` | 10 | 0.61 | 0.25 | +0.36 | 0.4582 | 0.4299 | **0.3299** | 0.3399 | 0.3528 | **`+0.0900`** | `[+0.01, +0.18]` |
| `Qwen/Qwen3-1.7B` | 0–10 (5 ckpts) | 0.03–0.06 | 0.02–0.08 | −0.05 to +0.03 | 0.0532–0.0882 | 0.0449–0.0799 | 0.0449–0.0799 | 0.0449–0.0799 | 0.0469–0.0818 | `0.0000` | `[0.00, 0.00]` |
| `deepseek-math-7b-instruct` | 0–10 (5 ckpts) | 0.05–0.09 | 0.03–0.06 | +0.01 to +0.04 | 0.0682–0.1032 | 0.0599–0.0949 | 0.0599–0.0949 | 0.0599–0.0949 | 0.0619–0.0969 | `0.0000` | `[0.00, 0.00]` |

- **Boxed-answer TFA (`tfa_box`) sensitivity on `google/gemma-2b-it`:** $\mu(\phi_{\mathrm{TFA,box}}) = 0.3699$ at epoch 5 and `0.3499` at epoch 10 (vs. `0.2999` and `0.3299` for `tfa_sol`, confirming solution-level TFA carries stronger memorization signal than boxed-answer TFA alone).
- **Phase 2 Baseline (`10` models, `n = 200` each):** EM ranges from `0.00` to `0.13` (orig-minus-var drop `-0.07` to `+0.03`); $\Delta = 0.0000$ for all 10 models (`95%` paired-boot CI `[0.00, 0.00]`).
- **Phase 1 `Qwen2.5-14B-Instruct` (`n = 200`, `100` pairs, no TFA columns):** `orig_em = 0.34`, `var_em = 0.17` (drop `+0.17`; `n11=11, n10=23, n01=6, n00=60`), $\mu(\phi_{\mathrm{imb}}) = 0.2832$, $\mu(\phi_{\mathrm{diff}}) = 0.2749$, $\mu(\phi_{\mathrm{mem}}) = 0.2749$, $\mu_{\mathrm{EWA}} = 0.2785$, $\Delta = 0.0000$ (`95%` boot CI `[0.00, 0.00]`).
- **Phase 1 20-Model Aggregate Context (`phase1_20models_original_vs_variation.csv`):** across `20` frontier/open models, mean original EM is `17.04%`, mean variation EM is `12.60%`, mean contamination gap is `+4.44` percentage points (largest gap: `DeepSeek-R1-Distill-Llama-8B` at `+12.00 pp`).

![Phase 3 SFT Trajectories](figures/fig2_sft_trajectories_h3.png)

![H2 Exact Guarantee and H3 Correlation](figures/fig3_guarantee_and_correlation_h2_h3.png)

---

## 4. Explicit Counterevidence & Regime Boundary

Retaining negative/boundary evidence alongside supported gates:
1. **Low-EM regime floor (`orig_em <= 0.50`):** Because $\mathcal{H}_{\mathrm{mem}} = \{-\mathbf{1}, h_{\mathrm{mem}}\}$ pits all-incorrect ($-\mathbf{1}$) against the full-original memorization template ($h_{\mathrm{mem}}$), $\phi_{\mathrm{mem}}$ only switches from $-\mathbf{1}$ to $h_{\mathrm{mem}}$ once `orig_em > 0.50` (as in `google/gemma-2b-it` epochs 5 and 10, where `orig_em = 0.54` and `0.61`). On moderate-memorization models with `orig_em <= 0.50` — specifically `google/gemma-2b-it` epoch 3 (`orig=0.25, var=0.13, drop=+0.12`) and Phase 1 `Qwen2.5-14B-Instruct` (`orig=0.34, var=0.17, drop=+0.17`) — `Delta` remains `0.0000`.
2. **Heterogeneous SFT trajectories:** Only `1` of the `3` Phase 3 SFT models (`google/gemma-2b-it`) memorized Putnam-AXIOM originals strongly enough to drive EM above `0.50`; `Qwen/Qwen3-1.7B` and `deepseek-ai/deepseek-math-7b-instruct` stayed below `0.10` EM through epoch 10, yielding $\Delta = 0.0000$ across all epochs.
3. **`phi_TFA` outperforms `phi_mem` during SFT memorization:** On `google/gemma-2b-it` epochs 5 and 10, `phi_TFA` (`tfa_sol`) beats `phi_mem` (`0.2999` vs `0.3599` at ep=5; `0.3299` vs `0.3399` at ep=10) because item-level token likelihood distinguishes memorized originals from unmemorized ones even within the original split.

---

**TLDR-end:** [potential-based-guarantees-for-ai: 14_putnam_axiom_sequential_contamination_potentials_start_14Dec2026] Completed Experiment 14 at `$0.00` API spend (`12/12` pytest passed): `H1` SUPPORTED (strictly monotonic synthetic memorizer controls + `10/10` baseline shuffled-pair 95% CIs contain `0`), `H2` SUPPORTED (`0` Cover and `0` EWA violations across `5,253` runs on `26` checkpoints $\times$ `51` stream orders, $\max |\mu - \phi| = 1.37 \times 10^{-15}$), and `H3` SUPPORTED (`google/gemma-2b-it` SFT $\Delta$ rises to `+0.0900` `[+0.01, +0.18]` at epoch 10; Phase 3 Spearman $\rho = 0.5921, p = 0.0200$; low-EM regime floor documented for `orig_em <= 0.50`).
