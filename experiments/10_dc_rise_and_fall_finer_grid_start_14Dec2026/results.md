# Experiment 10 Results: Finer Time Grid for the Alignment Rise-and-Fall (The Difficulty Confound)

**Doc link:** <https://github.com/brandomiranda/potential-based-guarantees-for-ai/blob/main/experiments/10_dc_rise_and_fall_finer_grid_start_14Dec2026/results.md>

**As of:** 12-14-2026 (10:44 PST) · **Status:** COMPLETE · **Pre-Registered Verdict:** **`NOT_SUPPORTED`** (`2/4` gates passed: Gate `(a)` PASS, Gate `(b)` PASS, Gate `(c)` FAIL, Gate `(d)` FAIL).

> **Claim label:** All empirical findings below are **numerically checked** from committed trajectory logs in [`logs/cell_test_trajectories.csv`](logs/cell_test_trajectories.csv), [`logs/stratum_test_trajectories.csv`](logs/stratum_test_trajectories.csv), [`logs/analysis_summary.json`](logs/analysis_summary.json), and [`logs/run_metadata.json`](logs/run_metadata.json). No model weight checkpoints were saved.

---

## 1. Executive Summary

We executed the full pre-registered 5-width sweep (`200` trajectories = `5` hidden widths `{32, 64, 128, 256, 384}` × `5` exposure mixtures `q in {0.1, 0.2, 0.5, 0.8, 0.9}` × `8` fresh seeds `{10101, 10202, 10303, 10404, 10505, 10606, 10707, 10808}`, disjoint from Experiment 06 seeds `{6101..6808}`) on the exact Experiment 06 compositional carry-marginal-matched 3-digit addition design (`180` eligible sums `< 1000`, `7,200` training pairs per mixture, `2,880` fixed test items, exact `50.0%` ones-column and `50.0%` tens-column carry rates, `0.0%` hundreds-column carry rate, `0` split overlap). After `500` balanced warmup updates (`q = 0.5`), each trajectory ran `6,000` intervention updates with AdamW (`lr = 1e-3`, `weight_decay = 1e-4`, `batch_size = 256`) and logged test accuracy (`%`, range `[0, 100]`, higher is better) and cross-entropy loss (`bits/answer`, range `[0, ∞)`, lower is better) every `100` updates (`61` checkpoints, `t in {0, 100, ..., 6000}`).

**Core scientific outcome:**
- **Capacity-decoupling rise-and-fall is strongly confirmed on both accuracy and bits scales:** Every width exhibits a sharp interior peak and substantial late decay in alignment half-contrast $A_{\text{acc}}(t)$ (Gate `(a)` **PASS**) and in bits-scale half-contrast $A_{\text{bits}}(t)$ (ruling out an accuracy-saturation-only artifact). Peak update $t^*_{\text{acc}}(w)$ decreases strictly with width (`3200 -> 1600 -> 600 -> 200 -> 100` updates; Spearman $\rho = -1.000$, 95% CI `[-1.000, -1.000]`, Gate `(b)` **PASS**), as does $t^*_{\text{bits}}(w)$ (`2600 -> 900 -> 800 -> 300 -> 200`; $\rho = -1.000$, 95% CI `[-1.000, -0.975]`).
- **Two pre-registered auxiliary predictions are falsified at wider widths ($w \ge 128$):**
  1. **Gate `(c)` FAIL:** While $A_{\text{bits}}(t)$ stays strictly positive across all $t \ge 100$ and has an interior peak at every width, it peaks earlier than $A_{\text{acc}}(t)$ only at narrow widths (`w=32`: `2600` vs `3200`; `w=64`: `900` vs `1600`) and peaks **100–200 updates later** than $A_{\text{acc}}(t)$ at wider widths (`w=128`: `800` vs `600`; `w=256`: `300` vs `200`; `w=384`: `200` vs `100`).
  2. **Gate `(d)` FAIL:** While the late crossover exposure at the largest width (`w=384, t=6000`) is clearly above `0.50` ($q^*(384, 6000) = 0.673$, 95% CI `[0.649, 0.712]`), the peak crossover exposure $q^*(w, t^*_{\text{acc}})$ lies within `0.50 ± 0.05` only at `w=32` (`0.535`) and `w=64` (`0.544`), and exceeds `0.55` at `w=128` (`0.569`, 95% CI `[0.555, 0.583]`), `w=256` (`0.555`, `[0.540, 0.574]`), and `w=384` (`0.599`, `[0.571, 0.622]`).

Because [`PROTOCOL.md`](PROTOCOL.md) specifies **`SUPPORTED` iff all four gates `(a)`–`(d)` hold**, the overall pre-registered verdict is **`NOT_SUPPORTED`**.

---

## 2. Timing Gate, Compute, and Harness

- **Hardware & environment:** Local Mac (`DNa81a129.SUNet`, 10 CPU cores, Python `3.11.6`, PyTorch `2.7.0`, NumPy `2.2.6`, `torch.use_deterministic_algorithms(True)`). Billed API spend: `\$0.00`.
- **CPU vs Apple Metal Performance Shaders (MPS) timing benchmark** ([`scripts/benchmark_timing.py`](scripts/benchmark_timing.py), [`logs/timing_benchmark.json`](logs/timing_benchmark.json)):
  - `width=32`: CPU 1-thread `3.756 s`, CPU 2-thread `3.339 s`, Apple MPS `39.653 s` (CPU 1-thread is `10.6×` faster than MPS for batch-256 small multi-layer perceptrons (MLPs)).
  - `width=128`: CPU 1-thread `3.934 s`, CPU 2-thread `6.518 s`, Apple MPS `37.610 s`.
  - `width=384`: CPU 1-thread `8.053 s`, CPU 2-thread `13.005 s`, Apple MPS `45.515 s`.
  - Extrapolated 8-worker CPU wall time for all `5` widths (`200` trajectories): `2.13 min` (`127.9 s`), well below the `15 min` gate, so all `5` widths `{32, 64, 128, 256, 384}` × `8` seeds were executed in full.
- **Actual full-sweep wall-clock time** ([`logs/run_metadata.json`](logs/run_metadata.json)): **`315.32 s` (`5.26 min`)** across `8` parallel CPU workers (`1` thread/worker) for all `200` trajectories (`48,800` cell trajectory rows, `24,400` stratum trajectory rows). Mean per-trajectory time by width: `w=32`: `5.38 s`, `w=64`: `6.40 s`, `w=128`: `9.12 s`, `w=256`: `16.40 s`, `w=384`: `22.07 s`.

---

## 3. Metric Definitions and Uncertainty

- **Data & split:** Fixed Experiment 06 test split (`n = 2,880` total items = `720` items per carry cell `(0,0)`, `(1,0)`, `(0,1)`, `(1,1)` across `180` eligible sums).
- **Primary contrast (Pure compositional carry, matching Experiment 06 primary gate & memo §4.1–4.3):**
  - Composed two-carry chain cell `(1,1)` (`cell_id = 3`, `n = 720` test items) minus isolated single-carry stratum `(1,0)+(0,1)` (`stratum = 1`, `n = 1,440` test items).
  - Accuracy lead: $\text{lead}_{\text{acc}}(q, t) = \text{Acc}_{(1,1)}(q, t) - \text{Acc}_{S_1}(q, t)$ in percentage points (`pp`, range `[-100, +100]`, positive = two-carry outperforms single-carry).
  - Bits lead: $\text{lead}_{\text{bits}}(q, t) = \text{Bits}_{S_1}(q, t) - \text{Bits}_{(1,1)}(q, t)$ in `bits/answer` (positive = two-carry has lower cross-entropy loss than single-carry).
  - Alignment half-contrast: $A(t) = \tfrac{1}{2}[\text{lead}(0.9, t) - \text{lead}(0.1, t)]$ (higher = stronger exposure-induced ranking reversal).
  - Crossover exposure $q^*(t)$: piecewise-linear interpolation of $\text{lead}(q, t) = 0$ across $q \in \{0.1, 0.2, 0.5, 0.8, 0.9\}$ (higher $q^* > 0.5$ means two-carry requires more than `50%` exposure to tie single-carry).
- **Uncertainty:** 95% percentile bootstrap confidence intervals (CIs) resampling `n = 8` complete seed blocks with replacement (`20,000` draws, deterministic `bootstrap_seed = 20261214`).

---

## 4. Gate-by-Gate Evaluation (Primary Pure Compositional Contrast)

| Gate | Pre-registered Criterion | Outcome | Key Evidence (8-seed estimate `[95% bootstrap CI]`) |
|---|---|---|---|
| **Gate (a)** | $A_{\text{acc}}(t)$ has an interior peak ($0 < t^* < 6000$) and positive late drop to $t=6000$ for all widths $\ge 64$ | **PASS** | Interior peaks at all widths (`64: 1600`, `128: 600`, `256: 200`, `384: 100`; also `32: 3200`). Late drops `18.42–47.16 pp` with all 95% CI lower bounds $\ge 16.14\text{ pp}$. |
| **Gate (b)** | Peak update $t^*_{\text{acc}}(w)$ decreases with width (negative Spearman $\rho$ across widths) | **PASS** | $t^*_{\text{acc}} = [3200, 1600, 600, 200, 100]$; Spearman $\rho = -1.000$ `[-1.000, -1.000]` ($p = 1.40 \times 10^{-24}$). Bits scale also $\rho = -1.000$ `[-1.000, -0.975]`. |
| **Gate (c)** | $A_{\text{bits}}(t)$ stays positive, is non-monotone (interior peak), and peaks earlier than $A_{\text{acc}}(t)$ | **FAIL** | Stays $>0$ (all widths) and has sharp interior peaks (all widths, late drops `0.318–2.031 bits/answer`), **but** $t^*_{\text{bits}} < t^*_{\text{acc}}$ holds only at `w=32, 64` (`-600`, `-700` updates) and **reverses** at `w=128, 256, 384` (`+200`, `+100`, `+100` updates later than accuracy). |
| **Gate (d)** | $q^*(t^*)$ within `0.50 ± 0.05` at peak and $q^*(384, 6000) > 0.50$ late for largest width | **FAIL** | Late `w=384` passes strongly: $q^*(384, 6000) = 0.673$ `[0.649, 0.712]`. **But** peak $q^*(t^*_{\text{acc}})$ is in `[0.45, 0.55]` only at `w=32` (`0.535`) and `w=64` (`0.544`), exceeding `0.55` at `w=128` (`0.569` `[0.555, 0.583]`), `w=256` (`0.555` `[0.540, 0.574]`), and `w=384` (`0.599` `[0.571, 0.622]`). |

---

## 5. Per-Width Quantitative Summary (Primary Pure Compositional Contrast, `n = 8` Fresh Seeds)

| Width | $t^*_{\text{acc}}$ `[95% CI]` | $A_{\text{acc}}(t^*)$ (pp) | $A_{\text{acc}}(6000)$ (pp) | Drop $t^* \to 6000$ (pp) | $t^*_{\text{bits}}$ `[95% CI]` | $A_{\text{bits}}(t^*)$ (bits) | $A_{\text{bits}}(6000)$ (bits) | $t^*_{\text{acc}} - t^*_{\text{bits}}$ | $q^*(t^*_{\text{acc}})$ `[95% CI]` | $q^*(6000)$ `[95% CI]` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **32** | `3200` `[2600, 3400]` | `51.12` `[45.95, 57.86]` | `23.70` `[18.43, 29.84]` | `+27.41` `[20.63, 33.87]` | `2600` `[1700, 2600]` | `2.795` `[2.465, 3.245]` | `1.162` `[1.055, 1.256]` | `+600` `[+100, +1500]` | `0.535` `[0.492, 0.583]` | `0.615` `[0.573, 0.671]` |
| **64** | `1600` `[1400, 1600]` | `54.21` `[49.99, 58.36]` | `7.05` `[5.32, 8.95]` | `+47.16` `[43.67, 50.43]` | `900` `[800, 1100]` | `2.461` `[2.096, 2.877]` | `0.430` `[0.334, 0.539]` | `+700` `[+500, +800]` | `0.544` `[0.520, 0.568]` | `0.668` `[0.580, 0.765]` |
| **128** | `600` `[500, 700]` | `48.11` `[44.71, 52.68]` | `4.39` `[3.64, 5.12]` | `+43.72` `[40.27, 48.23]` | `800` `[500, 800]` | `1.326` `[1.189, 1.497]` | `0.324` `[0.261, 0.383]` | `-200` `[-200, +100]` | `0.569` `[0.555, 0.583]` | `0.684` `[0.616, 0.759]` |
| **256** | `200` `[200, 200]` | `41.22` `[35.46, 46.35]` | `4.47` `[3.98, 4.95]` | `+36.75` `[31.28, 41.79]` | `300` `[300, 300]` | `1.027` `[0.902, 1.125]` | `0.363` `[0.311, 0.416]` | `-100` `[-200, -100]` | `0.555` `[0.540, 0.574]` | `0.634` `[0.600, 0.680]` |
| **384** | `100` `[100, 100]` | `22.56` `[20.29, 24.48]` | `4.14` `[3.61, 4.76]` | `+18.42` `[16.14, 20.53]` | `200` `[100, 200]` | `0.650` `[0.613, 0.701]` | `0.332` `[0.293, 0.362]` | `-100` `[-100, 0]` | `0.599` `[0.571, 0.622]` | `0.673` `[0.649, 0.712]` |

### Secondary Sensitivity Check: Stratum-Level Contrast (`S_comp` `(0,0)+(1,1)` vs `S_iso` `(1,0)+(0,1)`, `n = 1,440` vs `1,440`)

All four gate outcomes are identical on the stratum-level contrast (`NOT_SUPPORTED`: Gate `(a)` PASS, Gate `(b)` PASS with $\rho_{\text{acc}} = -1.000$ and $t^*_{\text{acc}} = [3200, 1600, 600, 200, 100]$, Gate `(c)` FAIL with $t^*_{\text{bits}} = [2100, 900, 700, 300, 200]$, Gate `(d)` FAIL). Full numbers are saved in [`logs/analysis_summary.json`](logs/analysis_summary.json).

---

## 6. Figures

1. **Alignment half-contrast rise-and-fall (accuracy & bits scales):** [`figures/alignment_rise_and_fall.png`](figures/alignment_rise_and_fall.png)
2. **Peak update vs width and crossover exposure $q^*(t)$ trajectories:** [`figures/peak_time_and_qstar.png`](figures/peak_time_and_qstar.png)

---

## 7. Verification & Tests

- **Deterministic pytest suite:** [`tests/test_exp10.py`](tests/test_exp10.py) → **`6 passed in 2.99s`** (log: [`logs/tests.txt`](logs/tests.txt)).
  - Verified fresh seeds disjoint from Experiment 06, exact `180` eligible answers / `7,200` train / `2,880` test / `0` split overlap / exact `50%` ones- and tens-column carry invariance, column-addition oracle, `q*` interpolation, deterministic training step reproducibility, complete `200 × 61` trajectory tables, generated figures, and zero `.pt`/`.pth` model weight files.

---

## 8. Limits and Scientific Takeaways

1. **Why Gate `(c)` failed at $w \ge 128$:** At high capacity, the argmax decision boundary flips early (`100–600` updates) so accuracy-scale lead peaks quickly, whereas cross-entropy log-loss continues widening confidence margins between majority and minority strata for another `100–200` updates before both strata approach near-zero loss. Importantly, $A_{\text{bits}}(t)$ is still strongly non-monotone with a large late drop at every width, so the rise-and-fall is **not** merely an accuracy-saturation artifact.
2. **Why Gate `(d)` failed at $w \ge 128$:** Even at peak alignment, composed two-carry `(1,1)` already exhibits a non-trivial structural offset relative to isolated single-carry at larger widths (`q* = 0.555–0.599`), which grows further to `0.634–0.684` by `t = 6000`.
3. **Scope limit:** Tested under AdamW only (as in Experiment 06); testing plain SGD and finer early checkpoints (`t = 20, 40, 60, 80, 100`) at `w = 256, 384` would resolve the exact sub-100-step peak of `w = 384`.

---

**TLDR-end:** [potential-based-guarantees-for-ai: exp10-rise-and-fall-finer-grid] Ran all 5 widths `{32, 64, 128, 256, 384}` × 5 mixtures × 8 fresh seeds (`200` trajectories, `61` checkpoints, `315.32 s` on 8-worker CPU; `6/6` pytest passed). Pre-registered verdict is **`NOT_SUPPORTED`**: Gates `(a)` (interior peaks for $w \ge 64$) and `(b)` (Spearman $\rho = -1.000$ peak shift with width) **PASS**, while Gates `(c)` (bits-scale peaks `100–200` updates *later* than accuracy at $w \ge 128$, though strictly positive and non-monotone) and `(d)` ($q^*(t^*) > 0.55$ at $w \ge 128$, though late $q^*(384, 6000) = 0.673 > 0.50$) **FAIL**.
