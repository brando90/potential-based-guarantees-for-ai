# Results: Experiment 18 — Order-Only Multiset Effects (E2), Burst-Injection Memory Kernel (E3), and Piecewise Cover & Hedge on RLVR Streams (E5)

**Doc link:** <https://github.com/brandomiranda/potential-based-guarantees-for-ai/blob/main/experiments/18_dc_order_only_memory_kernel_and_piecewise_cover_start_14Dec2026/results.md>

**As of:** 12-14-2026 (completed on local Mac CPU, 8 parallel 1-thread PyTorch workers, `$0.00` billed API spend).

## Gate Verdicts Summary

| Hypothesis | Strict Pre-Registered Gate | Nuanced Finding |
|---|---|---|
| **H1 (E2: Order-Only Multiset Sweep)** | **`NOT_SUPPORTED`** (strict all-width >50% smoothing sub-gate missed at `w=32`: ratio `0.571`) | **Core claims strongly supported:** opposite-sign recency leads at all 4 widths (`134.07`–`199.21 pp` spread on the exact same `4,680`-pair multiset), spread shrinks with width (seed-level Spearman $\rho = -0.6360$, $p = 9.16 \times 10^{-5}$, $n = 32$), and smoothing reduces the adversarial lead at all 4 widths (`42.9%` at `w=32`; `92.7%`–`99.99%` at `w >= 64`). |
| **H2 (E3: Burst-Injection Memory Kernel)** | **`NOT_SUPPORTED`** (ceiling saturation at `w=128, 256` where `T=3,000` reaches `99.85%`–`99.97%` accuracy) | **Supported in unsaturated capacity regime (`w=32`, and `w=64` on bits):** at `w=32`, $\kappa_{\text{acc}}(T-s)$ decays cleanly from `+7.39 pp` to `+0.36 pp` ($m_{1/2} = 561.5$ updates, 95% CI `[343.3, 946.0]`, $R^2 = 0.933$, $\rho = -0.964$); at `w=64`, $\kappa_{\text{bits}}(T-s)$ decays with $m_{1/2} = 1,072.0$ updates ($R^2 = 0.879$, $\rho = -0.964$). At `w=128, 256`, the 200-step burst heals before `T=3,000`. |
| **H3 (E5: Whole vs. Piecewise Cover & Hedge on Exp 08)** | **`SUPPORTED`** | **`0` violations** across all `1,002` Cover evaluations (`2` streams × `501` orders) and all `1,503` Hedge evaluations (`3` axes × `501` orders). On the phased Exp 08 stream (`n=640`), 2-partition Cover cuts guaranteed mistake fraction **6.29×** on accuracy lead (`0.4642` → `0.0738`) and **6.96×** on bits lead (`0.4705` → `0.0676`). |

![Experiment 18 Summary](results/exp18_memory_kernel_and_piecewise_cover.png)

---

## Compute & Provenance

- **Host & runtime:** Local Mac CPU (`Python 3.11.6`, `PyTorch 2.7.0`, `NumPy 2.2.6`), `8` parallel `ProcessPoolExecutor` workers (`1` CPU thread per worker), deterministic algorithms enabled.
- **Wall time:** `214.68 s` total (`2.68 s` Part C E5 + `~212 s` Parts A & B: `160` E2 trajectories + `256` E3 trajectories = `416` MLP runs).
- **Storage hygiene:** Zero `.pt` checkpoints written; compact receipts saved to [`results/exp18_summary.json`](results/exp18_summary.json), [`results/exp18_e2_order_only.csv`](results/exp18_e2_order_only.csv), [`results/exp18_e3_memory_kernel.csv`](results/exp18_e3_memory_kernel.csv), [`results/exp18_e5_cover_permutations.csv`](results/exp18_e5_cover_permutations.csv), and [`results/exp18_memory_kernel_and_piecewise_cover.png`](results/exp18_memory_kernel_and_piecewise_cover.png).
- **Read-only sibling inputs:** Frozen Exp 03 arithmetic (`117` eligible answers, `4,680`-pair balanced `q=0.50` training multiset, `1,872` held-out test pairs: `936` easy `k=0` + `936` hard `k=2`, `8` seeds `[2101..2808]`) and logged Exp 08 RLVR results (`cell_test_metrics.csv`, `forecasts.csv`).
- **Tests:** `pytest tests/test_exp18.py` — `6/6` passed (`2.65 s`).

---

## Part A (`E2`): Order-Only Multiset Sweep

**Setup:** Every ordering visits the **exact same multiset** of `702,000` presentations (`150` copies of each of the `4,680` balanced `q=0.50` Exp 03 pairs; `batch_size = 234`, `T = 3,000` updates after shared `500`-step warmup; `AdamW`, `lr = 1e-3`, `wd = 1e-4`). Metric: signed difficulty lead $\text{Acc}(\text{hard } k=2) - \text{Acc}(\text{easy } k=0)$ in percentage points (pp, range `[-100, +100]`, positive = hard outperforms easy); ordering spread = $\max_\sigma \text{lead} - \min_\sigma \text{lead}$ per `(seed, width)`. Uncertainty: `10,000`-draw bootstrap 95% CI over `n = 8` seeds (seed `20261214`).

| Width | `iid_shuffled` Lead (pp) | `blocked_easy_to_hard` Lead (pp) | `blocked_hard_to_easy` Lead (pp) | `interleaved_adversarial` Lead (pp) | `smoothed_adversary` Lead (pp) | Ordering Spread `max - min` (pp, 95% CI) | Smoothed / Blocked `|lead|` Ratio |
|---:|---:|---:|---:|---:|---:|---:|---:|
| **32** | `-1.58` (all `55.29%`) | `+98.73` (all `49.41%`) | `-98.09` (all `49.05%`) | `+20.79` (all `35.98%`) | `+56.41` (all `62.46%`) | **`196.82`** `[195.97, 197.60]` | `0.571` |
| **64** | `-0.36` (all `96.04%`) | `+99.73` (all `49.87%`) | `-99.48` (all `49.74%`) | `+50.97` (all `50.57%`) | `+7.25` (all `95.87%`) | **`199.21`** `[198.92, 199.51]` | `0.073` |
| **128** | `-0.09` (all `99.85%`) | `+95.97` (all `51.83%`) | `-96.38` (all `51.78%`) | `+44.06` (all `77.20%`) | `+0.27` (all `99.75%`) | **`192.35`** `[188.02, 196.29]` | `0.003` |
| **256** | `-0.05` (all `99.97%`) | `+72.84` (all `63.47%`) | `-61.23` (all `69.37%`) | `+9.11` (all `95.42%`) | `-0.01` (all `99.98%`) | **`134.07`** `[120.87, 148.45]` | `0.000` |

- **Spread vs. width correlation:** Seed-level Spearman $\rho = -0.6360$ ($p = 9.16 \times 10^{-5}$, $n = 32$); width-mean Spearman $\rho = -0.8000$ ($p = 0.200$, $n = 4$).
- **Takeaway:** Holding the training multiset 100% identical, presentation order alone flips the difficulty ranking by nearly `200 pp` at widths `32`–`128` and `134.07 pp` even at width `256`. Gaussian timestamp smoothing ($\sigma = 0.25 N$) collapses the adversarial lead by `42.9%` at `w=32` and `92.7%`–`99.99%` at `w >= 64`.

---

## Part B (`E3`): Burst-Injection Memory Kernel & Effective Half-Life

**Setup:** From the same `500`-step warmup, run `T = 3,000` updates (`batch_size = 256`) on balanced `q = 0.50` data, injecting a `200`-update pure hard (`k=2`) burst starting at $s \in \{200, 600, 1000, 1400, 1800, 2200, 2600\}$ via exact in-memory branching from the matched no-burst baseline (`256` trajectories total across `4` widths × `8` seeds). Perturbation response at `T = 3,000`: $\kappa_{\text{acc}}(T-s) = \text{lead}_{\text{burst}} - \text{lead}_{\text{baseline}}$ (pp) and $\kappa_{\text{bits}}(T-s) = (\text{bits}_{\text{easy}} - \text{bits}_{\text{hard}})_{\text{burst}} - (\text{bits}_{\text{easy}} - \text{bits}_{\text{hard}})_{\text{baseline}}$ (bits). Half-life $m_{1/2}$ fitted via $\kappa(\Delta) = A \cdot 2^{-\Delta / m_{1/2}}$ with `1,000`-draw seed bootstrap 95% CI.

| Width | $\kappa_{\text{acc}}(400)$ (pp) | $\kappa_{\text{acc}}(1200)$ (pp) | $\kappa_{\text{acc}}(2800)$ (pp) | Acc Fit $m_{1/2}$ (updates, 95% CI) | Acc $R^2$ / $\rho$ | Bits Fit $m_{1/2}$ (updates) | Bits $R^2$ / $\rho$ |
|---:|---:|---:|---:|---:|---:|---:|---:|
| **32** | `+7.39` | `+2.15` | `+0.36` | **`561.5`** `[343.3, 946.0]` | `0.933` / `-0.964` | **`701.6`** | `0.918` / `-0.964` |
| **64** | `+1.32` | `+0.73` | `+0.95` | `2,677.5` `[791.7, 693k]` | `0.350` / `-0.396` | **`1,072.0`** | `0.879` / `-0.964` |
| **128** | `+0.01` | `-0.01` | `-0.07` | saturated (`~0 pp`) | `-1.013` / `-0.964` | saturated (`≤0.002 b`) | `0.027` / `-0.036` |
| **256** | `+0.00` | `+0.00` | `+0.00` | saturated (`0.00 pp`) | `0.000` / `0.000` | `1,430.7` (`<0.001 b`) | `0.835` / `-0.893` |

- **Takeaway:** In the unsaturated regime (`w=32`), the network exhibits a clean exponential memory kernel with effective half-life $m_{1/2} \approx 562$ updates on accuracy (`702` updates on bits). At `w=64`, accuracy approaches ceiling (`96%`) while bits still reveal exponential decay ($m_{1/2} \approx 1,072$ updates). At `w=128, 256`, balanced training after the burst completely erases the 200-step perturbation by `T=3,000` (`~100%` accuracy).

---

## Part C (`E5`): Whole-Stream vs. 2-Partition Cover & Hedge on Exp 08 RLVR

### 1. Exact Cover Forecaster on Logged Exp 08 Phased Streams (`n = 640`)

Binary outcomes from Exp 08 `cell_test_metrics.csv`: Phase 1 = `q in {0.1, 0.2}` (`n=320`), Phase 2 = `q in {0.8, 0.9}` (`n=320`). Outcomes: `exp08_phased_acc_lead` (`1[Acc(S2) > Acc(S1)]`: `0/320` ones in Phase 1, `287/320` in Phase 2) and `exp08_phased_bits_lead` (`1[Bits(S2) < Bits(S1)]`: `0/320` in Phase 1, `291/320` in Phase 2). Scored in exact integer arithmetic (`D = 2^641`) on the original phased order + `500` random permutations (`501` orders per stream).

| Stream (`n=640`) | Whole Cover (Phased): Loss / Bound (Tightness) | 2-Part Cover (Phased): Loss / Bound (Tightness) | Phased Bound Gain | Whole Cover (`500` Perms): Mean Loss `[95% CI]` | 2-Part Cover (`500` Perms): Mean Loss `[95% CI]` | Violations (Whole / 2-Part) |
|---|---:|---:|---:|---:|---:|---:|
| `exp08_phased_acc_lead` | `0.4642` / `0.4642` (`1.000`) | **`0.0738`** / **`0.0738`** (`1.000`) | **`-39.04 pp` (6.29×)** | `0.4642` `[0.4642, 0.4642]` | `0.4707` `[0.4707, 0.4707]` | **`0/501`** / **`0/501`** |
| `exp08_phased_bits_lead` | `0.4705` / `0.4705` (`1.000`) | **`0.0676`** / **`0.0676`** (`1.000`) | **`-40.29 pp` (6.96×)** | `0.4705` `[0.4705, 0.4705]` | `0.4770` `[0.4770, 0.4770]` | **`0/501`** / **`0/501`** |

### 2. Full-Information Hedge Over `K = 6` Exp 08 Forecast Laws

Bounded absolute-error losses in `[0, 1]` (normalized by axis max error) across the `6` laws in `forecasts.csv` joined with `cell_test_metrics.csv`, checked on the original order + `500` permutations (`501` orders per axis; $\eta = \sqrt{8 \ln K / T}$, theoretical regret bound $\sqrt{\ln K / (2T)}$).

| Axis | $T$ | Best Law | Orig. Hedge Loss | Best Expert Loss | Orig. Regret ≤ Bound (Tightness) | `500`-Perm Mean Regret `[95% CI]` | Violations |
|---|---:|---|---:|---:|---:|---:|---:|
| `joint` | `192` | `ridge_difficulty` | `0.0497` | `0.0393` | `0.0104 ≤ 0.0683` (`0.462`) | `0.0104` `[0.0104, 0.0104]` | **`0/501`** |
| `model_only` | `288` | `legacy_difficulty` | `0.0463` | `0.0339` | `0.0124 ≤ 0.0558` (`0.517`) | `0.0124` `[0.0124, 0.0124]` | **`0/501`** |
| `mixture_only` | `288` | `legacy_difficulty` | `0.0898` | `0.0739` | `0.0159 ≤ 0.0558` (`0.692`) | `0.0159` `[0.0159, 0.0159]` | **`0/501`** |
