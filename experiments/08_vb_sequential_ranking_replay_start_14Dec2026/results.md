# Results: 08_vb_sequential_ranking_replay_start_14Dec2026

**Date:** `12-14-2026` (As of `12-14-2026 10:28 PST`)
**Status:** COMPLETED (`$0.00` billed API spend; local Mac CPU)
**Pre-registered protocol:** [PROTOCOL.md](PROTOCOL.md) (locked `12-14-2026 10:19 PST`)
**Script:** [scripts/run_exp08.py](scripts/run_exp08.py) (`seed = 20261214`, `10,000` random task orderings, $\delta = 0.05$)
**Logs & receipts:** [logs/run_exp08.log](logs/run_exp08.log), [logs/exp08_summary.json](logs/exp08_summary.json), [logs/exp08_procedures.csv](logs/exp08_procedures.csv), [logs/exp08_resolution_sweep.csv](logs/exp08_resolution_sweep.csv), [logs/tests.txt](logs/tests.txt) (`6/6` `pytest` passed)

---

## 1. Verdict & Executive Summary

- **Pre-registered decision rule verdict:** **`NOT_SUPPORTED`** on the primary public VeriBench proof-pass matrices (`vb255_baseline_C` and `vb255_master_proved`, $N = 255$ tasks, $K = 4$ complete frontier agents) [numerically checked].
  - On `vb255_baseline_C` (whole-file proof pass, top-2 gap $\Delta_{12} = 3.14\text{ pp}$, discordance $q_{12} = 0.1098$), the best sequential method (`cost_aware_sh`) reduces relative unit cost to **`0.6445`** (`1.55×` speedup; `$1,368.12` vs `$2,150.50` heterogeneous sensitivity cost, `0.6362`, `1.57×`) with **`0.0000`** empirical miss rate (`95%` Wilson CI `[0.0000, 0.0004]`), falling short of the pre-registered $\ge 2\times$ (`rel_cost <= 0.50`) adoption threshold.
  - On `vb255_master_proved` (master-only Lean entailment, top-2 gap $\Delta_{12} = 1.96\text{ pp}$, discordance $q_{12} = 0.1294$), `cost_aware_sh` reduces relative unit cost to **`0.6760`** (`1.48×` speedup; heterogeneous `0.6973`, `1.43×`) with **`0.0008`** miss rate (`8/10,000`, `95%` Wilson CI `[0.0004, 0.0016] <= 0.05`).
- **Why (the resolution limit):** On $N = 255$ tasks at $\delta = 0.05$ ($K = 4$, Bonferroni pairwise level $\alpha = \delta / 3 = 0.0167$), achieving $\ge 2\times$ sequential cost savings requires a top-2 gap of **$\Delta_{\min}^{2\times} \approx 6.2\text{ pp}$** (at $q = 0.11$) to **$6.7\text{ pp}$** (at $q = 0.13$), closely matching the analytical fixed-$N$ 80%-power limit ($\Delta_{\min}^{\text{fixed}} = 6.17\text{ pp}$ at $q = 0.11$; $6.71\text{ pp}$ at $q = 0.13$) [analytical + numerically checked]. The realized frontier proof-pass gaps ($3.14\text{ pp}$ and $1.96\text{ pp}$) lie well below this finite-benchmark resolution limit.
- **Regime contrast (wide-gap & expensive-loser controls on the exact same 255 tasks):**
  - On `vb255_test_low` (testing-floor score in `[0,1]`, $\Delta_{12} = 58.75\text{ pp}$), sequential betting certifies top-1 in **`13.30` tasks** (`[13.27, 13.33]`), cutting cost by **`19.2×`** (`wsr_wor_uniform`, `rel_cost = 0.0522`) to **`21.1×`** (`cost_aware_sh`, `rel_cost = 0.0474`) at **`0.0000`** miss rate [numerically checked].
  - On `vb255_suite_joint` (where expensive `t2_fable51` at `$3.18/task` is rank 4 at `0.3569` while `codex` vs `t2_astra` has $\Delta_{12} = 2.75\text{ pp}$), `cost_aware_sh` drops `t2_fable51` early, reducing unit cost to `0.6187` (`1.62×`) and **heterogeneous dollar cost to `0.4962` (`2.02×`)** at `0.0001` miss rate [numerically checked].
- **Secondary hypothesis (`Cover` imbalance potential forecaster):** **`SUPPORTED`** (`0/416` expected-loss bound violations across all 4 agents on both binary proof-pass matrices in canonical and random orderings; exact telescoping identity error $\le 1.44 \times 10^{-15}$) [numerically checked].
- **Confidence Sequence (`CS`) validity:** All `16/16` `(matrix, agent)` 95% Waudby-Smith & Ramdas (`WSR`) without-replacement (`WoR`) hedged betting CSs maintained empirical anytime-valid coverage $\ge 0.9597$ (range **`0.9597–0.9999`**, nominal $\ge 0.9500$) over `10,000` permutations [numerically checked].

---

## 2. Data Provenance & Completeness Audit (Public VeriBench Only)

All data were read in-place read-only from the public VeriBench repository (`/Users/brandomiranda/veribench/experiments/`). **Zero** private VeriBench files (`veribench-6857-private-receipts` or `vb-priv-bmg`) were read, referenced, or committed.

- **Complete certifiable matrices ($N = 255$ tasks $\times K = 4$ agents, `1,020` cells each, `0` missing, zero imputation):**
  1. `vb255_baseline_C` (whole-file proof pass, `{0,1}`): from `200_vb255_master_contract_entailment_start_09Dec2026/results/paired.csv` (`t2_fable51` `205/255 = 0.8039`, `codex` `197/255 = 0.7725`, `t2_astra` `190/255 = 0.7451`, `claude_code` `184/255 = 0.7216`).
  2. `vb255_master_proved` (master-only Lean entailment, `{0,1}`): from `200_.../results/paired.csv` (`t2_fable51` `129/255 = 0.5059`, `codex` `124/255 = 0.4863`, `claude_code` `113/255 = 0.4431`, `t2_astra` `105/255 = 0.4118`).
  3. `vb255_test_low` (original testing floor, `[0,1]`): from `201_vb255_testing_rule_sensitivity_start_09Dec2026/paired.csv` (`t2_fable51` `0.7500`, `t2_astra` `0.1625`, `claude_code` `0.0186`, `codex` `0.0041`).
  4. `vb255_suite_joint` (suite-confirmed joint pass, `{0,1}`): from `201_.../paired.csv` (`codex` `197/255 = 0.7725`, `t2_astra` `190/255 = 0.7451`, `claude_code` `184/255 = 0.7216`, `t2_fable51` `91/255 = 0.3569`).
- **Missing / partial 896-task public data on this Mac (explicitly flagged, never imputed):**
  - Raw per-task 896-task `HCSCv`/`SCSCv` matrices from Experiments 137 / 174 / 175 are not present as per-task CSVs on this Mac (SNAP-hosted raw cells are not locally mounted; Experiment 176 stores aggregate tables only).
  - In public Experiment 109 (`109_full_vbv1_896_2026_frontier_and_open_models_terminus2_valkyrie/results.md`), `FSC`/`SCSC` are sealed; for mechanical `IC` only, 4 public agents are complete (`t2_fable51` `896/896`, `$2,849.86`; `t2_astra` `896/896`, `$928.28`; `t2_deepseek` `896/896`, `$126.68`; `t2_glm` `896/896`, `$442.19`), **4 agents are partial and uncertifiable** (`t2_kimik3` `739/896`, `t2_grok47` `450/896`, `terminus2_qwen` `275/896`, `t2_mistral` `125/896`), and `t2_gemini_frontier` is **excluded** (private internal Google model).
- **Cost model:** Primary cost is **unit cost** (`$1.00` per agent-task evaluation; full run = `1,020` evaluations). Secondary sensitivity cost anchors `t2_fable51` (`$3.1806/task`) and `t2_astra` (`$1.0360/task`) directly to Experiment 109's published Vals totals across 896 tasks, mapping native harnesses `claude_code` (Claude Opus 5) to the Claude frontier tier (`$3.1806/task`) and `codex` (GPT-5.6 Sol) to the OpenAI frontier tier (`$1.0360/task`; full run = `$2,150.50`).

---

## 3. Main Comparison: Four Evaluation Procedures (`10,000` Permutations, $\delta = 0.05$)

All metrics are computed over `10,000` seeded random task orderings (`seed = 20261214`) on $N = 255$ tasks ($K = 4$ agents). Intervals on mean tasks are `95%` normal CIs over the `10,000` permutations; intervals on empirical miss rates are `95%` Wilson CIs. Lower tasks, relative cost, and miss rate are better; target miss rate $\le 0.0500$.

| Matrix (Winner, $\Delta_{12}$, $q_{12}$) | Procedure | Mean tasks `[95% CI]` | Median tasks | Mean evals | Rel. unit cost | Rel. hetero cost (`$`) | Miss rate `[95% CI]` | $\ge 2\times$ target? |
|---|---|---:|---:|---:|---:|---:|---:|:---:|
| **`vb255_baseline_C`** (`t2_fable51`, `3.14 pp`, `0.110`) | `fixed_full` | `255.00 [255.00, 255.00]` | `255` | `1020.0` | `1.0000` | `1.0000 ($2,150.50)` | `0.0000 [0.0000, 0.0000]` | ref |
| | `wsr_wor_uniform` | `203.83 [203.13, 204.53]` | `216` | `815.3` | `0.7993` | `0.7993 ($1,718.97)` | `0.0000 [0.0000, 0.0004]` | NO (`1.25×`) |
| | `cost_aware_sh` | `203.83 [203.13, 204.53]` | `216` | `657.4` | **`0.6445`** | **`0.6362 ($1,368.12)`** | `0.0000 [0.0000, 0.0004]` | NO (`1.55×`) |
| | `discordance_iw` | `203.97 [203.30, 204.65]` | `215` | `815.9` | `0.7999` | `0.7999 ($1,720.19)` | `0.0000 [0.0000, 0.0004]` | NO (`1.25×`) |
| **`vb255_master_proved`** (`t2_fable51`, `1.96 pp`, `0.129`) | `fixed_full` | `255.00 [255.00, 255.00]` | `255` | `1020.0` | `1.0000` | `1.0000 ($2,150.50)` | `0.0000 [0.0000, 0.0000]` | ref |
| | `wsr_wor_uniform` | `234.77 [234.21, 235.34]` | `245` | `939.1` | `0.9207` | `0.9207 ($1,979.92)` | `0.0008 [0.0004, 0.0016]` | NO (`1.09×`) |
| | `cost_aware_sh` | `234.77 [234.21, 235.34]` | `245` | `689.5` | **`0.6760`** | **`0.6973 ($1,499.50)`** | `0.0008 [0.0004, 0.0016]` | NO (`1.48×`) |
| | `discordance_iw` | `234.44 [233.91, 234.96]` | `244` | `937.8` | `0.9194` | `0.9194 ($1,977.09)` | `0.0006 [0.0003, 0.0013]` | NO (`1.09×`) |
| **`vb255_suite_joint`** (`codex`, `2.75 pp`, `0.129`) | `fixed_full` | `255.00 [255.00, 255.00]` | `255` | `1020.0` | `1.0000` | `1.0000 ($2,150.50)` | `0.0000 [0.0000, 0.0000]` | ref |
| | `wsr_wor_uniform` | `221.13 [220.55, 221.71]` | `231` | `884.5` | `0.8672` | `0.8672 ($1,864.85)` | `0.0001 [0.0000, 0.0006]` | NO (`1.15×`) |
| | `cost_aware_sh` | `221.11 [220.53, 221.69]` | `231` | `631.1` | `0.6187` | **`0.4962 ($1,067.14)`** | `0.0001 [0.0000, 0.0006]` | Unit NO (`1.62×`); `$` YES (`2.02×`) |
| | `discordance_iw` | `220.44 [219.86, 221.02]` | `230` | `881.7` | `0.8645` | `0.8645 ($1,859.02)` | `0.0002 [0.0001, 0.0007]` | NO (`1.16×`) |
| **`vb255_test_low`** (`t2_fable51`, `58.75 pp`, `1.000`) | `fixed_full` | `255.00 [255.00, 255.00]` | `255` | `1020.0` | `1.0000` | `1.0000 ($2,150.50)` | `0.0000 [0.0000, 0.0000]` | ref |
| | `wsr_wor_uniform` | `13.30 [13.27, 13.33]` | `13` | `53.2` | `0.0522` | `0.0522 ($112.17)` | `0.0000 [0.0000, 0.0004]` | YES (`19.2×`) |
| | `cost_aware_sh` | `13.30 [13.27, 13.33]` | `13` | `48.3` | **`0.0474`** | **`0.0475 ($102.06)`** | `0.0000 [0.0000, 0.0004]` | YES (`21.1×`) |
| | `discordance_iw` | `14.59 [14.57, 14.62]` | `14` | `58.4` | `0.0572` | `0.0572 ($123.05)` | `0.0000 [0.0000, 0.0004]` | YES (`17.5×`) |

![Procedure comparison across VB255 matrices](figures/fig1_procedure_comparison.png)

**Key algorithmic takeaway:**
- **Cost-aware successive halving (`cost_aware_sh`)** strictly dominates uniform `wsr_wor_uniform` on evaluation cost because dominated lower-ranked agents (`claude_code` / `t2_astra`) are eliminated midway while the close top-2 pair (`t2_fable51` vs `codex`) continues.
- **Zero-leakage discordance-targeted importance-weighted sampling (`discordance_iw`)** achieves valid miss-rate control (`0.0000–0.0006 <= 0.05`) using the 3 task-name macro-strata (`security_set` $N=136$, `core_non_security` $N=40$, `industry_set` $N=79$) with a 40-task uniform pilot, but yields virtually identical task counts to uniform `wsr_wor_uniform` (`234.44` vs `234.77` on `vb255_master_proved`) because the importance-weight boundedness penalty ($W_{\max} \le 2.0$) offsets the modest stratum discordance contrast (`0.443` vs `0.228` vs `0.125`).

---

## 4. Anytime-Valid 95% WSR WoR CS Coverage of Full-Benchmark Mean

Empirical fraction of `10,000` random permutations (`seed = 20261214`) in which each agent's true full-benchmark mean $\mu_a$ remains inside the two-sided 95% ($\delta = 0.05$) WSR WoR hedged betting Confidence Sequence for **all** $t \in \{1, \dots, 255\}$ (target $\ge 0.9500$, higher is more conservative):

| Matrix | `t2_fable51` | `codex` | `t2_astra` | `claude_code` |
|---|---:|---:|---:|---:|
| `vb255_baseline_C` | `0.9672` | `0.9597` | `0.9654` | `0.9665` |
| `vb255_master_proved` | `0.9619` | `0.9643` | `0.9601` | `0.9644` |
| `vb255_suite_joint` | `0.9629` | `0.9597` | `0.9654` | `0.9665` |
| `vb255_test_low` | `0.9942` | `0.9999` | `0.9687` | `0.9976` |

All `16/16` coverage rates exceed the nominal `0.9500` guarantee [numerically checked].

---

## 5. Minimum Resolvable Gap ($\Delta_{\min}$)

Both analytical fixed-$N$ 80%-power bounds and empirical sequential WSR WoR sweeps (`2,000` permutations per grid point, $\alpha = 0.05 / 3$) quantify the exact resolution limit:

| Benchmark size $N$ | Discordance $q$ | Fixed-$N$ $\Delta_{\min}$ (single pair, $\alpha=0.05$) | Fixed-$N$ $\Delta_{\min}$ (Bonf. $K=4$, $\alpha=0.05/3$) | Empirical WSR WoR $\Delta_{\min}^{2\times}$ ($N=255$, speedup $\ge 2\times$) |
|---:|---:|---:|---:|---:|
| `255` (`VB255`) | `0.11` | `5.16 pp` | `6.17 pp` | `~6.2 pp` (`1.79×` at `5.49 pp`, `2.55×` at `7.84 pp`) |
| `255` (`VB255`) | `0.13` | `5.61 pp` | `6.71 pp` | `~6.7 pp` (`1.76×` at `5.88 pp`, `2.21×` at `7.45 pp`) |
| `255` (`VB255`) | `0.20` | `6.96 pp` | `8.32 pp` | `~8.4 pp` (`1.80×` at `7.45 pp`, `2.35×` at `9.80 pp`) |
| `896` (`VB-896`) | `0.11` | `2.76 pp` | `3.29 pp` | — (extrapolated) |
| `896` (`VB-896`) | `0.13` | `3.00 pp` | `3.58 pp` | — (extrapolated) |
| `896` (`VB-896`) | `0.20` | `3.71 pp` | `4.44 pp` | — (extrapolated) |

![Resolution limit curve on N=255](figures/fig2_resolution_limit.png)

**Implication for VeriBench:** Even on the full 896-task public benchmark, a `1.96 pp` top-2 gap (`vb255_master_proved`) at $q = 0.13$ remains below the `3.58 pp` ($K=4$) / `3.00 pp` (single-pair) resolution limit; sequential evaluation cannot compress evaluation by $\ge 2\times$ when top frontier agents differ by only `2–3 pp`, whereas it delivers `2.5×–21×` savings whenever the top-2 gap exceeds `~7 pp`.

---

## 6. Cover's (1965) Imbalance Potential Forecaster ($N = 255$)

Using exact arbitrary-precision integer binomial sums for $\phi_{255}(y) = \min(\bar{y}, 1 - \bar{y}) + C / \sqrt{255}$:
- Exact tight threshold where $\mathbb{E}_{y \sim \mathrm{Unif}}[\phi_{255}(y)] = 1/2$: **$C_{\min}(255) = 0.39933$** (`~ 1/\sqrt{2\pi}`).
- Evaluated at $C = 0.5$ and $C = C_{\min}(255)$ across all 4 agents on both binary proof-pass matrices (`vb255_baseline_C`, `vb255_master_proved`) in canonical task order plus `50` random permutations per `(matrix, agent)` (**`416` streams total**):
  - **Expected-loss bound violations:** **`0 / 416`** (`q_t in [0, 1]` at every step) [numerically checked].
  - **Maximum telescoping identity error $|\mathbb{E}[\text{mistake rate}] - (\phi(y) + \tfrac{1}{2} - \mathbb{E}\phi)|$:** **`1.44e-15`** (floating-point machine epsilon) [numerically checked].

| Matrix | Agent | Ones / 255 | Imbalance $\min(\bar{y}, 1-\bar{y})$ | Cover $\mathbb{E}[\text{mistake rate}]$ | Bound $\phi(y)$ ($C=0.5$) | Violation? |
|---|---|---:|---:|---:|---:|:---:|
| `vb255_baseline_C` | `t2_fable51` | `205/255` | `0.19608` | `0.22109` | `0.22739` | `False` |
| `vb255_baseline_C` | `codex` | `197/255` | `0.22745` | `0.25246` | `0.25876` | `False` |
| `vb255_baseline_C` | `t2_astra` | `190/255` | `0.25490` | `0.27991` | `0.28621` | `False` |
| `vb255_baseline_C` | `claude_code` | `184/255` | `0.27843` | `0.30344` | `0.30974` | `False` |
| `vb255_master_proved` | `t2_fable51` | `129/255` | `0.49412` | `0.51912` | `0.52543` | `False` |
| `vb255_master_proved` | `codex` | `124/255` | `0.48627` | `0.51128` | `0.51759` | `False` |
| `vb255_master_proved` | `t2_astra` | `105/255` | `0.41176` | `0.43677` | `0.44308` | `False` |
| `vb255_master_proved` | `claude_code` | `113/255` | `0.44314` | `0.46814` | `0.47445` | `False` |

![Cover imbalance potential forecaster on VB255](figures/fig3_cover_imbalance.png)

---

## 7. Verification & Limits

- **Deterministic tests:** `pytest -v tests/test_exp08.py` -> **`6 passed in 0.22s`** (saved in [logs/tests.txt](logs/tests.txt)).
- **Limits:** (1) Local Mac disk contains complete per-task public matrices for `VB255` ($N = 255$, Exp 200 & 201), not the SNAP-hosted 896-task raw `HCSCv`/`SCSCv` cells; 896-task resolution limits are analytical extrapolations. (2) Heterogeneous dollar costs for native harnesses (`claude_code`, `codex`) use an explicit sensitivity mapping from Exp 109's published Vals costs; unit-cost ratios are assumption-free. (3) Results are numerically checked in Python (`seed = 20261214`); Lean 4 formalization of the WoR betting supermartingale is pending.

**TLDR-end:** [potential-based-guarantees-for-ai: 08_vb_sequential_ranking_replay_start_14Dec2026] Completed 10,000-permutation sequential ranking replay on public VB255 (`seed=20261214`, $\delta=0.05$, `6/6` pytest passed): primary proof-pass verdict is `NOT_SUPPORTED` (best `cost_aware_sh` achieves `1.48×–1.55×` unit-cost savings vs `2×` target due to the `~6.2–6.7 pp` resolution limit vs realized `1.96–3.14 pp` top-2 gaps), while wide-gap `vb255_test_low` achieves `17.5×–21.1×` savings at `0.0000` miss rate, all 16 WSR WoR 95% CSs achieve `96.0%–100.0%` anytime coverage, and Cover's forecaster has `0/416` bound violations.
