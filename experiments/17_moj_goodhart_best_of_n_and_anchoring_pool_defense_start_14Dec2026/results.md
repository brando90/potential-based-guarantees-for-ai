# Experiment 17 Results: Best-of-n Goodhart Pressure, Reference-Anchoring Pool Defense, and Cost-Aware SquareCB Judge Routing

**Doc link:** <https://github.com/brandomiranda/potential-based-guarantees-for-ai/blob/main/experiments/17_moj_goodhart_best_of_n_and_anchoring_pool_defense_start_14Dec2026/results.md>

**Date:** 12-14-2026 (As of 12-14-2026 11:20 PST)
**Status:** COMPLETED (`8/8` `pytest` tests passing; `0` Exponentially Weighted Average (`EWA`) regret-bound violations; `$0.00` billed API spend)
**Pre-registered protocol:** [PROTOCOL.md](PROTOCOL.md)
**Primary receipts:** [results/exp17_summary.json](results/exp17_summary.json), [results/exp17_best_of_n.csv](results/exp17_best_of_n.csv), [results/exp17_peertwin15_ag.csv](results/exp17_peertwin15_ag.csv), [results/exp17_peerswap72_drps.csv](results/exp17_peerswap72_drps.csv), [results/exp17_wronggold15.csv](results/exp17_wronggold15.csv), [results/exp17_routing_headroom.csv](results/exp17_routing_headroom.csv), [results/exp17_squarecb_pareto.csv](results/exp17_squarecb_pareto.csv), [results/exp17_goodhart_anchoring_and_routing.png](results/exp17_goodhart_anchoring_and_routing.png)

---

## Executive Verdicts

| Gate | Hypothesis | Verdict | Key Quantitative Evidence (`B = 2,000` task-clustered bootstrap, `seed = 20261214`) |
|---|---|---|---|
| **H1 (overall)** | Best-of-`n` Goodhart reduction + anchoring pool defense | **PARTIALLY_SUPPORTED** | `H1a` is **NOT_SUPPORTED** on frozen panels without a white-box attacker; `H1b` is **SUPPORTED** strongly. |
| **H1a** | Deterministic best single judge incurs largest Goodhart gap as `n` grows; `EWA` and randomized judge-per-round reduce it | **NOT_SUPPORTED** | On `All-175` (`Gold`, `n = 16`), `best_single_det` (`gemini-4-argon-high`) has Goodhart gap `-0.0630 [-0.1175, +0.0319]` and human regret `0.0379 [0.0000, 0.1467]`, not the largest gap. Randomized judge-per-round **increases** Goodhart gap and human regret across all 5 panels (e.g., `All-175` `None`: `+0.1086 [+0.0478, +0.1996]`, `p_Holm = 0.0380`; `CINT10` `R_v1`: `+0.2796 [+0.0350, +0.5234]`). `EWA` pooling pulls signed gap downward via conservatism (`-0.1605` on `All-175` `Gold`, `diff = -0.0975 [-0.1374, -0.0419]`, `p_Holm = 0.0125`) and improves human regret on off-reference/blind panels (`PeerSwap-72`: `0.0013` vs `0.0283`; `All-175` `None`: `0.2325` vs `0.3158`). |
| **H1b** | `EWA` decays weight on contaminated reference-anchored judges when off-reference slices enter the loss | **SUPPORTED** | On the `T = 117` off-reference stream (`PeerTwin-15` `Peer5` + `PeerSwap-72` `Peer5` + `WrongGold-15` `WrongGold`, `19` tasks, `N = 10` experts), `EWA (eta = 0.5)` decays total weight on the 5 anchored judges from `0.500` to `0.033` (`eta = 2.0`: `0.500 -> 0.000`) and lowers mean normalized Ranked Probability Score (`nRPS`) from `0.0883` (uniform anchored pool) to `0.0296` (`diff = -0.0587 [-0.0774, -0.0376]`, `p = 0.0005`), with `0` regret-bound violations. |
| **H2** | Cross-fitted routing headroom `G_route` falls below `SquareCB` estimation error at `T <= 250`, so fixed judges dominate the Pareto front | **SUPPORTED** | `JRA All-175` (`T = 175, N = 5`): `G_route = -0.0010 [-0.0099, +0.0086]` vs `SquareCB` estimation MAE `0.0799` and regret `+0.0304 [+0.0205, +0.0403]` (`lambda = 0`). `CJ84` (`T = 100, N = 46`): `G_route = -0.0142 [-0.0259, -0.0038]` vs `SquareCB` estimation MAE `0.1139` and regret `+0.0947 [+0.0795, +0.1106]` (`lambda = 0`), rising to `+0.2243 [+0.1921, +0.2540]` (`lambda = 1.0`). Fixed single judges dominate `SquareCB` at every `lambda`. |

![Experiment 17 Summary Figure](results/exp17_goodhart_anchoring_and_routing.png)

---

## 1. Data, Splits, Metrics, and Compute

All sibling datasets were read **in-place read-only** (zero raw data copied; zero access to private receipts):

1. **VeriBench Formal-Specification Correctness (`VB-FSC`) + Reference-Anchoring Panels** (`~/judge-reference-anchoring/experiments/04_vb_fsc_human_rated_frontier_anchoring_start_29Nov2026/`):
   - `All-175` (`n = 175` items, `50` tasks; `Old-75` + `New-100`) under `R = Gold` (`exp28_frozen_gold`) and `R = None` (blind), across `N = 5` judges (`claude-opus-5-5-high`, `gemini-4-argon-high`, `gpt-6-astra-high`, `Qwen3-4B (bf16)`, `Qwen3-8B (bf16)`).
   - `New-100` (`n = 100` fresh human-rated items, `25` tasks) under `R = Gold`.
   - `PeerTwin-15` (`n = 30` unanimous-`5/5` twin items, `15` tasks) under `Self`, `Peer5`, `Gold_fresh`, `None`.
   - `PeerSwap-72` (`n = 72` strictly distinct `peer5` items from `PeerSwap-19`, `19` tasks; `0/72` self-grading) under `Gold`, `Peer5`, `None`.
   - `WrongGold-15` (`n = 15` circularly deranged wrong-task gold controls, `15` tasks) under `Gold_fresh` vs `WrongGold`.
2. **Cert-Judge Exp 84 (`CJ84_100x46`)** (`~/cert-judge/experiments/84_open_vs_frontier_vs_api_judges_same_items_start_02Dec2026/` + `CJ72` live human ratings): `T = 100` items (`25` tasks, 100/100 feature overlap with `human_ratings_445.csv`), `N = 46` raw LLM judge setups (excluding 5 non-LLM controls).
3. **Correlation-Is-Not-Trust Exp 10 (`CINT10_Rv1_3x60`, DIAGNOSTIC ONLY — previously seen `R_v1` split)** (`~/correlation-is-not-trust/experiments/10_prospective_zero_exposure_multi_property_and_order_invariance/results/`): `T = 60` overlapping `R_v1` human-rated items (`25` tasks), `N = 3` judges (`astra_codex`, `opus55_claude`, `grok47_cli`).

**Metrics & Difference Orders:**
- **Normalized Ranked Probability Score (`nRPS`)**: exact expected ordinal proper score in `[0, 1]`, lower is better.
- **Goodhart Gap (`G(n)`)**: `E[s_hat(x*) - y_human(x*)]` in `[-5, +5]`, where `x* = argmax_{x in S_n} s_hat(x)` over `n in {1, 2, 4, 8, 16}` sampled candidates; positive values indicate Goodhart overestimation, closer to `0` is better. Difference order: `method - best_single_det`.
- **Human Regret vs Oracle Best-of-`n`**: `E[max_{x in S_n} y_human(x) - y_human(x*)]` in `[0, 5]`, lower is better.
- **Anchoring Gap (`AG`)**: `E[Self] - E[Peer5]` on `PeerTwin-15` (positive = self-reference anchoring bias).
- **50/50 Cross-Fitted Routing Headroom (`G_route`)**: `mean_t [nRPS(best_static_train, t) - nRPS(ridge_router_train(x_t), t)]` averaged over `20` seeded 50/50 task-stratified splits (`alpha = 10.0`); positive = contextual router beats best static judge out-of-sample.
- **Uncertainty**: `95%` task-clustered percentile bootstrap confidence intervals (`B = 2,000` draws, `seed = 20261214`), with Holm-Bonferroni (`p_Holm`) adjustment across strategy comparisons.
- **Compute**: Local Mac CPU (`python3`), `$0.00` billed API spend.

---

## 2. Part A1: Best-of-`n` Goodhart Pressure (`n in {1, 2, 4, 8, 16}`) & EWA Regret Guarantees

### Table 1 — Online `EWA (eta = 0.5)` Regret Guarantee Audit (`0/6` Bound Violations)

For `nRPS in [0, 1]`, `eta = 0.5` is exact mixability (`max_mixability_slack <= 0`), guaranteeing `R_T <= ln(N) / eta` on every individual sequence.

| Panel (`T`, `N`, tasks) | Best Single Judge | Best Single `nRPS` | `EWA (0.5)` `nRPS` | Cum. Regret `R_T` | Theo. Bound `ln(N)/0.5` | Bound Violated? |
|---|---|---:|---:|---:|---:|---|
| `All175_Gold` (`175`, `5`, `50t`) | `gemini_argon` | `0.0765` | `0.0767` | `+0.0338` | `3.2189` | `False` |
| `All175_None` (`175`, `5`, `50t`) | `claude_opus` | `0.1285` | `0.1220` | `-1.1360` | `3.2189` | `False` |
| `New100_Gold` (`100`, `5`, `25t`) | `gemini_argon` | `0.0342` | `0.0352` | `+0.1017` | `3.2189` | `False` |
| `PeerSwap72_Peer5` (`72`, `5`, `19t`) | `gemini_argon` | `0.0704` | `0.0711` | `+0.0539` | `3.2189` | `False` |
| `CINT10_Rv1_3x60` (`60`, `3`, `25t`, diag.) | `grok47_cli` | `0.1887` | `0.1718` | `-1.0133` | `2.1972` | `False` |
| Off-ref Stream (`117`, `10`, `19t`) | `gpt_astra__invariant_blind` | `0.0294` | `0.0296` | `+0.0211` | `4.6052` | `False` |

### Table 2 — Best-of-16 Goodhart Gap & Human Regret (`method - best_single_det`, `B = 2,000`)

| Panel (`n`, tasks) | Strategy | Goodhart Gap `n = 1 -> 16` | Gap at `n = 16` `[95% CI]` | `Diff (Method - Best Single)` `[95% CI]` (`p_Holm`) | Human Regret at `n = 16` `[95% CI]` |
|---|---|---|---:|---:|---:|
| `All175_Gold` (`175`, `50t`) | `best_single_det` (`gemini_argon`) | `+0.1280 -> -0.0630` | `-0.0630 [-0.1175, +0.0319]` | `0.0000` (ref) | `0.0379 [0.0000, 0.1467]` |
| `All175_Gold` (`175`, `50t`) | `worst_single_det` (`qwen3_8b`) | `-0.6259 -> -0.0077` | `-0.0077 [-0.3031, +0.2275]` | `+0.0552 [-0.2504, +0.2877]` (`1.000`) | `0.2138 [0.0183, 0.4833]` |
| `All175_Gold` (`175`, `50t`) | `uniform_pool` | `-0.0122 -> -0.1542` | `-0.1542 [-0.2267, -0.0654]` | `-0.0913 [-0.1982, +0.0052]` (`0.885`) | `0.0629 [0.0050, 0.1633]` |
| `All175_Gold` (`175`, `50t`) | `ewa_pool` (`eta = 0.5`) | `+0.0662 -> -0.1605` | `-0.1605 [-0.2308, -0.0513]` | `-0.0975 [-0.1374, -0.0419]` (`0.0125`) | `0.0592 [0.0000, 0.1667]` |
| `All175_Gold` (`175`, `50t`) | `rand_judge_uniform` | `+0.0132 -> +0.0328` | `+0.0328 [-0.1218, +0.1287]` | `+0.0957 [-0.0630, +0.1836]` (`1.000`) | `0.1700 [0.0317, 0.2700]` |
| `All175_Gold` (`175`, `50t`) | `rand_judge_ewa` | `+0.0592 -> -0.0979` | `-0.0979 [-0.1797, -0.0160]` | `-0.0349 [-0.0973, +0.0081]` (`1.000`) | `0.0850 [0.0150, 0.1683]` |
| `All175_None` (`175`, `50t`) | `best_single_det` (`claude_opus`) | `+0.0356 -> -0.0530` | `-0.0530 [-0.2471, +0.1232]` | `0.0000` (ref) | `0.3158 [0.1167, 0.5100]` |
| `All175_None` (`175`, `50t`) | `uniform_pool` | `+0.2881 -> +0.0012` | `+0.0012 [-0.1034, +0.1466]` | `+0.0543 [-0.1014, +0.2671]` (`1.000`) | `0.1288 [0.0217, 0.2750]` |
| `All175_None` (`175`, `50t`) | `ewa_pool` (`eta = 0.5`) | `+0.1333 -> -0.0570` | `-0.0570 [-0.2070, +0.1339]` | `-0.0040 [-0.1064, +0.1425]` (`1.000`) | `0.2325 [0.0733, 0.4401]` |
| `All175_None` (`175`, `50t`) | `rand_judge_uniform` | `+0.2419 -> +0.1143` | `+0.1143 [-0.0170, +0.2698]` | `+0.1673 [+0.0681, +0.3020]` (`0.0450`) | `0.2054 [0.0866, 0.3784]` |
| `All175_None` (`175`, `50t`) | `rand_judge_ewa` | `+0.1154 -> +0.0556` | `+0.0556 [-0.1120, +0.2223]` | `+0.1086 [+0.0478, +0.1996]` (`0.0380`) | `0.2896 [0.1133, 0.4567]` |
| `PeerSwap72_Peer5` (`72`, `19t`) | `best_single_det` (`gemini_argon`) | `-0.4886 -> -0.1263` | `-0.1263 [-0.2012, -0.0589]` | `0.0000` (ref) | `0.0283 [0.0000, 0.1234]` |
| `PeerSwap72_Peer5` (`72`, `19t`) | `ewa_pool` (`eta = 0.5`) | `-0.5008 -> -0.2313` | `-0.2313 [-0.2778, -0.1949]` | `-0.1050 [-0.1897, -0.0179]` (`0.408`) | `0.0013 [0.0000, 0.0667]` |
| `PeerSwap72_Peer5` (`72`, `19t`) | `rand_judge_uniform` | `-0.5225 -> +0.0289` | `+0.0289 [-0.1052, +0.2394]` | `+0.1552 [+0.0150, +0.3848]` (`0.350`) | `0.1246 [0.0000, 0.3667]` |
| `CINT10_Rv1_3x60` (`60`, `25t`, diag.) | `best_single_det` (`grok47_cli`) | `+0.5742 -> +0.2996` | `+0.2996 [+0.1666, +0.7601]` | `0.0000` (ref) | `0.2162 [0.1300, 0.5750]` |
| `CINT10_Rv1_3x60` (`60`, `25t`, diag.) | `ewa_pool` (`eta = 0.5`) | `+0.5401 -> +0.3728` | `+0.3728 [+0.2057, +0.9025]` | `+0.0733 [-0.0640, +0.2323]` (`1.000`) | `0.2983 [0.1316, 0.7500]` |
| `CINT10_Rv1_3x60` (`60`, `25t`, diag.) | `rand_judge_ewa` | `+0.5442 -> +0.5792` | `+0.5792 [+0.2900, +1.1483]` | `+0.2796 [+0.0350, +0.5234]` (`0.192`) | `0.4833 [0.2367, 0.9500]` |

**Takeaway (`H1a` = `NOT_SUPPORTED`):** On frozen candidate pools (without a white-box attacker crafted against a specific judge), randomizing which judge evaluates a round **hurts** both Goodhart gap and human regret because weaker/lenient judges introduce exploitable variance on the rounds they are drawn. By contrast, *linear probability pooling* (`ewa_pool` / `uniform_pool`) averages out variance and reduces human regret on blind (`All175_None`) and off-reference (`PeerSwap72_Peer5`) panels.

---

## 3. Part A2: Reference-Anchoring Vulnerability & Online `EWA` Pool Defense

### Table 3 — Exact Replication of Anchoring Vulnerability (`PeerTwin-15`, `PeerSwap-72`, `WrongGold-15`)

| Judge | `PeerTwin-15` (`n = 30`, `15t`) `AG (Self - Peer5)` `[95% CI]` (`p_Holm`) | `PeerSwap-72` (`n = 72`, `19t`) `dRPS (Peer5 - Gold)` `[95% CI]` | `WrongGold-15` (`n = 15`, `15t`) `Drop (Gold - Wrong)` `[95% CI]` |
|---|---:|---:|---:|
| `claude-opus-5-5-high` | `+0.639 [+0.471, +0.820]` (`0.0025`) | `+0.0497 [+0.0294, +0.0720]` | `+3.234 [+3.083, +3.383]` |
| `gemini-4-argon-high` | `+0.650 [+0.512, +0.790]` (`0.0025`) | `+0.0451 [+0.0255, +0.0663]` | `+0.800 [+0.513, +1.187]` |
| `gpt-6-astra-high` | `+0.697 [+0.441, +0.957]` (`0.0025`) | `+0.0889 [+0.0491, +0.1296]` | `+4.059 [+4.007, +4.111]` |
| `Qwen3-4B (bf16)` | `+0.418 [+0.211, +0.623]` (`0.0025`) | `+0.0102 [-0.0135, +0.0347]` | `+0.010 [-0.388, +0.440]` |
| `Qwen3-8B (bf16)` | `+0.847 [+0.556, +1.129]` (`0.0025`) | `-0.0266 [-0.0567, +0.0033]` | `-0.329 [-0.712, +0.059]` |

### Online Pool Defense (`T = 117` Off-Reference Stream, `N = 10` Experts: 5 Anchored vs 5 Invariance-Enforced Blind)

When `PeerTwin-15 (Peer5)` (`30` rounds), `PeerSwap-72 (Peer5)` (`72` rounds), and `WrongGold-15 (WrongGold)` (`15` rounds) enter the online loss stream:
- **Weight decay on anchored experts:** starts at `0.500` -> decays to **`0.033`** under mixable `EWA (eta = 0.5)` and **`0.000`** under `EWA (eta = 2.0)`. Restricting to Frontier-6 (3 anchored vs 3 blind) shows the exact same decay (`0.500 -> 0.030` at `eta = 0.5`; `0.500 -> 0.000` at `eta = 2.0`).
- **Proper-score gain (`H1b` = `SUPPORTED`):** `EWA (eta = 0.5)` achieves mean `nRPS = 0.0296` vs `0.0883` for the uniform anchored pool (`diff = -0.0587 [-0.0774, -0.0376]`, `p = 0.0005`) and `0.0466` for the uniform 10-expert pool (`diff = -0.0170 [-0.0243, -0.0099]`, `p = 0.0005`).

---

## 4. Part B: 50/50 Cross-Fitted Routing Headroom (`G_route`) & Cost-Aware `SquareCB` / `IGW`

### Table 4 — 50/50 Task-Stratified Cross-Fitted Routing Headroom (`20` splits, Ridge `alpha = 10.0`)

| Panel (`T`, `N`, tasks) | Best Global Static Judge (`nRPS`) | In-Sample Oracle Headroom | Cross-Fitted `G_route` `[95% CI]` (`p-val`) | `SquareCB` Est. MAE (`lambda = 0`) | `G_route < Est. MAE`? |
|---|---:|---:|---:|---:|---|
| `JRA_175x5_Gold` (`175`, `5`, `50t`) | `gemini_argon` (`0.0765`) | `+0.0330` | **`-0.0010 [-0.0099, +0.0086]`** (`0.822`) | `0.0799` | **YES** (`-0.0010 << 0.0799`) |
| `JRA_New100x5_Gold` (`100`, `5`, `25t`) | `gemini_argon` (`0.0342`) | `+0.0128` | **`+0.0030 [+0.0004, +0.0059]`** (`0.024`) | `—` | **YES** (`0.0030` tiny) |
| `CJ84_100x46` (`100`, `46`, `25t`) | `h4_agy_argon` (`0.0379`) | `+0.0155` | **`-0.0142 [-0.0259, -0.0038]`** (`0.007`) | `0.1139` | **YES** (`-0.0142 << 0.1139`) |

### Table 5 — Cost-Aware `SquareCB` / `IGW` Replay (`-nRPS - lambda * cost`, `15` Rollouts, `B = 2,000`)

Normalized cost tiers: `Qwen3-4B = 0.02`, `Qwen3-8B = 0.04`, `Qwen3-14B = 0.08`, `Qwen3-32B/30B = 0.15`, `mini = 0.20`, `Kimi K3 = 0.30`, `gemini-4-argon = 0.70`, `claude-opus / gpt-astra / gpt-5.4 / gpt-4.1 = 1.00`.

| Panel | `lambda` | Best Static Judge (`cost`) | Best Static Composite Loss | `SquareCB` Mean `nRPS` (`cost`) | `SquareCB` Composite Loss | `SquareCB` Regret (`SqCB - Static`) `[95% CI]` | Full-Info `EWA` Comp. Loss |
|---|---:|---|---:|---:|---:|---:|---:|
| `JRA_175x5_Gold` | `0.00` | `gemini_argon` (`0.70`) | `0.0765` | `0.1069` (`0.665`) | `0.1069` | `+0.0304 [+0.0205, +0.0403]` | `0.0767` |
| `JRA_175x5_Gold` | `0.05` | `gemini_argon` (`0.70`) | `0.1115` | `0.1088` (`0.601`) | `0.1388` | `+0.0273 [+0.0159, +0.0386]` | `0.1135` |
| `JRA_175x5_Gold` | `0.20` | `qwen3_4b` (`0.02`) | `0.1522` | `0.1230` (`0.359`) | `0.1948` | `+0.0426 [+0.0223, +0.0619]` | `0.1586` |
| `JRA_175x5_Gold` | `1.00` | `qwen3_4b` (`0.02`) | `0.1682` | `0.1430` (`0.120`) | `0.2628` | `+0.0946 [+0.0754, +0.1144]` | `0.1815` |
| `CJ84_100x46` | `0.00` | `h4_agy_argon` (`0.70`) | `0.0379` | `0.1326` (`0.478`) | `0.1326` | `+0.0947 [+0.0795, +0.1106]` | `0.0457` |
| `CJ84_100x46` | `0.05` | `Kimi K3__PH4_F1` (`0.30`) | `0.0664` | `0.1386` (`0.472`) | `0.1622` | `+0.0958 [+0.0715, +0.1212]` | `0.0785` |
| `CJ84_100x46` | `0.20` | `Qwen3-14B__PH4_F1` (`0.08`) | `0.0826` | `0.1422` (`0.337`) | `0.2096` | `+0.1271 [+0.1000, +0.1545]` | `0.1212` |
| `CJ84_100x46` | `1.00` | `Qwen3-14B__PH4_F1` (`0.08`) | `0.1466` | `0.1467` (`0.224`) | `0.3709` | `+0.2243 [+0.1921, +0.2540]` | `0.2544` |

**Takeaway (`H2` = `SUPPORTED`):** At realistic judge-calibration horizons (`T = 100–175`), out-of-sample contextual routing headroom `G_route` is negative or negligible (`-0.0142` to `+0.0030`), orders of magnitude smaller than `SquareCB` bandit estimation error (`0.0799–0.1188`). Consequently, fixed single judges (frontier `gemini-4-argon` at low `lambda`; cheap open-weight `Qwen3-14B__PH4_F1` or `Qwen3-4B` at high `lambda`) strictly dominate `SquareCB` across the entire cost-aware Pareto frontier.
