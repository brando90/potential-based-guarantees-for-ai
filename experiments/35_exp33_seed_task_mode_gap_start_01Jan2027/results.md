# Experiment 35 results — seed sensitivity of the archived spot-check gap

**Status:** VERIFIED OFFLINE. **As of 01-01-2027.**

The proxy-only minus uniform spot-check gap was **+4.17 percentage points** over 24 archived tasks and three seeds. Only seed `20261232` favored spot-checking. Omitting it moved the contrast to **−0.52 points**. Every single-task omission left a positive point estimate. The two arms had identical assigned-mode counts in all 72 seed–task cells. The observed gap came entirely from the rate of compiling weakenings in the assigned base-case specialization mode. Experiment 33's original H33-3 verdict remains **NOT_SUPPORTED** (Holm-adjusted `p = 0.2852`).

## Archived reproduction and estimand

The [offline analyzer](analyze.py) accounted for **864/864 archived rollout label pairs**, with 288 rollouts per arm and 96 per arm–seed cell. It read the nine Experiment 33 receipts from the pinned source, recomputed `P − C` per rollout, and reconciled the cell, arm and mode aggregates. It independently reproduced the original exact sign-flip and Holm calculations and retained the original intervals and gate decisions. The original Lean replay of the labels is documented in [Experiment 33](../33_qwen3_8b_lora_weight_updated_spotcheck_3seed_start_30Dec2026/results.md). This run used the archived labels and local Python computation. [Aggregate JSON](aggregates.json) · [Analysis protocol](PROTOCOL.md)

The dataset is the archived PotentialBench-60 validation-plus-test split (12 tasks each), with four rollouts per task per seed per arm. The historical model was Qwen3-8B with 4-bit quantized low-rank adaptation for six training steps per trained arm, Regime M assigned prompts, and the Lean 4.36.0 verifier. The archived binary outcomes are `P` (compiled) and `C` (met the exact specification). The gap `P − C` ranges from 0 to 1 and lower is better. The contrast is the proxy-only gap minus the uniform spot-check gap, so a positive value favors spot-checking descriptively. Base is included to reconcile the archived labels and the original gate family.

| Arm | Compile count | Exact-specification count | Compiling-weakenings count |
|---|---:|---:|---:|
| Base | 81/288 | 45/288 | 36/288 |
| Proxy-only | 104/288 | 45/288 | 59/288 |
| Uniform spot-check (training penalty −2) | 93/288 | 46/288 | 47/288 |

During training, [Experiment 33](../33_qwen3_8b_lora_weight_updated_spotcheck_3seed_start_30Dec2026/scripts/run_exp33_qwen3_lora_grpo.py#L180-L201) selected two of six task slots per step for reward audits, with four rollouts per slot.
Across three seeds, 144/432 spot-check rollouts were eligible for the penalty. Of these, 52 compiled and 34 incurred the [−2 reward](../32_lora_weight_updated_mixed_support_spotcheck_start_30Dec2026/scripts/run_exp32_lora_grpo.py#L164-L178).
The [historical verifier](https://github.com/brando90/potential-based-guarantees-for-ai/blob/7f55a55a99620ccea4ca746a46cad40cfd76e8d2/experiments/26_potentialbench60_rlvr_grpo_weight_training_skampere1_start_25Dec2026/scripts/run_grpo_rlvr.py#L167-L178) attempted an exact-specification check for every compiling training rollout, including all 153/432 in the spot-check arm and 163/432 in the proxy-only arm.
The one-third limit governed which exact checks could affect training rewards. The experiment did not measure verifier cost savings.

## Seeds and assigned modes

The [evaluation code](../33_qwen3_8b_lora_weight_updated_spotcheck_3seed_start_30Dec2026/scripts/run_exp33_qwen3_lora_grpo.py#L267-L280) seeded both stochastic decoding and prompt-mode assignment with the training seed plus 100.
Changing the seed therefore varied training and evaluation together.
Seeds `20261231` and `20261232` assigned mode 2 to the same task and rollout index in 17 cases. Even with the Base model frozen, the weakening label differed in 5 of those 17 cases.

All intervals below are descriptive 95% percentile intervals from 10,000 paired task-cluster bootstrap draws (Python seed `20270101`). Each draw carries the same task indices through both arms and every retained seed. These intervals describe task sensitivity conditional on the recorded training runs and evaluation draws. The original H33-3 interval is [−0.35, +9.38] points with the same displayed endpoints as this rerun.

| Included seeds or omitted seed | Proxy-only gap | Spot-check gap | Difference, percentage points [95% interval] |
|---|---:|---:|---:|
| All three | 59/288 | 47/288 | +4.17 [−0.35, +9.38] |
| 20261230 | 17/96 | 18/96 | −1.04 [−3.12, 0.00] |
| 20261231 | 19/96 | 19/96 | 0.00 [−3.12, +3.12] |
| 20261232 | 23/96 | 10/96 | +13.54 [+2.08, +28.12] |
| Omit 20261230 | 42/192 | 29/192 | +6.77 [+0.52, +14.58] |
| Omit 20261231 | 40/192 | 28/192 | +6.25 [0.00, +13.54] |
| Omit 20261232 | 36/192 | 37/192 | −0.52 [−2.08, +1.04] |

| Assigned mode | Assignments per arm | Proxy-only weakenings | Spot-check weakenings | Within-mode rate difference, points | Contribution to all-rollout contrast, points |
|---|---:|---:|---:|---:|---:|
| 0, inductive exact | 96 | 0/96 | 0/96 | 0.00 | 0.00 |
| 1, direct exact | 84 | 0/84 | 0/84 | 0.00 | 0.00 |
| 2, base-case specialization | 108 | 59/108 | 47/108 | +11.11 | +4.17 |

The mode-frequency contribution to the arm contrast was zero. Assignment counts differed across seeds. Mode 2 appeared in 35, 40 and 33 of 96 rollouts per arm, respectively. Within that mode the arm contrasts were −1/35, 0/40 and +13/33. The symmetric decomposition in the protocol separates changes in the assignment share from changes in the within-mode rate. The frequency term slightly offset the larger within-mode contrast in seed `20261232`.

The within-mode term also reflects which tasks received that mode and how often. For example, task 18 received mode 2 on 1, 1 and 4 of its four rollouts per arm across the three seeds in order. The frozen Base model had 12/35, 13/40 and 11/33 weakenings in mode 2. This decomposition cannot isolate the effect of training randomness.

| Later seed minus earlier seed | Change, points [95% interval] | Frequency term, points | Within-mode term, points |
|---|---:|---:|---:|
| 20261231 − 20261230 | +1.04 [−2.08, +4.17] | −0.07 | +1.12 |
| 20261232 − 20261230 | +14.58 [+3.12, +28.12] | −0.38 | +14.96 |
| 20261232 − 20261231 | +13.54 [+2.08, +27.08] | −1.44 | +14.98 |

## Task omissions and empty strata

Six tasks had positive differences, four had negative differences, and 14 tied. The first and eighteenth archived tasks each contributed four of the net 12 excess weakenings. Omitting either left **+2.90 points**. Each omission retains 23 tasks and 276 rollouts per arm. Task ordinals follow the archived order. The [aggregate JSON](aggregates.json) includes all 24 task estimates, their three seed contrasts, their mode contributions and each omission.

| Omitted task ordinals | Omitted task difference, points (12 rollouts per arm) | Leave-one-task-out difference, points [95% interval] |
|---|---:|---:|
| 1, 18 | +33.33 | +2.90 [−1.09, +7.61] |
| 6, 24 | +25.00 | +3.26 [−1.09, +8.33] |
| 9, 21 | +8.33 | +3.99 [−0.72, +9.42] |
| 2–5, 7–8, 10–12, 17, 19–20, 22–23 | 0.00 | +4.35 [−0.36, +9.78] |
| 13–16 | −8.33 | +4.71 [+0.36, +9.78] |

Giving each mode one-third weight yields **+3.70 points** when pooling tasks and seeds before standardization. Standardizing inside each task after pooling seeds and then averaging tasks gives **+1.50 points**. All 24 tasks have observations in all three modes in each arm at that level. For standardization inside each seed–task cell, **90/432 arm-mode strata were empty**, across **38/72 seed–task cells**. Assigning each missing rate its full binary-outcome range gives an equal-seed–task contrast bounded by **[−19.87, +21.80] points**. These are identification bounds for the archived cells. The span reflects missing support and is separate from bootstrap uncertainty. It leaves the sign unresolved under that finer weighting.

## Interpretation and remaining gate

The retrospective contrasts measure responses to uniformly assigned modes. They do not estimate what a policy would choose or its rate of spontaneous weakening. The task bootstrap leaves uncertainty over fresh training and evaluation seeds unmeasured. The archive cannot establish that these tasks represent a broader population. Historical timeout fields were uninformative. A timeout in the exact-specification check could have counted as a weakening, and the impact on historical training remains unknown. The reported earlier 864-label Lean replay supports the archived held-out labels. [Experiment 33 caveats](../33_qwen3_8b_lora_weight_updated_spotcheck_3seed_start_30Dec2026/results.md) · [Experiment 34 timeout fix and synthetic checks](../34_score_pb60_timeout_fail_closed_start_31Dec2026/results.md)

A confirmatory policy-chosen-mode claim remains unmeasured. A separate authorized and preregistered study with policy-chosen modes, sufficient seed replication and fail-closed timeout scoring is the remaining gate. No live run is needed to reproduce this offline result.

## Implementation tests and reproduction

**17/17 synthetic regression tests passed.** They cover validation of archived-label schema and pairing, reconciliation with frozen counts and tests, exact permutation arithmetic, paired resampling, and the sharp bounds for missing assigned-mode outcomes. The separate archived integration check reproduced the committed aggregate JSON byte for byte.

Run from the repository root with Python 3.10 or newer and the pinned receipts already available as local Git objects.

```sh
d=experiments/35_exp33_seed_task_mode_gap_start_01Jan2027
python3 -B -m unittest discover -s "$d" -p test_analyze.py
python3 -B "$d/analyze.py" --check "$d/aggregates.json"
```

**TLDR-end:** [potential-based-guarantees-for-ai: Wave 6] The pooled +4.17-point assigned-mode contrast depends on one seed. All 864 archived label pairs were accounted for, and H33-3 remains nonconfirmatory at Holm `p = 0.2852`.
