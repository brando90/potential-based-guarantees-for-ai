# How much probing reproduces the full environment choice?

**NOT_SUPPORTED · numerically checked.** The betting rule matched the full probe in every replay but used 99.94% to 100% of its tokens on average. It passed the combined criterion at **0 of 4 scales**. Successive halving passed at **1 of 4**, the frozen 14B test. It used about 48% at each scale, but its mean regret exceeded fixed HL by small amounts at every smaller scale. The [protocol](PROTOCOL.md) required success at 3 or more scales.

**Resolution limit · numerically checked.** Sampling 25% of prompts per quadrant reproduced the full choice at least 95% of the time at 1.7B, 8B and 14B. At 4B, agreement was 90.22% at that budget and 98.82% at 50%. At 8M training tokens, the 4B forecast lead was 1.208 percentage points (pp). The estimated gap needed to clear the 95th percentile of sampling error fell from 1.825 pp at a quarter probe to 0.928 pp at a half probe.

**Allocation advantage · NOT_ESTABLISHED · numerically checked.** On 14B, both sequential methods, full probing, fixed HL and the released crossover all chose HL throughout. At 16M training tokens, LL led HL by 0.862910 pp. On 8B the full choice missed the observed winner at every budget. Reproducing the predictor and maximizing actual gain were different objectives in these panels.

## Sequential decisions · numerically checked

All tables use the same Qwen3 Base panels and splits shown below. Each scale has 10,000 paired random orders of the four quadrants, without replacement. Each draw buys all 8 responses to a prompt. The denominator is the measured cost of 256 groups per quadrant, including capped responses. The comparison starts after the quadrants have been constructed.

P(full) measures agreement with the full frozen forecast. P(best) measures selection of the observed utility maximizer. Higher is better for both. Regret is best minus selected held-out pass@1 gain, in [0, 100] pp. Extra regret is rule minus fixed HL. Lower is better for regret and token fraction. Probabilities and fractions range from 0 to 1. Each supported training budget has equal weight within a permutation.

| Scale | Rule | P(full) | P(best) | Regret pp | Extra vs HL pp | Tokens / full | P(cost ≤ half) | Verdict |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1.7B | betting | 1.0000 | 0.000000 | 1.05483504 | +0.00000000 | 0.999731 | 0.0000 | NOT_SUPPORTED |
| 1.7B | halving | 0.9999 | 0.000000 | 1.05491633 | +0.00008128 | 0.482294 | 0.8054 | NOT_SUPPORTED |
| 4B | betting | 1.0000 | 0.666667 | 0.16702137 | +0.00000000 | 1.000000 | 0.0000 | NOT_SUPPORTED |
| 4B | halving | 0.9982 | 0.666067 | 0.16785942 | +0.00083804 | 0.482299 | 0.7423 | NOT_SUPPORTED |
| 8B | betting | 1.0000 | 0.000000 | 0.63217513 | +0.00000000 | 1.000000 | 0.0000 | NOT_SUPPORTED |
| 8B | halving | 0.9998 | 0.000133 | 0.63218819 | +0.00001307 | 0.482084 | 0.7557 | NOT_SUPPORTED |
| 14B | betting | 1.0000 | 0.666667 | 0.28763655 | +0.00000000 | 0.999410 | 0.0000 | NOT_SUPPORTED |
| 14B | halving | 1.0000 | 0.666667 | 0.28763655 | +0.00000000 | 0.482412 | 0.7637 | SUPPORTED |

The decision uses mean token fraction ≤0.50, P(full) ≥0.95 and no increase in mean regret against either released comparator. P(cost ≤ half) shows how often a single permutation stayed within half the tokens. Halving sets its budget from a pilot and pays for each whole group that crosses a threshold. Its mean satisfies the cost rule even though some permutations exceed half.

**Analytical.** The strict point-estimate criterion can reject a tiny change. At 1.7B, halving selected LL just once in 10,000 orders. This explains the extra 0.00008128 pp there. The Monte Carlo standard error of the difference is 0.00008128 pp because fixed HL has constant regret. The failure alone does not establish harm beyond this replay.

## Ground truth and baselines · numerically checked

| Scale | Split | Training tokens (M) | Observed best | Full probe tokens | Full and HL regret pp | Original regret pp | Crossover regret pp |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1.7B | train | 8 / 16 | HH / HH | 70,834,341 | 1.05483504 | — | unknown [0, 2.561077] |
| 4B | train | 8 / 16 / 24 | LL / HL / HL | 68,366,486 | 0.16702137 | — | unknown [0, 6.851435] |
| 8B | validation | 8 / 16 / 24 | LL / HH / HH | 69,424,945 | 0.63217513 | 0.63217513 | unknown [0, 3.784767] |
| 14B | test | 8 / 16 / 24 | HL / LL / HL | 73,886,662 | 0.28763655 | 0.28763655 | 0.28763655 |

**Cited.** [Anarres mathematics](https://github.com/anarres-organization/anarres/tree/67e10457d40edca9efaaf5673f31fb3a83523ce0/experiments/mathematics/environment-utility) reports 32 NeMo GRPO trajectories on OpenR1-Math, with training seeds 9001 and 9002 per scale and arm. Utility is change from the scale-specific warm start on the same disjoint 1,000-prompt pass@1 panel. H and L denote high and low. The first letter refers to mixed groups and the second to admission. The [development receipt](analysis_development.md) predates the [test run](logs/test.txt). The original study used the smaller scales to develop the final predictor. This CPU replay fitted no model.

**Numerically checked.** For 1.7B and 4B the table reconstructs gains by linearly interpolating each seed's measured checkpoints at matched training tokens and then averaging. Common support ends at 19,686,634 tokens for 1.7B, so 24M is omitted there. At 8B and 14B we used released seed-level gains directly. Original regret comes from the prospective scores where available. The [8B cost/admission forecast](logs/preflight.txt) and [14B density/coverage forecast](logs/preflight_test.txt) both reproduced to floating-point precision. For the common replay, the final frozen density/coverage rule chose HL at every scale. Fixed HL costs zero additional Stage-D tokens.

**Crossover outside 14B · NOT_ESTABLISHED · cited.** The public [decision audit](https://github.com/anarres-organization/anarres/blob/67e10457d40edca9efaaf5673f31fb3a83523ce0/experiments/mathematics/environment-utility/results/sensitivity/14b_decision_margin_audit.csv) gives crossover actions only at 14B. The other brackets span the best to worst feasible mean regret, with no assumed action. Every smaller-scale failure already follows from cost or fixed-HL regret. For the measured crossover we charge the full probe by convention. Its least possible cost is unknown.

## Minimum resolvable gap and stopping errors · numerically checked

Slash-separated values follow the training budgets above in ascending order. Full lead is the best minus second-best **forecast**. The first tested budget column refers to uniform prompt counts. All early betting stops occurred at 252 groups per arm. False early means a certificate for the wrong full-probe choice. Any exclusion counts the fraction of permutations in which any true coordinate fell outside its interval at any scheduled look, including diagnostic looks after stopping.

| Scale | Full lead pp | First tested budget ≥95% agreement | Early stops | False early | Conditional upper | Any exclusion |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1.7B | 1.736 / 2.557 | 25% | 169 | 0 | 0.022225 | 0.0050 |
| 4B | 1.208 / 1.779 / 2.112 | 50% | 0 | 0 | — | 0.0067 |
| 8B | 1.363 / 2.008 / 2.384 | 25% | 0 | 0 | — | 0.0067 |
| 14B | 1.631 / 2.402 / 2.852 | 25% | 373 | 0 | 0.010194 | 0.0068 |

The unconditional type-I style miss rate was 0/10,000 at each scale, with a two-sided 95% Wilson interval of [0, 0.000384] per scale. Conditional miss rates were zero where early stops occurred. The conditional upper column gives the corresponding Wilson upper endpoint. A dash means no early stops. An interval can exclude a coordinate without certifying the wrong arm.

**Analytical.** The mass gap is the 95th percentile of the largest absolute pairwise estimation error in mean admitted mass per prompt, in group-mean-centered units. The forecast gap is the smallest common lead to clear the 9,500th ordered maximum challenger-minus-winner error, in predicted pp, with strict inequality at ties. A common lead can be conservative when the competitors have unequal gaps. These empirical thresholds describe sampling noise on the released panels only.

| Scale | Probe | Groups/arm | P(full) | P(best) | Regret pp | Tokens / full | Mass gap | Forecast gap pp | P(any zero) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1.7B | 5% | 13 | 0.7875 | 0.044400 | 1.15082569 | 0.050795 | 0.8626 | 3.406 / 5.017 | 0.1121 |
| 1.7B | 10% | 26 | 0.8756 | 0.009100 | 1.14011866 | 0.101543 | 0.6044 | 2.796 / 4.118 | 0.0051 |
| 1.7B | 25% | 64 | 0.9837 | 0.000200 | 1.06771090 | 0.250014 | 0.3462 | 1.339 / 1.972 | 0.0000 |
| 1.7B | 50% | 128 | 0.9999 | 0.000000 | 1.05491633 | 0.500043 | 0.1973 | 0.721 / 1.062 | 0.0000 |
| 1.7B | 100% | 256 | 1.0000 | 0.000000 | 1.05483504 | 1.000000 | 0.0000 | 0.000 / 0.000 | 0.0000 |
| 4B | 5% | 13 | 0.7554 | 0.564533 | 0.50792304 | 0.050784 | 0.7962 | 2.827 / 4.165 / 4.944 | 0.2829 |
| 4B | 10% | 26 | 0.7432 | 0.568867 | 0.47092937 | 0.101567 | 0.5510 | 3.358 / 4.947 / 5.873 | 0.0446 |
| 4B | 25% | 64 | 0.9022 | 0.633567 | 0.22071676 | 0.250082 | 0.3223 | 1.825 / 2.688 / 3.192 | 0.0000 |
| 4B | 50% | 128 | 0.9882 | 0.662733 | 0.17251521 | 0.500074 | 0.1831 | 0.928 / 1.366 / 1.622 | 0.0000 |
| 4B | 100% | 256 | 1.0000 | 0.666667 | 0.16702137 | 1.000000 | 0.0000 | 0.000 / 0.000 / 0.000 | 0.0000 |
| 8B | 5% | 13 | 0.7790 | 0.098533 | 0.71928714 | 0.050761 | 0.7268 | 2.946 / 4.340 / 5.153 | 0.1971 |
| 8B | 10% | 26 | 0.8105 | 0.070133 | 0.71341428 | 0.101562 | 0.4992 | 3.089 / 4.550 / 5.402 | 0.0239 |
| 8B | 25% | 64 | 0.9564 | 0.014633 | 0.64891520 | 0.250016 | 0.2891 | 1.565 / 2.305 / 2.737 | 0.0000 |
| 8B | 50% | 128 | 0.9985 | 0.000500 | 0.63274585 | 0.500063 | 0.1675 | 0.807 / 1.189 / 1.411 | 0.0000 |
| 8B | 100% | 256 | 1.0000 | 0.000000 | 0.63217513 | 1.000000 | 0.0000 | 0.000 / 0.000 / 0.000 | 0.0000 |
| 14B | 5% | 13 | 0.8410 | 0.588333 | 0.69608456 | 0.050801 | 0.7508 | 2.919 / 4.300 / 5.105 | 0.1247 |
| 14B | 10% | 26 | 0.9180 | 0.632033 | 0.44482151 | 0.101569 | 0.5131 | 2.593 / 3.820 / 4.535 | 0.0076 |
| 14B | 25% | 64 | 0.9952 | 0.665000 | 0.29342534 | 0.250028 | 0.2998 | 1.282 / 1.889 / 2.242 | 0.0000 |
| 14B | 50% | 128 | 1.0000 | 0.666667 | 0.28763655 | 0.500069 | 0.1733 | 0.742 / 1.093 / 1.297 | 0.0000 |
| 14B | 100% | 256 | 1.0000 | 0.666667 | 0.28763655 | 1.000000 | 0.0000 | 0.000 / 0.000 / 0.000 | 0.0000 |

**Analytical.** P(any zero) records the chance that at least one arm had no admitted mass in the prefix. Such arms rank last because the log density is undefined. A sparse competitor can therefore be unselectable in a short prefix and return at a longer one. Resolution need not improve monotonically. A 50% prompt count also need not cost exactly half the tokens.

## Regression checks and limits

**Numerically checked.** The [small-scale gate](logs/release_development.txt) returned REJECT for 1.7B. The maximum starting-success spread was 0.03564453125 against a 0.03 limit. Integrity passed, and 4B, 8B and [14B](logs/release_test.txt) passed their gates. We retained 1.7B with this balance caveat. The small-scale evaluator records a manifest hash but does not use its contents to decide. We supplied a local inventory of the released inputs and aliased the scale directory name. The upstream inspection verified the release after the test opened.

**Numerically checked.** The release's group-mean-centered admitted mass and the forecast's leave-one-out mass differ by a factor of 8/7. The code checks both reconstructions and uses the latter for density. The factor cancels in effective coverage. The following step-128 mean gains in pp are descriptive endpoints at different token costs. Higher is better. HL has the largest endpoint gain at every scale, while the matched-budget winners vary.

| Scale | HH | HL | LH | LL |
| --- | ---: | ---: | ---: | ---: |
| 1.7B | -0.30 | +3.20 | -3.90 | +2.00 |
| 4B | +0.40 | +5.60 | -7.10 | +2.40 |
| 8B | -2.10 | +1.55 | -3.65 | +1.15 |
| 14B | +0.85 | +5.65 | -2.00 | +0.15 |

**Cited and analytical.** The [betting method](https://arxiv.org/abs/2010.09686) uses the remaining finite-population mean under each candidate value. We bound mass, squared mass and cost simultaneously across arms at δ = 0.05 per scale and propagate those bounds through the frozen score. Requiring the best arm’s interval to clear every competitor’s interval is conservative. The guarantee covers random order on a fixed panel. It says nothing about fresh generations, changing policies or whether the score predicts held-out gains.

**Numerically checked.** [Per-budget results](logs/by_budget.csv) include arm counts and Monte Carlo standard errors. The [development](logs/development.json) and [test](logs/test.json) files store scale means and standard errors as pairs, seed-level gains, interval diagnostics and gates. The [tables](logs/tables.txt) and [repeat log](logs/repeat.txt) record the inputs to this report and the identical rerun. Uncertainty is over probe permutations only. The training seeds, symbolic verifier outputs and held-out panel are fixed. No Lean proof was attempted.
