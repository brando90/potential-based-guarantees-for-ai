# Experiment 11: crossover exposure $q^\star$ in the difficulty-confound addition experiments

**Question.** At which exposure fraction $q^\star$ to the compositional (carry) stratum do the two strata tie in test accuracy? $q^\star$ is the "exposure-equivalent difficulty" discussed in the difficulty-confound memo ([difficulty-confound memo](../../paper_latex_and_notes/memos/difficulty-confound.md), §4.2–4.3).

**Data.** Committed result CSVs from [brando90/the-difficulty-confound](https://github.com/brando90/the-difficulty-confound) (read at commit `e6a4186e`):
- `experiments/archive/03_answer_matched_alignment/expt_v1/results/test_metrics.csv`
- `experiments/archive/04_monotone_ridge_heldout_addition/expt_v1/results/test_metrics.csv`
- `experiments/archive/06_compositional_carry_marginal_matched/expt_v1/results/cell_test_metrics.csv`

The scripts read these from a local clone at `/tmp/dc2` (as written by the analysis author). To reproduce:

```bash
git clone --depth 1 https://github.com/brando90/the-difficulty-confound /tmp/dc2
python3 scripts/qstar_bump_exp03_04.py   # Exp. 03 and Exp. 04
python3 scripts/qstar_bump_exp06.py      # Exp. 06
```

Requires Python 3 and NumPy.

**Method.** For each width and training step, the lead of the compositional stratum over the comparison stratum is averaged over the 8 seeds at each exposure $q$. $q^\star$ is the linearly interpolated zero crossing of that mean lead curve. The interval is a percentile bootstrap over seeds (1000 resamples). $A$ is half the difference of the leads at the extreme exposures (alignment half-contrast) and $s$ is their average (structure offset). This is an exploratory, post hoc re-analysis, not a preregistered gate.

**Outputs.** [`run_output_exp03_04.txt`](run_output_exp03_04.txt), [`run_output_exp06.txt`](run_output_exp06.txt), summarized in [`results.md`](results.md).
