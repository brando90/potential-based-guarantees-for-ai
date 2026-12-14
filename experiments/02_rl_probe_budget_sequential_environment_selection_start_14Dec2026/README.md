# Experiment 02: How cheaply can the best environment be identified? Sequential probe budgets vs Anarres' full probe

**Status: NOT_SUPPORTED · numerically checked (12-14-2026).** [Results and resolution limits](results.md) · [Frozen protocol](PROTOCOL.md) · [Per-budget estimates](logs/by_budget.csv)

**Project:** RL env scaling startup / Anarres mathematics program. **Memo:** paper_latex_and_notes/memos/rl-env-scaling.md §3.1, §3.4, §3.5, §5.

**Anarres tie-in:** Mathematics: environment utility across model scale (allocation regret and probe cost).

## Hypothesis

Per-environment usable-signal rho and coverage H can be estimated with a betting confidence sequence / successive halving from far fewer probe prompts (and generated tokens) than the full 4,000-prompt probe while still identifying the same best-of-four environment with probability >= 95%, and with allocation regret no worse than the released fixed-label and crossover rules.

## Data

Public Anarres release: experiments/mathematics/environment-utility/ (data/prerl_measurements, data/training_cells, results/, scripts/inspect_release.py, scripts/evaluate_*_stage_d.py). Shallow-clone into data_local/anarres. The study's observed held-out utilities (pass@1 gains of the 32 trajectories: 4 scales x 4 quadrants x 2 trajectories) are the ground truth; the frozen forecasts and released allocation regret are the baselines.

## Success criterion

SUPPORTED if the sequential rule matches the full-probe choice with probability >= 0.95 using <= 50% of the probe tokens at >= 3 of 4 scales, with allocation regret not larger than the released rules. Otherwise report the resolution limit (minimum resolvable gap) as the result.

## Estimated cost

1-2 h agent time, CPU only. Marginal cost $0. Quota share small to moderate [U].

## Assigned account

Picker output at 09:40 AM PT Dec 14 (snapshot as of 07:25 AM PT): USE personal-codex (codexd, weekly 99% left, reserve 20%); fallbacks in order: personal-google-agy (agy), vals-claude (clauded-vals). Gated: personal-claude (weekly 0% until Dec 14 11:00 PM PT), vals-codex 16%, stanford-codex 19%. Re-run the picker at launch; the real pick is whatever it prints then.

Record the actual pick (account id, CLI, picker reading) in `logs/launch.md` when launched.

## Exact prompt

[`prompt.md`](prompt.md) holds the exact prompt (paste verbatim into the chosen CLI). Launch from the Mac clone after running the picker:

```bash
cd ~/potential-based-guarantees-for-ai && mkdir -p experiments/02_rl_probe_budget_sequential_environment_selection_start_14Dec2026/logs
# personal-codex -> codexd
nohup codexd exec "$(cat experiments/02_rl_probe_budget_sequential_environment_selection_start_14Dec2026/prompt.md)" > experiments/02_rl_probe_budget_sequential_environment_selection_start_14Dec2026/logs/agent_run.log 2>&1 &
# personal-google-agy -> agy
nohup agy --dangerously-skip-permissions -p "$(cat experiments/02_rl_probe_budget_sequential_environment_selection_start_14Dec2026/prompt.md)" > experiments/02_rl_probe_budget_sequential_environment_selection_start_14Dec2026/logs/agent_run.log 2>&1 &
# personal-claude or vals-claude -> clauded / clauded-vals
nohup clauded -p "$(cat experiments/02_rl_probe_budget_sequential_environment_selection_start_14Dec2026/prompt.md)" > experiments/02_rl_probe_budget_sequential_environment_selection_start_14Dec2026/logs/agent_run.log 2>&1 &
```

## Logs and results

**Numerically checked.** Betting passed the combined rule at 0 of 4 scales. Halving passed only at 14B. The [train and validation analysis](analysis_development.md) was committed before the test. The released Stage-D denominator is four panels of 256 prompts per scale. The 4,000 prompts in the hypothesis describe the earlier construction pool.

### Reproduction

Run from this experiment directory with Python 3.11, a C++17 compiler and Git. The commands below rerun the upstream checks and compare the entire seeded replay against the committed aggregates without replacing them. The ignored data directory holds the checkout, environment and compiled library. Start with an empty cache or reuse a checkout at the pinned revision.

```bash
mkdir -p data_local logs
git clone --depth 1 https://github.com/anarres-organization/anarres.git data_local/anarres
git -C data_local/anarres fetch --depth 1 origin 67e10457d40edca9efaaf5673f31fb3a83523ce0
git -C data_local/anarres checkout --detach FETCH_HEAD
python3.11 -m venv data_local/venv
data_local/venv/bin/python -m pip install --no-cache-dir numpy==2.2.6 pytest==8.4.2
data_local/venv/bin/python -Bu scripts/release.py development > logs/local-development.log 2>&1
data_local/venv/bin/python -Bu scripts/release.py test > logs/local-test.log 2>&1
data_local/venv/bin/python -Bu scripts/verify.py --repeat > logs/local-repeat.log 2>&1
data_local/venv/bin/python -Bu -m pytest -q -s -p no:cacheprovider scripts/test_replay.py > logs/local-checks.log 2>&1
```

The original script order was [release checks](scripts/release.py), [input checks](scripts/check_inputs.py) and [replay](scripts/replay.py) with the argument `development`, followed by the same sequence with `test`. The test entry points check the committed development files before proceeding. [Table generation](scripts/tables.py) reads the JSON logs and the local upstream gate output.

* [Development checks](logs/release_development.txt) and [replay](logs/development.txt)
* [Test checks and upstream inspection](logs/release_test.txt) and [replay](logs/test.txt)
* [Repeat verification](logs/repeat.txt) and [deterministic tests](logs/checks_final.txt)
