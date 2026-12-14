# Experiment 02: How cheaply can the best environment be identified? Sequential probe budgets vs Anarres' full probe

**Status: RUNNING since 2026-12-14 09:44 PST** on personal-codex (codexd), picked by round-robin; log in logs/agent_run.log.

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

Empty until launched: `logs/`, `results.md`.
