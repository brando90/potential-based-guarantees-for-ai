# Experiment 04: Bandit replay over formal-verification environments from Anarres' Vero repeated measurement

**Status: NOT STARTED, waiting on round-robin** (planned 14 Dec 2026; no agent launched; no results exist).

**Project:** RL env scaling startup / Anarres cyber formal-verification program. **Memo:** paper_latex_and_notes/memos/rl-env-scaling.md §3.1, §3.2 and §5 E4/E6.

**Anarres tie-in:** Cyber: formal verification (repeated measurement: 32 attempts, 4 development repositories, 1,653 of 2,776 specification trials strictly passed, 289 mixed specification groups, signal from two repositories).

## Hypothesis

Because usable signal (mixed-outcome specification groups) is concentrated in two of four development repositories, a bandit over (repository x mode) arms finds mixed-signal arms with at least 1.5x the yield of uniform allocation at a matched attempt budget, and the measured concentration quantifies how fragile 'task-only' signal estimates are.

## Data

Public Anarres release: data/formal-verification/vero/ (README section 'repeated-measurement-result', aggregate_codex_sol_measurements.py, aggregate_probe_measurements.py, measurement-analysis.codex-sol-v1.json and any per-attempt or per-specification result files it points to), experiments/cyber/formal-verification/ . Shallow-clone into data_local/anarres. If only aggregates (not per-attempt rows) are released, replay on whatever granularity exists and say so; if nothing usable exists, BLOCKED.md.

## Success criterion

SUPPORTED if a bandit achieves >= 1.5x uniform yield at budget 16 with a CI excluding 1.0, AND the best-arm identity is stable in >= 80% of split halves; otherwise report the fragility as the finding.

## Estimated cost

1-2 h agent time, CPU only. Marginal cost $0. Quota share small [U].

## Assigned account

Picker output at 09:40 AM PT Dec 14 (snapshot as of 07:25 AM PT): USE personal-codex (codexd, weekly 99% left, reserve 20%); fallbacks in order: personal-google-agy (agy), vals-claude (clauded-vals). Gated: personal-claude (weekly 0% until Dec 14 11:00 PM PT), vals-codex 16%, stanford-codex 19%. Re-run the picker at launch; the real pick is whatever it prints then.

Record the actual pick (account id, CLI, picker reading) in `logs/launch.md` when launched.

## Exact prompt

[`prompt.md`](prompt.md) holds the exact prompt (paste verbatim into the chosen CLI). Launch from the Mac clone after running the picker:

```bash
cd ~/potential-based-guarantees-for-ai && mkdir -p experiments/04_rl_formal_verification_env_bandit_replay_start_14Dec2026/logs
# personal-codex -> codexd
nohup codexd exec "$(cat experiments/04_rl_formal_verification_env_bandit_replay_start_14Dec2026/prompt.md)" > experiments/04_rl_formal_verification_env_bandit_replay_start_14Dec2026/logs/agent_run.log 2>&1 &
# personal-google-agy -> agy
nohup agy --dangerously-skip-permissions -p "$(cat experiments/04_rl_formal_verification_env_bandit_replay_start_14Dec2026/prompt.md)" > experiments/04_rl_formal_verification_env_bandit_replay_start_14Dec2026/logs/agent_run.log 2>&1 &
# personal-claude or vals-claude -> clauded / clauded-vals
nohup clauded -p "$(cat experiments/04_rl_formal_verification_env_bandit_replay_start_14Dec2026/prompt.md)" > experiments/04_rl_formal_verification_env_bandit_replay_start_14Dec2026/logs/agent_run.log 2>&1 &
```

## Logs and results

Empty until launched: `logs/`, `results.md`.
