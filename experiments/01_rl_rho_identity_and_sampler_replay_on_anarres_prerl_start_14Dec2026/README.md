# Experiment 01: rho identity and offline sampler replay on Anarres pre-RL measurements

**Status: RUNNING since 2026-12-14 09:44 PST** on personal-codex (codexd), picked by round-robin; log in logs/agent_run.log.

**Project:** RL env scaling startup / Anarres mathematics program. **Memo:** paper_latex_and_notes/memos/rl-env-scaling.md §3.1 and §5 E1.

**Anarres tie-in:** Mathematics: environment utility across model scale.

## Hypothesis

The expected absolute advantage mass of a group obeys a closed form in the success probability p (E sum|A_i| = 2Gp(1-p) for mean-baseline advantage, with an exact LOO-advantage analogue), and recomputing rho from the released response-level metadata reproduces the released rho. Under a static-policy replay, p(1-p)-top-k and SquareCB-IGW samplers produce at least 1.5x the usable signal density rho of uniform sampling at each of the four model scales.

## Data

Public Anarres release: experiments/mathematics/environment-utility/{data/prerl_measurements, scripts/summarize_prerl.py, scripts/reproduce_tables.py, results/} in https://github.com/anarres-organization/anarres. Clone it (shallow) into data_local/anarres. Four scales (Qwen3 Base 1.7B, 4B, 8B, 14B), 4,000 candidate prompts per scale with response-level metadata, four 256-prompt quadrants HH/HL/LH/LL. Do not use or reproduce any private rl-env-scaling data.

## Success criterion

SUPPORTED if (B) reproduces released rho within floating-point tolerance and the identity error is < 1e-9 for the stated advantage form, AND top-k or IGW achieves >= 1.5x uniform's rho at every scale with 95% bootstrap CI excluding 1.0. Report scales where it fails.

## Estimated cost

1-2 h agent time, CPU only, the Anarres data is small. Marginal cost $0 (subscription). Quota share small [U].

## Assigned account

Picker output at 09:40 AM PT Dec 14 (snapshot as of 07:25 AM PT): USE personal-codex (codexd, weekly 99% left, reserve 20%); fallbacks in order: personal-google-agy (agy), vals-claude (clauded-vals). Gated: personal-claude (weekly 0% until Dec 14 11:00 PM PT), vals-codex 16%, stanford-codex 19%. Re-run the picker at launch; the real pick is whatever it prints then.

Record the actual pick (account id, CLI, picker reading) in `logs/launch.md` when launched.

## Exact prompt

[`prompt.md`](prompt.md) holds the exact prompt (paste verbatim into the chosen CLI). Launch from the Mac clone after running the picker:

```bash
cd ~/potential-based-guarantees-for-ai && mkdir -p experiments/01_rl_rho_identity_and_sampler_replay_on_anarres_prerl_start_14Dec2026/logs
# personal-codex -> codexd
nohup codexd exec "$(cat experiments/01_rl_rho_identity_and_sampler_replay_on_anarres_prerl_start_14Dec2026/prompt.md)" > experiments/01_rl_rho_identity_and_sampler_replay_on_anarres_prerl_start_14Dec2026/logs/agent_run.log 2>&1 &
# personal-google-agy -> agy
nohup agy --dangerously-skip-permissions -p "$(cat experiments/01_rl_rho_identity_and_sampler_replay_on_anarres_prerl_start_14Dec2026/prompt.md)" > experiments/01_rl_rho_identity_and_sampler_replay_on_anarres_prerl_start_14Dec2026/logs/agent_run.log 2>&1 &
# personal-claude or vals-claude -> clauded / clauded-vals
nohup clauded -p "$(cat experiments/01_rl_rho_identity_and_sampler_replay_on_anarres_prerl_start_14Dec2026/prompt.md)" > experiments/01_rl_rho_identity_and_sampler_replay_on_anarres_prerl_start_14Dec2026/logs/agent_run.log 2>&1 &
```

## Logs and results

Empty until launched: `logs/`, `results.md`.
