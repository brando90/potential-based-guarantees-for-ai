# Experiment 08: Sequential ranking replay on saved VeriBench per-task matrices

**Status: COMPLETED — `NOT_SUPPORTED` on primary VB255 proof-pass (resolution-limited; `1.48x–1.55x` vs `2x` target; `17.5x–21.1x` on wide-gap control; `0/416` Cover violations; `6/6` pytest passed)** (completed 14 Dec 2026, `$0.00` API spend; see [`results.md`](results.md)).

**Project:** VeriBench. **Memo:** veribench memo §4.2, §4.3, §5.2 and Experiment 1 (task text below is self-contained).

**Anarres tie-in:** Environment utility for VeriBench (Anarres mathematics/veribench study) is the downstream consumer.

## Hypothesis

Betting confidence-sequence / cost-aware successive-halving evaluation certifies the top-1 agent at delta=0.05 using at least 2x fewer tasks and dollars than the full fixed run, with empirical miss rate <= 0.05 over 10,000 random task orderings.

## Data

Public VeriBench per-task pass matrices (896 tasks x {Claude Code, Codex, GPT-6 Astra, Fable} where available) in ~/veribench, ~/veribench-inf, ~/veribench-deps. Do NOT read or commit anything from veribench-6857-private-receipts or vb-priv-bmg (Vals IP). Flag missing blocks; never impute. If SNAP-hosted data are unreachable, use what is on this machine and say so.

## Success criterion

Adopt sequential evaluation (SUPPORTED) if cost falls >= 2x at miss rate <= delta; otherwise report the resolution limit (minimum resolvable gap) as the result.

## Estimated cost

1-2 h agent time, CPU only. Marginal cost $0. Quota share small to moderate [U].

## Assigned account

Picker output at 09:40 AM PT Dec 14 (snapshot as of 07:25 AM PT): USE personal-codex (codexd, weekly 99% left, reserve 20%); fallbacks in order: personal-google-agy (agy), vals-claude (clauded-vals). Gated: personal-claude (weekly 0% until Dec 14 11:00 PM PT), vals-codex 16%, stanford-codex 19%. Re-run the picker at launch; the real pick is whatever it prints then.

Record the actual pick (account id, CLI, picker reading) in `logs/launch.md` when launched.

## Exact prompt

[`prompt.md`](prompt.md) holds the exact prompt (paste verbatim into the chosen CLI). Launch from the Mac clone after running the picker:

```bash
cd ~/potential-based-guarantees-for-ai && mkdir -p experiments/08_vb_sequential_ranking_replay_start_14Dec2026/logs
# personal-codex -> codexd
nohup codexd exec "$(cat experiments/08_vb_sequential_ranking_replay_start_14Dec2026/prompt.md)" > experiments/08_vb_sequential_ranking_replay_start_14Dec2026/logs/agent_run.log 2>&1 &
# personal-google-agy -> agy
nohup agy --dangerously-skip-permissions -p "$(cat experiments/08_vb_sequential_ranking_replay_start_14Dec2026/prompt.md)" > experiments/08_vb_sequential_ranking_replay_start_14Dec2026/logs/agent_run.log 2>&1 &
# personal-claude or vals-claude -> clauded / clauded-vals
nohup clauded -p "$(cat experiments/08_vb_sequential_ranking_replay_start_14Dec2026/prompt.md)" > experiments/08_vb_sequential_ranking_replay_start_14Dec2026/logs/agent_run.log 2>&1 &
```

## Logs and results

Empty until launched: `logs/`, `results.md`.
