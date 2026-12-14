# Experiment 05: Adaptive-analyst attack and defense at private-split sizes (synthetic)

**Status: NOT STARTED, waiting on round-robin** (planned 14 Dec 2026; no agent launched; no results exist).

**Project:** VeriBench. **Memo:** veribench Experiment 4 (task text below is self-contained; the memo is not in this repo).

## Hypothesis

With a private holdout of n=107 or 214 tasks, an adaptive analyst (boosting attack) pushes leaderboard error above 0.10 after k of order n queries against the raw-score interface; rounded scores and the Ladder mechanism extend the safe k; the measured break point sits far from the vacuous Thm 3.1 bound and near the k~n prediction.

## Data

None. Fully synthetic: true per-task solve probabilities drawn from a calibrated Beta; no Vals-private or vb-priv content may be used or referenced.

## Success criterion

SUPPORTED if raw-score error crosses 0.10 at k within a factor 3 of n and at least one defended interface delays that crossing by >= 3x; otherwise report the measured break points as NOT_SUPPORTED vs the k~n prediction.

## Estimated cost

30-60 min agent time, CPU only (minutes of compute). Marginal cost $0. Quota share small [U].

## Assigned account

Picker output at 09:40 AM PT Dec 14 (snapshot as of 07:25 AM PT): USE personal-codex (codexd, weekly 99% left, reserve 20%); fallbacks in order: personal-google-agy (agy), vals-claude (clauded-vals). Gated: personal-claude (weekly 0% until Dec 14 11:00 PM PT), vals-codex 16%, stanford-codex 19%. Re-run the picker at launch; the real pick is whatever it prints then.

Record the actual pick (account id, CLI, picker reading) in `logs/launch.md` when launched.

## Exact prompt

[`prompt.md`](prompt.md) holds the exact prompt (paste verbatim into the chosen CLI). Launch from the Mac clone after running the picker:

```bash
cd ~/potential-based-guarantees-for-ai && mkdir -p experiments/05_vb_adaptive_analyst_synthetic_start_14Dec2026/logs
# personal-codex -> codexd
nohup codexd exec "$(cat experiments/05_vb_adaptive_analyst_synthetic_start_14Dec2026/prompt.md)" > experiments/05_vb_adaptive_analyst_synthetic_start_14Dec2026/logs/agent_run.log 2>&1 &
# personal-google-agy -> agy
nohup agy --dangerously-skip-permissions -p "$(cat experiments/05_vb_adaptive_analyst_synthetic_start_14Dec2026/prompt.md)" > experiments/05_vb_adaptive_analyst_synthetic_start_14Dec2026/logs/agent_run.log 2>&1 &
# personal-claude or vals-claude -> clauded / clauded-vals
nohup clauded -p "$(cat experiments/05_vb_adaptive_analyst_synthetic_start_14Dec2026/prompt.md)" > experiments/05_vb_adaptive_analyst_synthetic_start_14Dec2026/logs/agent_run.log 2>&1 &
```

## Logs and results

Empty until launched: `logs/`, `results.md`.
