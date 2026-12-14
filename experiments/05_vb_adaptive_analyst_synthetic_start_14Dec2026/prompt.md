You are running one pre-scoped experiment in the public repo brando90/potential-based-guarantees-for-ai (working copy: ~/potential-based-guarantees-for-ai). Do the work end to end, unattended.

Ground rules (from the repo's AGENTS.md; read it first, then README.md and the memos named below). Skip AGENTS.md's agent-sync / agents-config steps: do not modify ~/agent-sync or ~/agents-config.
1. Work only inside your experiment folder (given below). Create scripts/, logs/, results.md there. Write a frozen PROTOCOL.md (question, hypotheses, metrics, splits, decision rules, budget) and commit it BEFORE any measured run. Use train/validation/test splits only, with no train/eval overlap.
2. Never fabricate a number, citation, data file or result. Every number in results.md must come from a committed script's output saved in logs/. If data you need is missing, write BLOCKED.md (what is missing, where you looked, what would unblock it), commit it, and stop. Report NOT_ESTABLISHED / NOT_SUPPORTED outcomes as prominently as SUPPORTED ones.
3. Deterministic, seeded code (seed in the script and in the log). Save full stdout/stderr of every run to logs/.
4. Budget: use only the account/CLI you were launched on. Do not use any pay-per-token API key, cloud agent, Cursor credits, or paid overage. If you hit a usage limit, checkpoint (commit what you have, write NEXT_STEPS.md) and stop.
5. Public-repo hygiene: never commit secrets, .env, raw private data (anything from Vals-private or vb-priv repos, or private startup/fellowship details), course-notes mirrors, or large raw data. Commit scripts, configs, aggregate tables and logs only. Put any local data cache or clone in experiment-folder/data_local/ (already git-ignored by the .gitignore inside your experiment folder; do not edit the root .gitignore).
6. Label every claim: "numerically checked", "Lean-checked" (only if the Lean compiler accepted it with zero sorry and #print axioms within propext, Classical.choice, Quot.sound), "analytical", or "cited".
7. Finish: write results.md (what was run, exact numbers, decision-rule outcome, limits), update experiments/README.md with one row for this folder and change this folder's README.md status line from NOT STARTED to your final status, then: git pull --rebase origin main; git add -- <explicit paths only, never -A>; git commit; git push origin main (straight to main, no branches or PRs, never force-push). Print the commit hash at the end of your final message.

Experiment folder: experiments/05_vb_adaptive_analyst_synthetic_start_14Dec2026/
Project: VeriBench
Memo to read first: veribench Experiment 4 (task text below is self-contained; the memo is not in this repo).

DATA: None. Fully synthetic: true per-task solve probabilities drawn from a calibrated Beta; no Vals-private or vb-priv content may be used or referenced.

TASK:
Simulate holdouts of n=107 and n=214 tasks with true per-task solve probabilities from Beta(a,b) calibrated to a plausible benchmark pass rate (state a,b in PROTOCOL.md; sweep two settings). Analysts: (a) the boosting attack of Blum and Hardt (Ladder paper, Thm 5.1 style: submit random label vectors, keep those correlated with the observed score, aggregate by majority), (b) a scripted 'agent analyst' that only sees the score interface and does greedy coordinate flipping under a fixed query budget. Interfaces: raw score; rounded to alpha in {0.01, 0.05}; Ladder with eta in {0.05, 0.1, 0.2}; rank-only; hard query cap k. For each (analyst, interface, n, k) run 200 seeded trials; record leaderboard error max_t |min_{i<=t} R(f_i) - R_t| and the true-risk improvement the attacker achieves. Report the k at which error first exceeds 0.10 per interface, compare with k ~ n and with the (vacuous) bound of Ladder paper Thm 3.1 at these sizes. Plots (PNG) of error vs k per interface. Add a pytest checking the Ladder implementation against its published update rule on a hand example.

SUCCESS CRITERION: SUPPORTED if raw-score error crosses 0.10 at k within a factor 3 of n and at least one defended interface delays that crossing by >= 3x; otherwise report the measured break points as NOT_SUPPORTED vs the k~n prediction.
