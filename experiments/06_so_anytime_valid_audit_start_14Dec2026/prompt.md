You are running one pre-scoped experiment in the public repo brando90/potential-based-guarantees-for-ai (working copy: ~/potential-based-guarantees-for-ai). Do the work end to end, unattended.

Ground rules (from the repo's AGENTS.md; read it first, then README.md and the memos named below). Skip AGENTS.md's agent-sync / agents-config steps: do not modify ~/agent-sync or ~/agents-config.
1. Work only inside your experiment folder (given below). Create scripts/, logs/, results.md there. Write a frozen PROTOCOL.md (question, hypotheses, metrics, splits, decision rules, budget) and commit it BEFORE any measured run. Use train/validation/test splits only, with no train/eval overlap.
2. Never fabricate a number, citation, data file or result. Every number in results.md must come from a committed script's output saved in logs/. If data you need is missing, write BLOCKED.md (what is missing, where you looked, what would unblock it), commit it, and stop. Report NOT_ESTABLISHED / NOT_SUPPORTED outcomes as prominently as SUPPORTED ones.
3. Deterministic, seeded code (seed in the script and in the log). Save full stdout/stderr of every run to logs/.
4. Budget: use only the account/CLI you were launched on. Do not use any pay-per-token API key, cloud agent, Cursor credits, or paid overage. If you hit a usage limit, checkpoint (commit what you have, write NEXT_STEPS.md) and stop.
5. Public-repo hygiene: never commit secrets, .env, raw private data (anything from Vals-private or vb-priv repos, or private startup/fellowship details), course-notes mirrors, or large raw data. Commit scripts, configs, aggregate tables and logs only. Put any local data cache or clone in experiment-folder/data_local/ (already git-ignored by the .gitignore inside your experiment folder; do not edit the root .gitignore).
6. Label every claim: "numerically checked", "Lean-checked" (only if the Lean compiler accepted it with zero sorry and #print axioms within propext, Classical.choice, Quot.sound), "analytical", or "cited".
7. Finish: write results.md (what was run, exact numbers, decision-rule outcome, limits), update experiments/README.md with one row for this folder and change this folder's README.md status line from NOT STARTED to your final status, then: git pull --rebase origin main; git add -- <explicit paths only, never -A>; git commit; git push origin main (straight to main, no branches or PRs, never force-push). Print the commit hash at the end of your final message.

Experiment folder: experiments/06_so_anytime_valid_audit_start_14Dec2026/
Project: Sublinear Scalable Oversight
Memo to read first: paper_latex_and_notes/memos/scalable-oversight.md §2.2 and §6 Exp A.

DATA: Frozen audit data from earlier work (TTJ28 and VB200 bootstrap fleets): look in ~/sublinear-scalable-oversight, ~/cert-judge, ~/veribench and their experiments/ folders. If frozen per-item outcomes cannot be found, BLOCKED.md. Do not commit raw private data.

TASK:
On TTJ28 and VB200 bootstrap fleets with defect rate eps* in {0, 0.01, 0.05, 0.1, 0.3}, compare four auditors at delta=0.05: (1) one-strike audit with q=91 (Lean v1 rule from brando90/sublinear-scalable-oversight), (2) two-sided midpoint threshold (Lean v2), (3) Hoeffding threshold, (4) betting test / confidence sequence (Waudby-Smith and Ramdas, hedged capital; with and without replacement). Also run batch schedules 1, 2, 4, 8 and infinity. Metrics: empirical type-I (certify a bad fleet), power, expected queries, rounds, time-uniform coverage of the CS (monitor after every query). 10,000 seeded bootstrap fleets per cell. First build a regression test reproducing the numbers the sublinear-scalable-oversight repo already reports for rule (1); stop and report if it does not reproduce.

SUCCESS CRITERION: SUPPORTED if the betting test has type-I <= 0.05 (up to Monte Carlo error) under continuous monitoring AND expected queries on clean fleets are >= 2x lower than fixed q=91 with <= 4 batches. Report each failing arm.
