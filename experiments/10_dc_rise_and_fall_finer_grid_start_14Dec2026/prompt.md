You are running one pre-scoped experiment in the public repo brando90/potential-based-guarantees-for-ai (working copy: ~/potential-based-guarantees-for-ai). Do the work end to end, unattended.

Ground rules (from the repo's AGENTS.md; read it first, then README.md and the memos named below). Skip AGENTS.md's agent-sync / agents-config steps: do not modify ~/agent-sync or ~/agents-config.
1. Work only inside your experiment folder (given below). Create scripts/, logs/, results.md there. Write a frozen PROTOCOL.md (question, hypotheses, metrics, splits, decision rules, budget) and commit it BEFORE any measured run. Use train/validation/test splits only, with no train/eval overlap.
2. Never fabricate a number, citation, data file or result. Every number in results.md must come from a committed script's output saved in logs/. If data you need is missing, write BLOCKED.md (what is missing, where you looked, what would unblock it), commit it, and stop. Report NOT_ESTABLISHED / NOT_SUPPORTED outcomes as prominently as SUPPORTED ones.
3. Deterministic, seeded code (seed in the script and in the log). Save full stdout/stderr of every run to logs/.
4. Budget: use only the account/CLI you were launched on. Do not use any pay-per-token API key, cloud agent, Cursor credits, or paid overage. If you hit a usage limit, checkpoint (commit what you have, write NEXT_STEPS.md) and stop.
5. Public-repo hygiene: never commit secrets, .env, raw private data (anything from Vals-private or vb-priv repos, or private startup/fellowship details), course-notes mirrors, or large raw data. Commit scripts, configs, aggregate tables and logs only. Put any local data cache or clone in experiment-folder/data_local/ (already git-ignored by the .gitignore inside your experiment folder; do not edit the root .gitignore).
6. Label every claim: "numerically checked", "Lean-checked" (only if the Lean compiler accepted it with zero sorry and #print axioms within propext, Classical.choice, Quot.sound), "analytical", or "cited".
7. Finish: write results.md (what was run, exact numbers, decision-rule outcome, limits), update experiments/README.md with one row for this folder and change this folder's README.md status line from NOT STARTED to your final status, then: git pull --rebase origin main; git add -- <explicit paths only, never -A>; git commit; git push origin main (straight to main, no branches or PRs, never force-push). Print the commit hash at the end of your final message.

Experiment folder: experiments/10_dc_rise_and_fall_finer_grid_start_14Dec2026/
Project: The Difficulty Confound
Memo to read first: difficulty-confound memo §4.1, §4.2, §10 E1 (task text below is self-contained) and github.com/brando90/the-difficulty-confound.

DATA: Code and data in ~/the-difficulty-confound (Exp 06 design). The Mac has Apple MPS (torch 2.7.0, 10 cores). If runs need CUDA/Sherlock/SNAP, do a CPU/MPS pilot, write the exact launch commands to NEXT_STEPS.md and stop.

TASK:
Re-run the Exp 06 design (read the repo README) logging test loss and accuracy every 100 updates up to 6,000 updates, widths {32, 64, 128, 256, 384}, 8 fresh seeds. Gates, preregistered in PROTOCOL.md before running: (a) A(t) has an interior peak for widths >= 64; (b) peak time decreases with width (Spearman across widths); (c) on the bits scale the lead stays positive but peaks earlier; (d) q*(t) within +-0.05 of 0.5 at the peak and above 0.5 late for the largest width. First time one width-32 run and extrapolate; if the full grid exceeds 6 h here, run widths {32, 64, 128} with 8 seeds and flag the rest pending. Write only into this experiment folder; do not modify the-difficulty-confound repo.

SUCCESS CRITERION: Falsifies the capacity-decoupling story if the peak time does not move with width or the bits-scale curve is monotone. SUPPORTED only if gates (a)-(d) hold; report each gate separately.
