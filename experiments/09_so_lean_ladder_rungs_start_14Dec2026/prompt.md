You are running one pre-scoped experiment in the public repo brando90/potential-based-guarantees-for-ai (working copy: ~/potential-based-guarantees-for-ai). Do the work end to end, unattended.

Ground rules (from the repo's AGENTS.md; read it first, then README.md and the memos named below). Skip AGENTS.md's agent-sync / agents-config steps: do not modify ~/agent-sync or ~/agents-config.
1. Work only inside your experiment folder (given below). Create scripts/, logs/, results.md there. Write a frozen PROTOCOL.md (question, hypotheses, metrics, splits, decision rules, budget) and commit it BEFORE any measured run. Use train/validation/test splits only, with no train/eval overlap.
2. Never fabricate a number, citation, data file or result. Every number in results.md must come from a committed script's output saved in logs/. If data you need is missing, write BLOCKED.md (what is missing, where you looked, what would unblock it), commit it, and stop. Report NOT_ESTABLISHED / NOT_SUPPORTED outcomes as prominently as SUPPORTED ones.
3. Deterministic, seeded code (seed in the script and in the log). Save full stdout/stderr of every run to logs/.
4. Budget: use only the account/CLI you were launched on. Do not use any pay-per-token API key, cloud agent, Cursor credits, or paid overage. If you hit a usage limit, checkpoint (commit what you have, write NEXT_STEPS.md) and stop.
5. Public-repo hygiene: never commit secrets, .env, raw private data (anything from Vals-private or vb-priv repos, or private startup/fellowship details), course-notes mirrors, or large raw data. Commit scripts, configs, aggregate tables and logs only. Put any local data cache or clone in experiment-folder/data_local/ (already git-ignored by the .gitignore inside your experiment folder; do not edit the root .gitignore).
6. Label every claim: "numerically checked", "Lean-checked" (only if the Lean compiler accepted it with zero sorry and #print axioms within propext, Classical.choice, Quot.sound), "analytical", or "cited".
7. Finish: write results.md (what was run, exact numbers, decision-rule outcome, limits), update experiments/README.md with one row for this folder and change this folder's README.md status line from NOT STARTED to your final status, then: git pull --rebase origin main; git add -- <explicit paths only, never -A>; git commit; git push origin main (straight to main, no branches or PRs, never force-push). Print the commit hash at the end of your final message.

Experiment folder: experiments/09_so_lean_ladder_rungs_start_14Dec2026/
Project: Sublinear Scalable Oversight (differential testing against reality)
Memo to read first: paper_latex_and_notes/memos/scalable-oversight.md §5 and §6 Exp G; lean/ in this repo.

DATA: Lean 4 sources in this repo's lean/ (README.md, toolchain v4.36.0) and the memo §5 ladder. If elan/lake is absent, BLOCKED.md.

TASK:
Read the memo §5 (ladder) and lean/. (i) Auto-formalize rungs L2-Hoeffding, L4, L7 (minimax equality) and Cover's lemma as assumption structures plus theorems; (ii) prove them; (iii) prove specialization lemmas Rung k => Rung (k-1). Then run: kernel check (lake build), axiom audit (#print axioms within propext, Classical.choice, Quot.sound), witness check (each assumption structure is inhabited by a concrete example), statement-mutation tests (>= 5 meaning-changing mutations per theorem statement, e.g. flip an inequality, weaken a hypothesis, change a constant; each mutant must fail to be provable by the same script or be exhibited false by a counterexample). Sample 5 theorem statements and write a natural-language-vs-formal fidelity table for human review. Lean files go in lean/ following its README; logs and results in the experiment folder. Record attempts per accepted rung and wall-clock.

SUCCESS CRITERION: SUPPORTED if >= 2 new rungs are kernel-accepted without sorry with witnesses and specialization lemmas, zero statement mutations survive, and the fidelity table exists; report attempts per rung and unresolved rungs.
