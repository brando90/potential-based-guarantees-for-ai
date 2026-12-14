You are running one pre-scoped experiment in the public repo brando90/potential-based-guarantees-for-ai (working copy: ~/potential-based-guarantees-for-ai). Do the work end to end, unattended.

Ground rules (from the repo's AGENTS.md; read it first, then README.md and the memos named below). Skip AGENTS.md's agent-sync / agents-config steps: do not modify ~/agent-sync or ~/agents-config.
1. Work only inside your experiment folder (given below). Create scripts/, logs/, results.md there. Write a frozen PROTOCOL.md (question, hypotheses, metrics, splits, decision rules, budget) and commit it BEFORE any measured run. Use train/validation/test splits only, with no train/eval overlap.
2. Never fabricate a number, citation, data file or result. Every number in results.md must come from a committed script's output saved in logs/. If data you need is missing, write BLOCKED.md (what is missing, where you looked, what would unblock it), commit it, and stop. Report NOT_ESTABLISHED / NOT_SUPPORTED outcomes as prominently as SUPPORTED ones.
3. Deterministic, seeded code (seed in the script and in the log). Save full stdout/stderr of every run to logs/.
4. Budget: use only the account/CLI you were launched on. Do not use any pay-per-token API key, cloud agent, Cursor credits, or paid overage. If you hit a usage limit, checkpoint (commit what you have, write NEXT_STEPS.md) and stop.
5. Public-repo hygiene: never commit secrets, .env, raw private data (anything from Vals-private or vb-priv repos, or private startup/fellowship details), course-notes mirrors, or large raw data. Commit scripts, configs, aggregate tables and logs only. Put any local data cache or clone in experiment-folder/data_local/ (already git-ignored by the .gitignore inside your experiment folder; do not edit the root .gitignore).
6. Label every claim: "numerically checked", "Lean-checked" (only if the Lean compiler accepted it with zero sorry and #print axioms within propext, Classical.choice, Quot.sound), "analytical", or "cited".
7. Finish: write results.md (what was run, exact numbers, decision-rule outcome, limits), update experiments/README.md with one row for this folder and change this folder's README.md status line from NOT STARTED to your final status, then: git pull --rebase origin main; git add -- <explicit paths only, never -A>; git commit; git push origin main (straight to main, no branches or PRs, never force-push). Print the commit hash at the end of your final message.

Experiment folder: experiments/07_moj_regret_and_ambiguity_start_14Dec2026/
Project: Mixture of Judges
Memo to read first: paper_latex_and_notes/memos/mixture-of-judges.md §6 E1 and E2.

DATA: Cached judge forecasts: R_v1 (75x29 from cert-judge Exp 44), TTJ Exps 27/28/38, Putnam 500 strategies x 13 x 4 judges x 5 runs, Cert-Judge Exp 97 pool, Exp 06 panel. Look in ~/cert-judge, ~/putnam-axiom, ~/Putnam2024-Evals, ~/the-difficulty-confound. R_v1's test split was seen in earlier work: label results there diagnostic only.

TASK:
E1: run exponential weights (eta in {1/2, sqrt(8 ln N / T)}) and the uniform pool on (a) the Exp 06 panel, (b) Putnam per-judge forecasts over strategies, (c) the Cert-Judge Exp 97 pool, in random order and adversarial order (sort by difficulty / task file). Metrics: cumulative regret vs 2 ln N; T_eps = first T with per-item regret <= eps; online-to-batch pooled weights' held-out RPS vs best single judge and vs best convex mixture in hindsight. E2: for every subset/weighting of judges compute spread S = sum_i w_i L(i) - min_i L(i) and diversity D from forecasts alone (ambiguity decomposition), test whether D-S predicts realized mixing gain over thousands of subsets (Spearman, calibration of the mix/don't-mix decision), and how many labels are needed to estimate S to +-0.002. Problem-clustered bootstrap, Holm correction, SESOI declared first.

SUCCESS CRITERION: E1 SUPPORTED if regret < 2 ln N on all panels and per-item gap at T<=250 >= 1e-2. E2 SUPPORTED if Spearman(D-S, realized gain) >= 0.7 with CI excluding 0.3 and the sign rule's accuracy >= 80%. Report failures.
