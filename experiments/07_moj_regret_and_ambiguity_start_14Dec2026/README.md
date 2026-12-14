# Experiment 07: Judges as experts: regret curves vs 2 ln N, and label-free ambiguity audit of mixing gain

**Status: COMPLETE (14 Dec 2026)** — E1 PARTIALLY SUPPORTED (`Reg < 2 ln N` 6/6; theoretical `2 ln N / T >= 1e-2` 6/6; observed per-item regret `>= 1e-2` 1/6); E2 CONDITIONALLY SUPPORTED (identity exact `< 1e-15`; `m=25` sign-rule `98.7–99.0%` on heterogeneous pools `CJ84`/`CJ96`, `63.2%` on tight frontier pool `CJ86`); 9/9 `pytest` passed. See [results.md](results.md).

**Project:** Mixture of Judges. **Memo:** paper_latex_and_notes/memos/mixture-of-judges.md §6 E1 and E2.

## Hypothesis

(E1) Exponential-weights regret on the real judge panels is far below 2 ln N but the per-item gap at T<=250 is >= 1e-2. (E2) The label-free diversity minus spread D-S predicts realized mixing gain across thousands of judge subsets and gives a usable 'do not mix unless D>S' rule.

## Data

Cached judge forecasts: R_v1 (75x29 from cert-judge Exp 44), TTJ Exps 27/28/38, Putnam 500 strategies x 13 x 4 judges x 5 runs, Cert-Judge Exp 97 pool, Exp 06 panel. Look in ~/cert-judge, ~/putnam-axiom, ~/Putnam2024-Evals, ~/the-difficulty-confound. R_v1's test split was seen in earlier work: label results there diagnostic only.

## Success criterion

E1 SUPPORTED if regret < 2 ln N on all panels and per-item gap at T<=250 >= 1e-2. E2 SUPPORTED if Spearman(D-S, realized gain) >= 0.7 with CI excluding 0.3 and the sign rule's accuracy >= 80%. Report failures.

## Estimated cost

1-2 h agent time, CPU only. Marginal cost $0. Quota share small [U].

## Assigned account

Picker output at 09:40 AM PT Dec 14 (snapshot as of 07:25 AM PT): USE personal-codex (codexd, weekly 99% left, reserve 20%); fallbacks in order: personal-google-agy (agy), vals-claude (clauded-vals). Gated: personal-claude (weekly 0% until Dec 14 11:00 PM PT), vals-codex 16%, stanford-codex 19%. Re-run the picker at launch; the real pick is whatever it prints then.

Record the actual pick (account id, CLI, picker reading) in `logs/launch.md` when launched.

## Exact prompt

[`prompt.md`](prompt.md) holds the exact prompt (paste verbatim into the chosen CLI). Launch from the Mac clone after running the picker:

```bash
cd ~/potential-based-guarantees-for-ai && mkdir -p experiments/07_moj_regret_and_ambiguity_start_14Dec2026/logs
# personal-codex -> codexd
nohup codexd exec "$(cat experiments/07_moj_regret_and_ambiguity_start_14Dec2026/prompt.md)" > experiments/07_moj_regret_and_ambiguity_start_14Dec2026/logs/agent_run.log 2>&1 &
# personal-google-agy -> agy
nohup agy --dangerously-skip-permissions -p "$(cat experiments/07_moj_regret_and_ambiguity_start_14Dec2026/prompt.md)" > experiments/07_moj_regret_and_ambiguity_start_14Dec2026/logs/agent_run.log 2>&1 &
# personal-claude or vals-claude -> clauded / clauded-vals
nohup clauded -p "$(cat experiments/07_moj_regret_and_ambiguity_start_14Dec2026/prompt.md)" > experiments/07_moj_regret_and_ambiguity_start_14Dec2026/logs/agent_run.log 2>&1 &
```

## Logs and results

Empty until launched: `logs/`, `results.md`.
