# Experiment 06: Anytime-valid betting audit vs fixed-q audits on frozen fleet data

**Status: COMPLETED — `NOT_SUPPORTED` (primary `eps_tol = 0.05`, `delta = 0.05`)** (completed 14 Dec 2026; Step A Exp 02 regression exact match; `7/7` pytest PASS; betting CS passes anytime Type-I `<= 0.0352` and time-uniform CS coverage `>= 0.9604` on WR & ideal WoR, fails `E[q] <= 45.5` speed gate by information-theoretic lower bound `52`/`173.5`, exposes noisy-judge WoR finite-population gap on TTJ28, and passes both gates at secondary `eps_tol = 0.30`). See [`results.md`](results.md).

**Project:** Sublinear Scalable Oversight. **Memo:** paper_latex_and_notes/memos/scalable-oversight.md §2.2 and §6 Exp A.

## Hypothesis

A betting-test / confidence-sequence auditor keeps type-I error <= 0.05 under continuous monitoring and needs at least 2x fewer queries than the fixed-q one-strike audit on clean fleets, within <= 4 batches.

## Data

Frozen audit data from earlier work (TTJ28 and VB200 bootstrap fleets): look in ~/sublinear-scalable-oversight, ~/cert-judge, ~/veribench and their experiments/ folders. If frozen per-item outcomes cannot be found, BLOCKED.md. Do not commit raw private data.

## Success criterion

SUPPORTED if the betting test has type-I <= 0.05 (up to Monte Carlo error) under continuous monitoring AND expected queries on clean fleets are >= 2x lower than fixed q=91 with <= 4 batches. Report each failing arm.

## Estimated cost

1-2 h agent time, CPU only. Marginal cost $0. Quota share small to moderate [U].

## Assigned account

Picker output at 09:40 AM PT Dec 14 (snapshot as of 07:25 AM PT): USE personal-codex (codexd, weekly 99% left, reserve 20%); fallbacks in order: personal-google-agy (agy), vals-claude (clauded-vals). Gated: personal-claude (weekly 0% until Dec 14 11:00 PM PT), vals-codex 16%, stanford-codex 19%. Re-run the picker at launch; the real pick is whatever it prints then.

Record the actual pick (account id, CLI, picker reading) in `logs/launch.md` when launched.

## Exact prompt

[`prompt.md`](prompt.md) holds the exact prompt (paste verbatim into the chosen CLI). Launch from the Mac clone after running the picker:

```bash
cd ~/potential-based-guarantees-for-ai && mkdir -p experiments/06_so_anytime_valid_audit_start_14Dec2026/logs
# personal-codex -> codexd
nohup codexd exec "$(cat experiments/06_so_anytime_valid_audit_start_14Dec2026/prompt.md)" > experiments/06_so_anytime_valid_audit_start_14Dec2026/logs/agent_run.log 2>&1 &
# personal-google-agy -> agy
nohup agy --dangerously-skip-permissions -p "$(cat experiments/06_so_anytime_valid_audit_start_14Dec2026/prompt.md)" > experiments/06_so_anytime_valid_audit_start_14Dec2026/logs/agent_run.log 2>&1 &
# personal-claude or vals-claude -> clauded / clauded-vals
nohup clauded -p "$(cat experiments/06_so_anytime_valid_audit_start_14Dec2026/prompt.md)" > experiments/06_so_anytime_valid_audit_start_14Dec2026/logs/agent_run.log 2>&1 &
```

## Logs and results

Empty until launched: `logs/`, `results.md`.
