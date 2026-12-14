# Experiment 09: Model-proposed, Lean-verified rungs of the assumption ladder

**Status: COMPLETED — SUPPORTED** (14 Dec 2026; 6 assumption structures, 28/28 declarations kernel-verified in pure core Lean 4.36.0 with zero Mathlib, 30/30 statement mutants killed, 5/5 pytest passed; see [`results.md`](results.md)).

**Project:** Sublinear Scalable Oversight (differential testing against reality). **Memo:** paper_latex_and_notes/memos/scalable-oversight.md §5 and §6 Exp G; lean/ in this repo.

## Hypothesis

A frontier Lean-capable model can auto-formalize and kernel-check at least two new rungs of the idealized-to-realistic assumption ladder (Hoeffding audit, L7 minimax equality, Cover's lemma as an assumption structure) plus specialization lemmas Rung k => Rung k-1, with zero surviving statement mutations.

## Data

Lean 4 sources in this repo's lean/ (README.md, toolchain v4.36.0) and the memo §5 ladder. If elan/lake is absent, BLOCKED.md.

## Success criterion

SUPPORTED if >= 2 new rungs are kernel-accepted without sorry with witnesses and specialization lemmas, zero statement mutations survive, and the fidelity table exists; report attempts per rung and unresolved rungs.

## Estimated cost

2-4 h agent time, the heaviest here; CPU lake builds. Marginal cost $0 but the largest quota share [U] (many proof iterations).

## Assigned account

Picker output at 09:40 AM PT Dec 14 (snapshot as of 07:25 AM PT): USE personal-codex (codexd, weekly 99% left, reserve 20%); fallbacks in order: personal-google-agy (agy), vals-claude (clauded-vals). Gated: personal-claude (weekly 0% until Dec 14 11:00 PM PT), vals-codex 16%, stanford-codex 19%. Re-run the picker at launch; the real pick is whatever it prints then. Prefer a Claude lane when available (Personal Claude resets Dec 14 11:00 PM PT).

Record the actual pick (account id, CLI, picker reading) in `logs/launch.md` when launched.

## Exact prompt

[`prompt.md`](prompt.md) holds the exact prompt (paste verbatim into the chosen CLI). Launch from the Mac clone after running the picker:

```bash
cd ~/potential-based-guarantees-for-ai && mkdir -p experiments/09_so_lean_ladder_rungs_start_14Dec2026/logs
# personal-codex -> codexd
nohup codexd exec "$(cat experiments/09_so_lean_ladder_rungs_start_14Dec2026/prompt.md)" > experiments/09_so_lean_ladder_rungs_start_14Dec2026/logs/agent_run.log 2>&1 &
# personal-google-agy -> agy
nohup agy --dangerously-skip-permissions -p "$(cat experiments/09_so_lean_ladder_rungs_start_14Dec2026/prompt.md)" > experiments/09_so_lean_ladder_rungs_start_14Dec2026/logs/agent_run.log 2>&1 &
# personal-claude or vals-claude -> clauded / clauded-vals
nohup clauded -p "$(cat experiments/09_so_lean_ladder_rungs_start_14Dec2026/prompt.md)" > experiments/09_so_lean_ladder_rungs_start_14Dec2026/logs/agent_run.log 2>&1 &
```

## Logs and results

Empty until launched: `logs/`, `results.md`.
