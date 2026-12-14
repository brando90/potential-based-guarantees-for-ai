# Experiment 03: Cover individual-sequence forecaster for usable-signal streams, with a Lean certificate

**Status: RUNNING since 2026-12-14 09:44 PST** on personal-codex (codexd), picked by round-robin; log in logs/agent_run.log.

**Project:** RL env scaling startup / Anarres mathematics program. **Memo:** paper_latex_and_notes/memos/rl-env-scaling.md §3.7 and §5 E7; lean/ in this repo.

**Anarres tie-in:** Mathematics (policy-relative learning signal) and the 'measure experience under the target policy' step.

## Hypothesis

For binary streams y_t = 'group t carries admitted learning signal' built from the Anarres per-prompt measurements, Cover's equalizer forecaster never exceeds its guarantee phi(y) on any stream order, including adversarially permuted ones, and for some environments the guarantee is non-vacuous (phi < 1/2). E[phi] >= 1/2 can be Lean-certified at the stream lengths used.

## Data

Public Anarres release (shallow-clone into data_local/anarres): experiments/mathematics/environment-utility/data/prerl_measurements. One binary stream per (scale, quadrant) in the released prompt order, plus 1,000 random and adversarial permutations. Existing Lean in this repo's lean/ (Lean 4 v4.36.0, see lean/README.md).

## Success criterion

SUPPORTED if zero guarantee violations on all streams and orders (up to stated Monte-Carlo error) and at least one scale/quadrant has phi(y) < 1/2 with the mistake rate <= phi(y). Lean part counts only if it compiles with zero sorry and axioms within propext, Classical.choice, Quot.sound; otherwise say 'numerically checked, Lean pending'.

## Estimated cost

1.5-3 h agent time; CPU plus Lean build (minutes). Marginal cost $0. Quota share moderate [U], higher if Lean proof search iterates.

## Assigned account

Picker output at 09:40 AM PT Dec 14 (snapshot as of 07:25 AM PT): USE personal-codex (codexd, weekly 99% left, reserve 20%); fallbacks in order: personal-google-agy (agy), vals-claude (clauded-vals). Gated: personal-claude (weekly 0% until Dec 14 11:00 PM PT), vals-codex 16%, stanford-codex 19%. Re-run the picker at launch; the real pick is whatever it prints then.

Record the actual pick (account id, CLI, picker reading) in `logs/launch.md` when launched.

## Exact prompt

[`prompt.md`](prompt.md) holds the exact prompt (paste verbatim into the chosen CLI). Launch from the Mac clone after running the picker:

```bash
cd ~/potential-based-guarantees-for-ai && mkdir -p experiments/03_rl_cover_forecaster_on_signal_streams_with_lean_start_14Dec2026/logs
# personal-codex -> codexd
nohup codexd exec "$(cat experiments/03_rl_cover_forecaster_on_signal_streams_with_lean_start_14Dec2026/prompt.md)" > experiments/03_rl_cover_forecaster_on_signal_streams_with_lean_start_14Dec2026/logs/agent_run.log 2>&1 &
# personal-google-agy -> agy
nohup agy --dangerously-skip-permissions -p "$(cat experiments/03_rl_cover_forecaster_on_signal_streams_with_lean_start_14Dec2026/prompt.md)" > experiments/03_rl_cover_forecaster_on_signal_streams_with_lean_start_14Dec2026/logs/agent_run.log 2>&1 &
# personal-claude or vals-claude -> clauded / clauded-vals
nohup clauded -p "$(cat experiments/03_rl_cover_forecaster_on_signal_streams_with_lean_start_14Dec2026/prompt.md)" > experiments/03_rl_cover_forecaster_on_signal_streams_with_lean_start_14Dec2026/logs/agent_run.log 2>&1 &
```

## Logs and results

Empty until launched: `logs/`, `results.md`.
