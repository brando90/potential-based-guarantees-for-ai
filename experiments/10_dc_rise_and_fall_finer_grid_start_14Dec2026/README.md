# Experiment 10: Finer time grid for the alignment rise-and-fall (Difficulty Confound)

**Status: COMPLETE — `NOT_SUPPORTED` (`2/4` pre-registered gates passed: `(a)` PASS, `(b)` PASS, `(c)` FAIL at $w \ge 128$, `(d)` FAIL at $w \ge 128$; all 5 widths `{32, 64, 128, 256, 384}` × 8 fresh seeds completed in `315.32 s` on 8-worker CPU; `6/6` pytest passed; see [`results.md`](results.md)).**

**Project:** The Difficulty Confound. **Memo:** difficulty-confound memo §4.1, §4.2, §10 E1 (task text below is self-contained) and github.com/brando90/the-difficulty-confound.

## Hypothesis

With test loss and accuracy logged every 100 updates up to 6,000, the alignment half-contrast A(t) has an interior peak for widths >= 64, the peak time decreases with width, on the bits scale the lead stays positive but peaks earlier, and the crossover exposure q*(t) is within +-0.05 of 0.5 at the peak and drifts above 0.5 late for the largest width.

## Data

Code and data in ~/the-difficulty-confound (Exp 06 design). The Mac has Apple MPS (torch 2.7.0, 10 cores). If runs need CUDA/Sherlock/SNAP, do a CPU/MPS pilot, write the exact launch commands to NEXT_STEPS.md and stop.

## Success criterion

Falsifies the capacity-decoupling story if the peak time does not move with width or the bits-scale curve is monotone. SUPPORTED only if gates (a)-(d) hold; report each gate separately.

## Estimated cost

2-6 h wall-clock, mostly compute on the Mac (MPS/CPU); agent supervision light. Marginal cost $0. Check Mac battery/thermal.

## Assigned account

Picker output at 09:40 AM PT Dec 14 (snapshot as of 07:25 AM PT): USE personal-codex (codexd, weekly 99% left, reserve 20%); fallbacks in order: personal-google-agy (agy), vals-claude (clauded-vals). Gated: personal-claude (weekly 0% until Dec 14 11:00 PM PT), vals-codex 16%, stanford-codex 19%. Re-run the picker at launch; the real pick is whatever it prints then.

Record the actual pick (account id, CLI, picker reading) in `logs/launch.md` when launched.

## Exact prompt

[`prompt.md`](prompt.md) holds the exact prompt (paste verbatim into the chosen CLI). Launch from the Mac clone after running the picker:

```bash
cd ~/potential-based-guarantees-for-ai && mkdir -p experiments/10_dc_rise_and_fall_finer_grid_start_14Dec2026/logs
# personal-codex -> codexd
nohup codexd exec "$(cat experiments/10_dc_rise_and_fall_finer_grid_start_14Dec2026/prompt.md)" > experiments/10_dc_rise_and_fall_finer_grid_start_14Dec2026/logs/agent_run.log 2>&1 &
# personal-google-agy -> agy
nohup agy --dangerously-skip-permissions -p "$(cat experiments/10_dc_rise_and_fall_finer_grid_start_14Dec2026/prompt.md)" > experiments/10_dc_rise_and_fall_finer_grid_start_14Dec2026/logs/agent_run.log 2>&1 &
# personal-claude or vals-claude -> clauded / clauded-vals
nohup clauded -p "$(cat experiments/10_dc_rise_and_fall_finer_grid_start_14Dec2026/prompt.md)" > experiments/10_dc_rise_and_fall_finer_grid_start_14Dec2026/logs/agent_run.log 2>&1 &
```

## Logs and results

Empty until launched: `logs/`, `results.md`.
