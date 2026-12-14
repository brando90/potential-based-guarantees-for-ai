# Experiment 03: Cover individual-sequence forecaster for usable-signal streams, with a Lean certificate

**Status: SUPPORTED (12-14-2026).** [Results](results.md) · [Frozen protocol](PROTOCOL.md) · [Lean proof](lean/Signal.lean)

**Numerically checked.** Both expected mistake rates matched their bounds on every order. Both bounds were below ½ in every cell. Sampled predictions can exceed their expected loss.

**Lean-checked.** The [pinned build](logs/lean.txt) verifies both fair means, the prediction identities and the bound relative to the better constant prediction. The guarantee concerns full-information prediction of logged bits. It does not certify a bandit sampler or downstream utility.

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

The [test log](logs/tests.txt), [replay](logs/replay.txt), [aggregate tables](logs/summary.txt) and [axiom audit](logs/audit.txt) record the completed run. The launch instructions above are historical.

### Reproduction

Use this directory in a Git checkout with Python 3.11, pytest, Git and the pinned Lean toolchain. The replay otherwise uses the Python standard library. From a fresh experiment directory, obtain the public input at the recorded revision. Skip acquisition if the pinned shallow clone already exists.

```sh
set -eu
pin=67e10457d40edca9efaaf5673f31fb3a83523ce0
mkdir -p data_local logs
git clone --depth 1 https://github.com/anarres-organization/anarres.git data_local/anarres >logs/clone.txt 2>&1
if [ "$(git -C data_local/anarres rev-parse HEAD)" != "$pin" ]; then
    git -C data_local/anarres fetch --depth 1 origin "$pin" >>logs/clone.txt 2>&1
    git -C data_local/anarres checkout --detach "$pin" >>logs/clone.txt 2>&1
fi
```

Run the following from this directory to regenerate the receipts. The replay also writes [per-cell](logs/cells.csv) and [pooled](logs/totals.csv) aggregates. The audit uses the protocol's Git history. Build times can vary.

```sh
set -eu
sh scripts/check.sh >logs/tests.txt 2>&1
python3 -u scripts/replay.py >logs/replay.txt 2>&1
python3 scripts/summarize.py >logs/summary.txt 2>&1
sh scripts/build.sh >logs/lean.txt 2>&1
python3 scripts/audit.py >logs/audit.txt 2>&1
```

The local [Lake configuration](lean/lakefile.toml) reads the shared Lean source and builds the extension inside this experiment. From here, `(cd lean && lake build)` builds just the proof and its dependencies.
