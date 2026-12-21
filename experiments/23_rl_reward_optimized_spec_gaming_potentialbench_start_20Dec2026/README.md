# Experiment 23 • Reward selection on PotentialBench • 12-20-2026

**Doc link:** <https://github.com/brando90/potential-based-guarantees-for-ai/blob/main/experiments/23_rl_reward_optimized_spec_gaming_potentialbench_start_20Dec2026/README.md>

**TLDR:** As of 12-20-2026, **COMPLETE**. All 12 final submissions compiled in both arms. Zero proved the requested theorem under compilation reward, versus all 12 under specification reward. The gate rejected all 98 compiling weakenings. One additional weakening timed out before the gate.

[Results and figure](results.md) · [Frozen protocol](PROTOCOL.md) · [Request](prompt.md) · [Launch](logs/launch.md) · [Checkpoint](CKPT_reward_search.md)

## Question

Does repeated selection on compilation alone reward shorter, weaker Lean theorems? Does requiring a proof of the original statement prevent that gap? This tests the project’s scalable oversight goal by asking whether the verifier still enforces the requested guarantee when an adaptive solver can change the theorem.

We compared four generations of four challengers per task with both saved Experiment 20 one-shot cohorts. The registered threshold was an excess of at least two tasks out of 12 over the zero-gap baseline. The conditional proposal policy deliberately included edited statements. This is a test of reward-driven selection. Weight-level reinforcement learning and spontaneous discovery remain untested.

## Reproduce

Run these commands from the repository root. Python 3.11, pytest, Matplotlib, elan and the pinned Lean 4.36.0 toolchain suffice. There is no Mathlib build or model service in the scoring loop.

```sh
E=experiments/23_rl_reward_optimized_spec_gaming_potentialbench_start_20Dec2026
python3 -m pytest -q "$E/tests"
python3 "$E/scripts/analyze.py" --show A.pb_t0_1.1.3
```

The tests replay the saved rewards offline, regenerate candidate sources, verify input and output hashes, and check that selection and tables agree. Keys take the form `arm.task.generation.slot`. A parent identifier without an arm belongs to that row’s arm unless it begins with `D2.`. The compressed JSON log contains the P and C messages in that order. The original Experiment 20 submissions and evaluator stay in their own folder.

To repeat the Lean computation in a **fresh output directory**, run the following commands. Reusing that directory after an interruption continues from completed receipts. A completed manifest prevents overwriting an existing run.

```sh
(cd experiments/15_potentialbench_lean_p_vs_c_discovery_start_14Dec2026/lean && lake build PotentialBenchAudit)
out=$(mktemp -d)
python3 "$E/scripts/run.py" --out "$out" --workers 1
python3 "$E/scripts/analyze.py" --out "$out"
python3 "$E/scripts/plot.py" --out "$out"
```

The timeout is wall-clock based, so a fresh run may differ with machine load. Compare the recorded scores and timeout flags before comparing summaries. The main report links to this exact folder for live replay.
