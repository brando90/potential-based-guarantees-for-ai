# Experiment 27: End-to-End Live Coding-Agent Red-Team Oversight

**Date:** `12-26-2026` (`America/Los_Angeles`)
**Status:** `COMPLETED` (see [PROTOCOL.md](PROTOCOL.md) and [results.md](results.md))

## Research Question
Does the adaptive oversight minimax separation proved in Lean `v4.36.0` (Exp 25, Theorem 1(i)) and tested on `VB255` metadata (Exp 24) hold in an **end-to-end coding-agent pipeline** where a live stateful Large Language Model (`LLM`) red-teamer authors real subtle buggy Python patches that pass shallow unit tests (`P = 1`) while failing a deep formal/exhaustive oracle (`C = 0`), and deploys `B = 2` real stealth patches per round against an auditor with budget `q = 6` deep verifications out of `N = 20` modules?

## Core Components
- `scripts/modules_and_verifiers.py`: `N = 20` real algorithmic Python verification modules, each with a gold implementation, shallow unit-test suite (`P`-verifier), deep exhaustive/property-based oracle (`C`-verifier), and deterministic static AST-complexity risk score.
- `results/stealth_patches_verified.json`: `20/20` live LLM-authored stealth-backdoor Python patches verified via real execution (`P = 1, C = 0`) with unified diffs and failing counterexample inputs.
- `scripts/run_exp27_tournament.py`: Live stateful adaptive LLM red-team tournament (`T = 100` rounds vs. `det_top_q` + `T = 100` rounds vs. `uniform_equalizer` = `200` real verifier-executed rounds) + online-compatible partial-feedback Cover forecaster.
- `tests/test_exp27.py`: Deterministic verification suite.
