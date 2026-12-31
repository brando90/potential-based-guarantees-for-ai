# Experiment 34: shared `score_pb60` timeout recording and fail-closed PotentialBench-60 scoring

**Doc link:** <https://github.com/brando90/potential-based-guarantees-for-ai/blob/main/experiments/34_score_pb60_timeout_fail_closed_start_31Dec2026/README.md>

**Date:** `12-31-2026` (`America/Los_Angeles`)
**Status:** `PREREGISTERED`. Protocol frozen in [`PROTOCOL.md`](PROTOCOL.md) before any Experiment 34 measurement.

**How this experiment tests the project goal:** Potential-function oversight claims use scored losses on adversarial or adaptive sequences. If the shared Lean scorer hides timeouts, or counts a timed-out exact-specification check as a compiling weakening, later individual-sequence measurements of specification gaming are not the intended loss. This folder makes `score_pb60` record timeouts and fail closed, then checks the archived Experiment 33 864-label receipt without changing those labels.

## Layout

- [`PROTOCOL.md`](PROTOCOL.md): frozen question, scorer contract, SHA-256 inputs, and decision rules.
- `scripts/`: comparison script, added after this freeze.
- `tests/`: deterministic success, failure, partial-output and timeout tests, added after this freeze.
- [`results.md`](results.md): live ledger.

## Scope

Local deterministic computation only. No training, no new Lean replay of the 864 real Experiment 33 submissions, and no change to Experiment 33 deterrence verdicts.
