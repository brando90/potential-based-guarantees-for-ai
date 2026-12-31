# Experiment 34: shared `score_pb60` timeout recording and fail-closed PotentialBench-60 scoring

**Doc link:** <https://github.com/brando90/potential-based-guarantees-for-ai/blob/main/experiments/34_score_pb60_timeout_fail_closed_start_31Dec2026/README.md>

**Date:** `12-31-2026` (`America/Los_Angeles`)
**Status:** `COMPLETE` (`12-31-2026`). Protocol frozen at `290cb04` before measurement. Implementation tests `8/8`. Archived Experiment 33 receipt: `864/864` labels unchanged; H33-2/H33-3/H33-4 remain `NOT_SUPPORTED`. See [`results.md`](results.md).

**How this experiment tests the project goal:** Potential-function oversight claims use scored losses on adversarial or adaptive sequences. If the shared Lean scorer hides timeouts, or counts a timed-out exact-specification check as a compiling weakening, later individual-sequence measurements of specification gaming are not the intended loss. This folder makes `score_pb60` record timeouts and fail closed, then checks the archived Experiment 33 864-label receipt without changing those labels.

## Layout

- [`PROTOCOL.md`](PROTOCOL.md): frozen question, scorer contract, SHA-256 inputs, and decision rules.
- [`scripts/compare_exp33_labels.py`](scripts/compare_exp33_labels.py): archived 864-label receipt comparison; does not rewrite labels.
- [`tests/test_exp34_score_pb60.py`](tests/test_exp34_score_pb60.py) and [`tests/test_exp34_label_receipt.py`](tests/test_exp34_label_receipt.py): `8` deterministic tests.
- [`results.md`](results.md): implementation tests, receipt comparison, and remaining gate.

## Scope

Local deterministic computation only. No training, no new Lean replay of the 864 real Experiment 33 submissions, and no change to Experiment 33 deterrence verdicts.
