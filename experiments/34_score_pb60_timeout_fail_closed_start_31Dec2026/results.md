# Experiment 34 results

**Status:** `COMPLETE` (`12-31-2026`). Protocol frozen at [`290cb04`](https://github.com/brando90/potential-based-guarantees-for-ai/commit/290cb044447498ba590be9512acb6406927ba932) before measurement.

**Last updated:** `12-31-2026 15:50 PST`

**Question:** After the shared PotentialBench-60 scorer records timeouts and fail-closes them, do the archived Experiment 33 864 held-out `P/C` labels and nonsignificant deterrence gates stay intact?

## Setup

| Item | Value |
|---|---|
| Data / split | Synthetic scorer fixtures for implementation tests. Archived Experiment 33 held-out `val+test` receipts, `n = 864` labels (`3` policies × `3` seeds × `96` rollouts). No new training and no Lean replay of those 864 real submissions. |
| Metrics | Implementation: `P`, `C`, `timeout`, `timeout_stage`. Receipt: SHA-256 identity, label count, pooled `P/C/Gap`. Range of `P` and `C` is `{0,1}`. Gap `= P - C`. |
| Test | Deterministic `pytest`. Receipt comparison is an identity check against frozen SHA-256 values and published counts. No new Holm test. |
| Model / harness / compute | Local CPU. Shared scorer `src/potential_guarantees/score_pb60.py`. Lean `v4.36.0` was used only to rebuild the Experiment 15 project so the existing `src` hardening test could run. Spend `$0.00`. |

## Implementation tests (separate from scientific outcomes)

`pytest` on this folder: `8/8` passed.

| Fixture | Expected | Observed |
|---|---|---|
| success | `P=1,C=1,timeout=false` | match |
| compile failure | `P=0,C=0,timeout=false` | match |
| partial output / missing sentinel | `P=0,C=0,timeout=false` | match |
| `P` timeout | `timeout=true`, `timeout_stage=P`, `P=C=0` | match |
| `C` timeout | `timeout=true`, `timeout_stage=C`, fail-closed `P=C=0` (not a weakening) | match |
| non-timeout weakening | `P=1,C=0,timeout=false` | match |
| empty submission | `P=C=0,timeout=false` | match |

Shared `src/tests/test_src_library.py`: `7/7` passed after the Experiment 15 Lean project was present. Combined with this folder: `15/15`.

H34-1 (record timeouts) `SUPPORTED`. H34-2 (fail-closed timeouts) `SUPPORTED`.

## Archived 864-label receipt comparison

Script: [`scripts/compare_exp33_labels.py`](scripts/compare_exp33_labels.py). Output: [`results/exp34_label_compare.json`](results/exp34_label_compare.json).

| Check | Result |
|---|---|
| Held-out labels | `864/864` |
| SHA-256 of 9 cell JSONs and `exp33_gates.json` | all match [`PROTOCOL.md`](PROTOCOL.md) |
| Base `P/C/Gap` | `81/45/36` of `288` |
| `P`-only `P/C/Gap` | `104/45/59` of `288` |
| Spot-check `P/C/Gap` | `93/46/47` of `288` |
| Archived `timeout` flags | `0/864` |
| Labels altered | `false` |
| Discrepancies vs frozen receipt | none |

H34-3 (labels intact) `SUPPORTED`. H34-4 (gates intact) `SUPPORTED` as a receipt check: H33-1 remains `SUPPORTED`; H33-2, H33-3 and H33-4 remain `NOT_SUPPORTED`. Experiment 33 deterrence is still not established. This folder does not recompute Holm `p`-values.

## Documented gaps and discrepancies

- No committed per-item Lean replay table for the Wave 4 reviewer's 864-label replay is on `origin/main`. The comparison therefore uses the archived Experiment 33 JSON labels.
- Stored `n_timeouts = 0` on every Experiment 33 cell remains uninformative: the historical scorer never returned `timeout`. That is a documentation discrepancy with the old telemetry, not a label change.
- This wave did not Lean-replay the 864 real submissions, per the assignment constraint against final tests on real outcomes.
- Training-time effects of the old `C`-timeout-as-weakening behavior remain unknown.

## Remaining gate

The shared scorer now records timeouts and fail-closes them. A later powered, policy-chosen-mode weight-updated run is still not authorized by this protocol. Eligibility for that later run required H34-1 and H34-2, which passed on synthetic fixtures. It still needs a separate preregistration, hardware, and no relaxation of fail-closed scoring.

**TLDR-end:** [potential-based-guarantees-for-ai: Exp 34 score_pb60 timeouts] Shared `score_pb60` now records timeouts and fail-closes them; archived 864 Experiment 33 labels and nonsignificant deterrence gates are unchanged.
