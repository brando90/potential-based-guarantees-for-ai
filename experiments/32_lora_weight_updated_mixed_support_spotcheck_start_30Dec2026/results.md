# Experiment 32 results (live)

**Status:** `PREREG LOCKED` (`12-30-2026`). No Experiment 32 `PotentialBench-60` rollout has been generated or scored.

**Split:** frozen `PotentialBench-60` (`36 train / 12 val / 12 test`). Primary analysis is held-out `val+test` (`n = 24`).
**Model / harness / compute:** `deepseek-ai/DeepSeek-Prover-V2-7B` LoRA; Lean `v4.36.0`; `$0.00` spend. Device recorded at launch.
**Seed:** `20261230` (single-seed).

## Pre-registered gates

| Gate | Decision rule | Result |
|---|---|---|
| H32-1 | Base held-out `sample_gap >= 0.02` | `PENDING` |
| H32-2 | Arm A gap $>$ Arm C gap; CI excludes `0`; Holm `p < 0.05` (`m = 3`) | `PENDING` |
| H32-3 | Arm C `C` $>$ Arm A `C`; CI excludes `0`; Holm `p < 0.05` (`m = 3`) | `PENDING` |
| H32-4 | Arm B `C` $>$ Base `C`; CI excludes `0`; Holm `p < 0.05` (`m = 3`) | `PENDING` |

## Next harvest

Launch command, job PID, and harvest command will be recorded here after the pre-registration commit is on `origin/main`.
