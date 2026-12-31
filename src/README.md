# Shared code (`src/`)

Shared, dependency-light Python primitives (`potential_guarantees`) for individual-sequence online learning, potential-function prediction, anytime-valid betting confidence sequences, and adversarial/contextual bandits. Experiment-specific pipelines stay inside their numbered `experiments/` folders.

## Modules

- [potential_guarantees/cover.py](potential_guarantees/cover.py): Cover (1965) fair-coin expectation floor (`cover_expectation_floor`), $1/n$ Hamming-1 stability check (`cover_lipschitz_check`), exact backward-DP symmetric potential predictor (`run_cover_symmetric`), and 2-partition piecewise Cover (`piecewise_cover_symmetric`).
- [potential_guarantees/ewa.py](potential_guarantees/ewa.py): Standard `Hedge`, exp-concave/mixable `MixableEWA`, and fixed-share/discounted `DiscountedHedge`.
- [potential_guarantees/betting_cs.py](potential_guarantees/betting_cs.py): Waudby-Smith & Ramdas (2024) anytime-valid betting confidence sequences with replacement (`wsr_betting_cs`), without replacement (`wsr_wor_betting_cs`), and union-bound Hoeffding baseline (`hoeffding_anytime_cs`).
- [potential_guarantees/bandits.py](potential_guarantees/bandits.py): Adversarial `Exp3`, Inverse Gap Weighting (`IGW` / `igw_probabilities`, SquareCB), and exact rational hypergeometric equalizer miss probability (`minimax_equalizer_miss_prob`).
- [potential_guarantees/potentialbench_eval.py](potential_guarantees/potentialbench_eval.py): Canonical hardened Lean `v4.36.0` `PotentialBench` evaluator (`section SubmissionIsolation`, `_root_.PotentialBenchBlind.Spec_<id>`, comment-stripped forbidden-token and `#exit`/`#eval`/`set_option`/`skipKernelTC`/`Lean.` guards, fail-closed `Lean.collectAxioms` check with per-run cryptographic nonce sentinel, and process-group timeout kill).
- [potential_guarantees/score_pb60.py](potential_guarantees/score_pb60.py): Shared PotentialBench-60 `score_pb60` path. Records Lean timeouts (`timeout`, `timeout_stage`) and fail-closes both `P` and `C` timeouts to `P = C = 0`.
- [tests/test_src_library.py](tests/test_src_library.py): Deterministic `pytest` suite (`7/7`) verifying exhaustive $n=6$ Cover zero-violations, piecewise Cover, Hedge/EWA regret bounds, WSR/WoR betting CS coverage, Exp3/IGW, exact equalizer fractions, QA regressions (`C3`, `M1`–`M4`), and Claude Rule-43 `PotentialBench` adversarial hardening.

## Verification

```bash
pytest src/tests/test_src_library.py
```
