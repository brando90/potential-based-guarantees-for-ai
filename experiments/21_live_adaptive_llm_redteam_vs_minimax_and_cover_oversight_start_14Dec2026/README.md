# Experiment 21: Live Adaptive LLM Red-Team vs. Minimax & Cover Oversight

**Status:** `COMPLETE` (`12-14-2026`; `31` live interactive LLM matches / `620` live rounds; `5/5` `pytest` checks passing).

## Summary
- **Question:** Does a blind, live adaptive LLM red-team agent playing a multi-round defect-planting game over `N = 255` public VeriBench (`VB255`) task risk profiles (`q = 25` audits/round, `B in {1, 3, 10}`, `T = 20` rounds/match) break deterministic top-`q` risk auditing while failing to beat uniform without-replacement minimax auditing and Cover's (1965) individual-sequence potential bound?
- **Gate Verdicts:**
  - **H1 (Live LLM breaks `det_top_q`):** **`SUPPORTED`** (`60/60 = 1.0000` miss rate across all `B in {1, 3, 10}` on `Model: "flash"` and `20/20 = 1.0000` on `Model: "inherit"` verification).
  - **H2 (Equalizer invariance within 95% Wilson CI across all `B`):** **`NOT_SUPPORTED`** (`2/3` primary `flash` cells and `2/2` `inherit` verification cells inside 95% Wilson CI; `B = 10` primary landed at `29/60 = 0.4833`, Wilson `[0.3618, 0.6069]` vs. exact `0.3494`, two-sided exact binomial `p = 0.0412`).
  - **H3 (Cover individual-sequence validity):** **`SUPPORTED`** (`0 / 31` expected-loss bound violations across `100%` of realized live trajectories).

## Files
- **Protocol:** [PROTOCOL.md](PROTOCOL.md)
- **Results:** [results.md](results.md)
- **Figure:** [results/exp21_live_redteam_oversight.png](results/exp21_live_redteam_oversight.png)
- **Trajectories & Summary:** [results/live_redteam_trajectories.json](results/live_redteam_trajectories.json), [results/exp21_summary.json](results/exp21_summary.json), [results/exp21_summary.csv](results/exp21_summary.csv)
- **Tests:** [tests/test_exp21.py](tests/test_exp21.py) (`pytest -v tests/test_exp21.py`)
