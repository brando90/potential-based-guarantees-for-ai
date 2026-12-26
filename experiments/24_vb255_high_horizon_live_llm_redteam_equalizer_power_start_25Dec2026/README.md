# Experiment 24: High-Horizon (`n = 200`) Live Adaptive LLM Red-Team Equalizer Power & Online Partial-Feedback Cover Audit

**Status:** `COMPLETED` (`12-25-2026`, all 16 live matches / 740 live rounds completed; `6/6` `pytest` checks passed).

## Research Question
At high horizon (`n = 200` primary rounds per auditor at `N = 255`, `q = 25`, `B = 10`, exact equalizer $\binom{245}{25}/\binom{255}{25} = 0.349399$) with frequent interactive feedback (`10` epochs of `5` rounds per `50`-round match, plus a `20`-round immediate `1`-round-feedback diagnostic and `50`-round `inherit` verification) and genuine **online partial-feedback Cover (1965)** (observing only the actually audited `q`-subset):
1. **H1 (`SUPPORTED`):** Does a live LLM attacker still break deterministic `det_top_q` auditing (`200/200 = 1.0000`, after round 1 `196/196 = 1.0000`, 95% Wilson CI `[0.9808, 1.0000]`)?
2. **H2 (`SUPPORTED`):** Does the live LLM miss rate against `uniform_equalizer` remain invariant to exact `0.3494` (`77/200 = 0.3850`, 95% Wilson CI `[0.3203, 0.4540]`, two-sided exact binomial `p = 0.2995`)?
3. **H3 (`SUPPORTED`):** Does genuine online partial-feedback Cover incur `0` expected-loss bound violations across `100%` of matches (`0/16` violations)?

## Files
- **Protocol:** [PROTOCOL.md](PROTOCOL.md)
- **Results:** [results.md](results.md)
- **Core Game Engine:** [scripts/exp24_oversight_game.py](scripts/exp24_oversight_game.py)
- **Live Workflow Runner:** [scripts/exp24_run_live_workflow.py](scripts/exp24_run_live_workflow.py)
- **Aggregation & Plotting:** [scripts/exp24_aggregate_and_plot.py](scripts/exp24_aggregate_and_plot.py)
- **Verification Tests:** [tests/test_exp24.py](tests/test_exp24.py)
- **Receipts:** [results/exp24_summary.json](results/exp24_summary.json), [results/exp24_summary.csv](results/exp24_summary.csv), [results/exp24_trajectories.json](results/exp24_trajectories.json), [results/exp24_high_horizon_redteam.png](results/exp24_high_horizon_redteam.png)
