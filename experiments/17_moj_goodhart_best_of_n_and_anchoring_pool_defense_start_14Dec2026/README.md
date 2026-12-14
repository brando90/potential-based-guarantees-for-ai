# Experiment 17: Best-of-n Goodhart Pressure, Reference-Anchoring Pool Defense, and Cost-Aware SquareCB Judge Routing

**Status: COMPLETED on 12-14-2026** (`8/8` `pytest` tests passing; `0` `EWA` regret-bound violations; `$0.00` billed API spend).

**Project:** Mixture of Judges / Judge Reference Anchoring.

## Summary of Verdicts

- **H1a (Best-of-`n` Goodhart Reduction): `NOT_SUPPORTED`** — On frozen candidate pools (`All-175` `Gold`/`None`, `New-100`, `PeerSwap-72`, `CINT10`), deterministic best single judge does not incur the largest Goodhart gap; randomized judge-per-round increases Goodhart gap and human regret across all five panels, while `EWA` pooling reduces human regret on blind/off-reference panels (`All175_None`, `PeerSwap-72`).
- **H1b (Anchoring Pool Defense): `SUPPORTED`** — On the `T = 117` off-reference stream (`PeerTwin-15` + `PeerSwap-72` + `WrongGold-15`), `EWA (eta = 0.5)` decays total weight on reference-anchored experts from `0.500 -> 0.033` (`eta = 2.0`: `0.000`) and improves `nRPS` by `-0.0587 [-0.0774, -0.0376]` over the uniform anchored pool.
- **H2 (Cross-Fitted Routing Headroom & Cost-Aware `SquareCB`): `SUPPORTED`** — 50/50 cross-fitted routing headroom `G_route` (`-0.0010` on `JRA_175x5_Gold`; `-0.0142` on `CJ84_100x46`) is far below `SquareCB` estimation MAE (`0.0799–0.1188`), and fixed single judges dominate `SquareCB` across the entire `lambda in [0, 1]` cost-aware Pareto frontier.

## Files

- [PROTOCOL.md](PROTOCOL.md) — Pre-registered protocol (locked prior to runs)
- [results.md](results.md) — Complete tables, 95% task-clustered bootstrap CIs (`B = 2,000`, `seed = 20261214`), and gate verdicts
- [scripts/exp17_run.py](scripts/exp17_run.py) — Deterministic experiment pipeline
- [tests/test_exp17.py](tests/test_exp17.py) — Deterministic `pytest` suite (`8/8` passing)
- [results/exp17_summary.json](results/exp17_summary.json) — Structured JSON receipt
- [results/exp17_goodhart_anchoring_and_routing.png](results/exp17_goodhart_anchoring_and_routing.png) — 4-panel summary figure

## Reproduction

```bash
python3 experiments/17_moj_goodhart_best_of_n_and_anchoring_pool_defense_start_14Dec2026/scripts/exp17_run.py
pytest -v experiments/17_moj_goodhart_best_of_n_and_anchoring_pool_defense_start_14Dec2026/tests/test_exp17.py
```
