# Experiment 18: Order-Only Multiset Effects, Burst-Injection Memory Kernel, and Piecewise Cover on RLVR Streams

**Status: COMPLETE (12-14-2026)** on local Mac CPU (8 parallel 1-thread PyTorch workers, `214.68 s`, `$0.00` billed API spend).

**Project:** The Difficulty Confound.

## Summary of Findings

See [results.md](results.md) for full tables, CIs, and plots.

- **H1 (E2 Order-Only Multiset Sweep) — `NOT_SUPPORTED` (strict >50% smoothing sub-gate missed at `w=32`: ratio `0.571`); core ordering claims strongly confirmed:** Holding the `4,680`-pair balanced Exp 03 multiset 100% identical (`150` copies/item, `T=3,000`), `blocked_easy_to_hard` vs. `blocked_hard_to_easy` produce opposite-sign recency leads at all 4 widths (`196.82`, `199.21`, `192.35`, `134.07 pp` spread), shrinking with width (seed-level Spearman $\rho = -0.6360$, $p = 9.16 \times 10^{-5}$, $n = 32$). Gaussian timestamp smoothing cuts the adversarial lead by `42.9%` at `w=32` and `92.7%`–`99.99%` at `w >= 64`.
- **H2 (E3 Burst-Injection Memory Kernel) — `NOT_SUPPORTED` across all widths due to ceiling saturation at `w=128, 256`:** At `w=32`, the 200-step hard-burst response $\kappa_{\text{acc}}(T-s)$ decays cleanly from `+7.39 pp` to `+0.36 pp` ($m_{1/2} = 561.5$ updates, 95% CI `[343.3, 946.0]`, $R^2 = 0.933$, $\rho = -0.964$); at `w=64`, continuous bits loss still decays exponentially ($m_{1/2} = 1,072.0$ updates, $R^2 = 0.879$, $\rho = -0.964$). At `w=128, 256`, models saturate to `~100%` accuracy by `T=3,000`, healing the 200-step burst completely.
- **H3 (E5 Piecewise Cover & Hedge on Exp 08) — `SUPPORTED`:** `0` violations across `1,002` exact Cover evaluations (`2` streams × `501` orders) and `1,503` Hedge evaluations (`3` axes × `501` orders). On the phased Exp 08 stream (`n=640`), 2-partition Cover reduces guaranteed mistake fraction by **6.29×** (`0.4642` → `0.0738`, accuracy lead) and **6.96×** (`0.4705` → `0.0676`, bits lead), with only `+0.65 pp` overhead on unphased random permutations.

## Layout

- [PROTOCOL.md](PROTOCOL.md): Pre-registered protocol.
- [scripts/exp18_run.py](scripts/exp18_run.py): Self-contained runner and analyzer for E2, E3, and E5 (supports `--analyze-only`).
- [tests/test_exp18.py](tests/test_exp18.py): Deterministic unit & regression test suite (`6/6` passed).
- [results/exp18_summary.json](results/exp18_summary.json), [results/exp18_e2_order_only.csv](results/exp18_e2_order_only.csv), [results/exp18_e3_memory_kernel.csv](results/exp18_e3_memory_kernel.csv), [results/exp18_e5_cover_permutations.csv](results/exp18_e5_cover_permutations.csv): Compact JSON/CSV receipts (zero `.pt` checkpoints).
- [results/exp18_memory_kernel_and_piecewise_cover.png](results/exp18_memory_kernel_and_piecewise_cover.png): 3-panel summary figure.

## Data & Budget

- In-place read-only `~/the-difficulty-confound/experiments/archive/03_answer_matched_alignment/expt_v1/` and `08_rlvr_verifiable_reward_utility_laws/expt_v1/results/`.
- Compute: Local Mac CPU (`214.68 s`), `$0.00` billed API spend.
