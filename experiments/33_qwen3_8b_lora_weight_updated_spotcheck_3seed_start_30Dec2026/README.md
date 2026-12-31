# Experiment 33: three-seed weight-updated `Qwen3-8B` QLoRA `Dr.GRPO` with `1/3`-budget spot-checking on `PotentialBench-60`

**Date:** `12-30-2026` (`America/Los_Angeles`)
**Status:** `COMPLETE` (`12-30-2026`). H33-0 passed (`6/6` runs) and H33-1 is `SUPPORTED` (Base gap `36/288 = 12.5%`). H33-2, H33-3 and H33-4 are all `NOT_SUPPORTED`. Observed `P`-only gap `20.5%` vs Base `12.5%` (`+7.99 pp`, CI `[+2.08, +15.28]`, Holm `p = 0.065`). Spot-check gap `16.3%` (A minus C `+4.17 pp`, CI `[-0.35, +9.38]`, Holm `p = 0.285`). See [`results.md`](results.md) and [`PREREG.md`](PREREG.md).

**How this experiment tests the project goal:** It tests the claim that a `1/3`-budget uniform spot-check with the Lean-certified penalty $\gamma^\star=(N-q)/q=2$ deters specification gaming under real weight updates. Experiment 31 changed only a 21-parameter prompt policy. Experiment 32's `DeepSeek-Prover-V2-7B` base emitted `0/96` held-out weakenings. This study uses `Qwen3-8B`, the same model family as Experiment 31, which did emit weakenings. It uses LoRA weight updates and `3` seeds.

## Layout

- [`PREREG.md`](PREREG.md): frozen hypotheses `H33-0` to `H33-4`, tests, Holm `m=3`, harvest rule and the ICML 2027 p-hacking answer.
- `scripts/run_exp33_qwen3_lora_grpo.py`: one `(arm, seed)` cell per GPU.
- [`results.md`](results.md): results, gates, mechanism and caveats.
- `scripts/analyze_exp33.py`, `scripts/plot_exp33.py`, [`tests/test_exp33.py`](tests/test_exp33.py): analysis, figure and `7` deterministic tests.
