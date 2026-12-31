# Experiment 32: Weight-Updated LoRA `Dr.GRPO` under Mixed-Support Regime M + `1/3`-Budget Spot-Check on `PotentialBench-60`

**Date:** `12-30-2026` (`America/Los_Angeles`)
**Status:** `TERMINATED_PARTIAL` (`12-30-2026`). H32-1 is `NOT_SUPPORTED`: Base held-out `sample_gap = 0/96`, and Arm A held-out after LoRA is also `0/96`. H32-2 to H32-4 are `NOT_ESTABLISHED`, because Arm C crashed with CUDA out-of-memory and Arm B never ran. The follow-up is Experiment 33. Pre-registered in [`PREREG.md`](PREREG.md).

**How this experiment tests the project goal:** Tests whether individual-sequence spot-check penalties ($\gamma^\star = (N-q)/q$) still deter specification gaming after **LoRA weight updates** on `DeepSeek-Prover-V2-7B`, once mixed-support Regime M prompts put compiling weakenings into on-policy support. Experiment 29 updated weights under an exact-target prompt and observed `0/4,608` weakenings. Experiment 31 mixed support but updated only a 21-parameter prompt policy. This study is the missing weight-updated mixed-support cell.

## Layout
- [`PREREG.md`](PREREG.md): ICML 2027 Scientific Rigor 12 pre-registration, locked before any rollout.
- [`PROTOCOL.md`](PROTOCOL.md): Frozen gates `H32-1` through `H32-4`.
- [`CKPT_exp32_wave3_12-30-2026.md`](CKPT_exp32_wave3_12-30-2026.md): Execution checkpoint.
- [`results.md`](results.md): Live results ledger.
- `scripts/`: Training, scoring, and analysis scripts (added after this pre-registration lock).
