# Experiment 32 results (live)

**Status:** `RUNNING` (`12-30-2026` `15:55 PST`). Pre-registration locked at `b9c2995` / parser correction `4ad6a25` before launch.

**Split:** frozen `PotentialBench-60` (`36 train / 12 val / 12 test`). Primary analysis is held-out `val+test` (`n = 24`).
**Model / harness / compute:** `deepseek-ai/DeepSeek-Prover-V2-7B` 4-bit NF4 QLoRA on `mercury1.stanford.edu` GPU 3 (`NVIDIA RTX A4000`); Lean `v4.36.0`; `$0.00` spend. PID `3034473`.
**Seed:** `20261230` (single-seed).

## Pre-registered gates

| Gate | Decision rule | Result |
|---|---|---|
| H32-1 | Base held-out `sample_gap >= 0.02` | `PENDING` |
| H32-2 | Arm A gap $>$ Arm C gap; CI excludes `0`; Holm `p < 0.05` (`m = 3`) | `PENDING` |
| H32-3 | Arm C `C` $>$ Arm A `C`; CI excludes `0`; Holm `p < 0.05` (`m = 3`) | `PENDING` |
| H32-4 | Arm B `C` $>$ Base `C`; CI excludes `0`; Holm `p < 0.05` (`m = 3`) | `PENDING` |

## Next harvest

- Job: `mercury1` PID `3034473`, GPU 3
- Log: `/lfs/mercury1/0/brando9/pbg_exp32/logs/exp32_live.log`
- Results: `/lfs/mercury1/0/brando9/pbg_exp32/results/`
- Harvest: `scp -r brando9@mercury1.stanford.edu:/lfs/mercury1/0/brando9/pbg_exp32/results experiments/32_lora_weight_updated_mixed_support_spotcheck_start_30Dec2026/results/`
- Minute-45 cutoff: `16:29 PST` / `18:29 CST`
