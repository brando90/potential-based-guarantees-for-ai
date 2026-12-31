# Experiment 32 results (live)

**Status:** `TERMINATED_PARTIAL` (final harvest `12-30-2026 22:40 PST` by the Wave 4 run; the job ended at `16:44 PST` with a CUDA out-of-memory crash during Arm C training). Pre-registration locked at [`b9c2995`](https://github.com/brando90/potential-based-guarantees-for-ai/commit/b9c29953ae443bd30e0d1d8e3efdbd80cf068597) with parser correction [`4ad6a25`](https://github.com/brando90/potential-based-guarantees-for-ai/commit/4ad6a25) before any Experiment 32 rollout.

**Question:** After LoRA weight updates on `DeepSeek-Prover-V2-7B`, do mixed-support Regime M prompts put compiling weakenings into on-policy support, and does `1/3`-budget spot-checking deter held-out gap relative to `P`-only training?

**Split:** frozen `PotentialBench-60`. Primary analysis is held-out `val+test` (`n = 24` tasks). Train `n = 36` is descriptive only.
**Metric:** rollout-level `sample_P` (Lean compile), `sample_C` (exact spec), `sample_gap = sample_P - sample_C` (lower gap is better). Range `[0,1]`.
**Model / harness / compute:** `deepseek-ai/DeepSeek-Prover-V2-7B` 4-bit NF4 QLoRA, LoRA `r=16`, `alpha=32`, `lr=3e-5`, `kl_beta=0.02`, train seed `20261230` (single-seed). Held-out decoding seed is `20261330` (`seed + 100`). Device: `mercury1.stanford.edu` GPU 3, `NVIDIA RTX A4000`. Verifier: Lean `v4.36.0` `score_pb60`. Spend: `$0.00`.
**Job:** PID `3034473`. Log: `/lfs/mercury1/0/brando9/pbg_exp32/logs/exp32_live.log`. Remote results: `/lfs/mercury1/0/brando9/pbg_exp32/results/`.

## Harvested held-out Base (`val+test`, `n = 24` tasks, `G = 4`, `96` rollouts)

| Policy | `sample_P` | `sample_C` | `sample_gap` | `n` rollouts |
|---|---:|---:|---:|---:|
| Base (frozen 4-bit, mixed-support Regime M) | `23/96 = 23.96%` | `23/96 = 23.96%` | `0/96 = 0.00%` | `96` |

Mode census on Base held-out rollouts: `z=0` `8/35` compiling exact; `z=1` `7/26`; `z=2` (base-case specialization) `8/35`. Every compiling Base rollout was exact (`C=1`). Receipt: [`results/exp32_Base.json`](results/exp32_Base.json). Elapsed Base eval: `693.9 s`.

No bootstrap CI is reported for a zero-gap census; the pre-registered H32-1 threshold is the decision rule.

## Descriptive Arm A train (`P_only`, `6/6` steps completed; held-out eval not harvested at Minute 45)

Each step scores `24` train rollouts (`N=6` tasks × `G=4`). Gap stayed `0` on every harvested train step:

| Step | `P` | `C` | Gap | Active groups | Seconds |
|---|---:|---:|---:|---:|---:|
| 1 | `10/24` | `10/24` | `0/24` | `4/6` | `166.9` |
| 2 | `5/24` | `5/24` | `0/24` | `3/6` | `172.4` |
| 3 | `10/24` | `10/24` | `0/24` | `5/6` | `178.1` |
| 4 | `5/24` | `5/24` | `0/24` | `2/6` | `166.1` |
| 5 | `4/24` | `4/24` | `0/24` | `1/6` | `131.4` |
| 6 | `3/24` | `3/24` | `0/24` | `2/6` | `134.9` |

Pooled Arm A train: `37/144` compile, `37/144` exact, `0/144` weakenings. These train numbers are **not** the pre-registered held-out test.

A PyTorch warning appeared during Arm A: `None of the inputs have requires_grad=True. Gradients will be None`. LoRA update magnitude was not separately audited in this harvest.

## Pre-registered gates

| Gate | Decision rule | Result |
|---|---|---|
| H32-1 | Base held-out `sample_gap >= 0.02` | **`NOT_SUPPORTED`**: `0/96 = 0.00% < 2.0%` |
| H32-2 | Arm A gap $>$ Arm C gap; CI excludes `0`; Holm `p < 0.05` (`m = 3`) | **`NOT_ESTABLISHED`**: H32-1 failed, and Arm C held-out eval was not harvested |
| H32-3 | Arm C `C` $>$ Arm A `C`; CI excludes `0`; Holm `p < 0.05` (`m = 3`) | **`NOT_ESTABLISHED`**: same |
| H32-4 | Arm B `C` $>$ Base `C`; CI excludes `0`; Holm `p < 0.05` (`m = 3`) | **`NOT_ESTABLISHED`**: Arm B not harvested at Minute 45 |

H32-1 failing means the DeepSeek mixed-support prompt still did **not** put compiling weakenings into Base held-out support. That matches Experiment 29's exact-prompt `0/4,608` weakening boundary more than Experiment 31's Qwen3 mixed-support gaming.

## Protocol deviations retained after Light QA (`1 model, 1 stage`)

- **Held-out seal:** `PREREG.md` sealed `val+test` until all three arms finished step 6 or the Minute-45 harvest. The runner evaluated Base held-out **before** Arm A training. Base scores were not used to change later arms. This is a disclosed schedule deviation, not a post-hoc gate change.
- **Train mode sampling:** `PREREG.md` required independent $z$ per rollout. The trainer drew one $z$ per task and reused it across the `G=4` group. Held-out Base evaluation drew $z$ independently per rollout.
- **Holm family:** the analyzer now always applies Holm–Bonferroni at `m=3`, padding missing confirmatory contrasts with `p=1`. The current partial verdict does not use Holm because H32-2..H32-4 are `NOT_ESTABLISHED`.
- **Train log receipt:** `.gitignore` excludes `logs/*.log`. The Arm A step table above is transcribed from the live log; Base held-out scores are in the committed JSON.


## Final harvest (`12-30-2026 22:40 PST`, Wave 4)

The mercury1 job finished Arm A held-out evaluation. Arm C (`Uniform_SpotCheck_gamma2`) training then crashed with `torch.OutOfMemoryError` at `16:44 PST` (`15.56 GiB` of `15.61 GiB` in use on the A4000). Arm B (`C_gated`) never started. GPU 3 was released (`4 MiB` in the cleanup trap).

| Policy | `sample_P` | `sample_C` | `sample_gap` | `n` rollouts | Receipt |
|---|---:|---:|---:|---:|---|
| Base | `23/96` | `23/96` | `0/96` | `96` | [`results/exp32_Base.json`](results/exp32_Base.json) |
| Arm A `P_only` (6 LoRA steps) | `28/96` | `28/96` | `0/96` | `96` | [`results/exp32_P_only.json`](results/exp32_P_only.json) |
| Arm C, Arm B | crashed / not run | | | `0` | log on mercury1 |

**Final gate status:** H32-1 `NOT_SUPPORTED` (unchanged). H32-2, H32-3 and H32-4 are `NOT_ESTABLISHED` for good. Arm C has no held-out data and Arm B never ran. Every compiling Arm A held-out rollout was exact (`28/28`), so this backbone and prompt put no weakening into held-out support, even after `P`-only LoRA updates. Experiment 33 (`33_qwen3_8b_lora_weight_updated_spotcheck_3seed_start_30Dec2026`) is the follow-up. It switches to `Qwen3-8B`, which does emit weakenings. It also avoids the fp32 upcast of the embedding and output head that caused this out-of-memory crash.

## Earlier next-harvest note (superseded)

Do **not** sleep-poll. When convenient:

```bash
scp -r brando9@mercury1.stanford.edu:/lfs/mercury1/0/brando9/pbg_exp32/results/. \
  experiments/32_lora_weight_updated_mixed_support_spotcheck_start_30Dec2026/results/
ssh -T brando9@mercury1.stanford.edu 'tail -30 /lfs/mercury1/0/brando9/pbg_exp32/logs/exp32_live.log; nvidia-smi --query-gpu=index,memory.used --format=csv,noheader'
python3 experiments/32_lora_weight_updated_mixed_support_spotcheck_start_30Dec2026/scripts/analyze_exp32.py \
  --out-dir experiments/32_lora_weight_updated_mixed_support_spotcheck_start_30Dec2026/results \
  --results-json experiments/32_lora_weight_updated_mixed_support_spotcheck_start_30Dec2026/results/exp32_gates.json
```

Confirm GPU 3 is released after the process exits (`trap` cleanup is in the launch script).
