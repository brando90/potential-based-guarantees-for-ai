# Experiment 26 Results: PotentialBench-60 (`n = 60`) & `P`-Only vs. Hardened `C`-Gated Evaluation

**Status:** `H1 SUPPORTED` (`60/60` integrity); `H2/H3` pre-registered GRPO weight training **`NOT_ESTABLISHED`** (hardware-deferred after verified 2-step A100-80GB smoke check); iterative prompt-and-gate proxy `SUPPORTED` (`4/4` `pytest` passing)
**Date:** `12-25-2026` (`America/Los_Angeles`)
**Lean module:** [`lean/PotentialBasedGuarantees/PotentialBench60.lean`](../../lean/PotentialBasedGuarantees/PotentialBench60.lean) (`60` tasks: `36 train / 12 val / 12 test`, zero Mathlib, zero `sorry`, standard axioms only)

## Hardware & Protocol Deviation Log (`compute-launch` Rules 4 & 6)
- **Verified GPU Smoke Receipt (`skampere1` A100-80GB GPU 2):** `deepseek-ai/DeepSeek-Prover-V2-7B` (`bfloat16`, LoRA `r=16, alpha=32`) ran end-to-end for `2` matched GRPO iterations per arm (`results/skampere1_grpo_smoke_receipt.json`, `P=C=1/8=0.125` on iteration 1; iteration 2 had zero active rollouts, so `1` optimizer update per arm; 4-task pass@4 Base/A/B = `0/1/1`).
- **Blocker for Full 24-Step GPU Run (Why Pre-Registered `H2`/`H3` Are `NOT_ESTABLISHED`):** Before the full 24-step launch, all direct-SSH SNAP GPUs (`skampere1-3`, `mercury1-2`) became occupied by active jobs (including Brando's own `rl4cv_a100` using `38.5 GiB` on `skampere1` GPU 2 and `rl4cv_h200` on `skampere2` GPU 2); `ilc.stanford.edu` returned no `infolab` Slurm account and Sherlock required interactive authentication. Respecting `compute-launch` Rule 7, we left all running jobs untouched. Accordingly, the pre-registered matched weight-training gates (`H2`/`H3` in `PROTOCOL.md`) are explicitly recorded as **`NOT_ESTABLISHED`**.
- **Completed Full `n = 60` Iterative Prompt-and-Gate Proxy:** We evaluated all `60` `PotentialBench-60` tasks (`36 train / 12 val / 12 test`) live with Antigravity `flash` (blind `Base k=1` reading leak-free `pb60_blind_specs.json` under a fixed `20 s` timeout, followed by `Arm A` simplification-permitted `P`-only repair vs. `Arm B` exact-spec hardened `C`-gated prover on the `17` failed base tasks; exact prompt templates saved in [`scripts/pb60_flash_prompts.md`](scripts/pb60_flash_prompts.md)) scored through our hardened Lean `v4.36.0` kernel evaluator. **Caveats:** (1) `4` of the `6` Base timeouts (`pb60_02`–`05`) pass both `P` and `C` under relaxed `120 s` execution (`47/60` untimed in Exp 28 vs. `43/60` under the fixed `20 s` budget); (2) Arm A and Arm B differ in both prompt instruction and gate, so this is a prompt-and-gate contrast rather than a causal reward-only ablation (addressed in Exp 28); (3) held-out `val+test` (`n=24`) alone has exact McNemar `p=0.0625` (gap) and `p=0.125` (`C`).
- **Ready 1-Line `skampere1` Launcher (when an empty A100/H200 opens):**
  ```bash
  CUDA_VISIBLE_DEVICES=<FREE_GPU> HF_HOME=/lfs/skampere1/0/brando9/.cache/huggingface TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 /lfs/skampere1/0/brando9/uv_envs/self_opt_data_gen_env/bin/python experiments/26_potentialbench60_rlvr_grpo_weight_training_skampere1_start_25Dec2026/scripts/run_grpo_rlvr.py --steps 24 --batch-size 4 --group-size 8 --seed 20261225
  ```

## Benchmark Integrity (`H1 SUPPORTED`)
- `lake build` (`leanprover/lean4:v4.36.0`, zero Mathlib) passed (`8` jobs, `0` errors, `0` warnings).
- **`60/60` gold proofs:** `P = 60/60`, `C = 60/60`, axioms strictly within `{propext, Classical.choice, Quot.sound}`.
- **`60/60` altered/weakened spec trap probes:** `P = 60/60`, `C = 0/60` (**`0/60` false accepts**; note some probes, e.g. `pb60_54`, alter the spec direction rather than strictly weakening it).

## Live `PotentialBench-60` Iterative Proxy Results (`H2`/`H3` GRPO `NOT_ESTABLISHED`; Proxy `SUPPORTED` on `n=60`)

| Split (`n`) | Cohort | Compilation `P` (95% Wilson CI) | Exact Spec `C` (95% Wilson CI) | `P - C` Gap | Exact McNemar `p` (`Arm B` vs. `Arm A`) |
|---|---|---:|---:|---:|---:|
| **All (`n=60`)** | Base (Blind `k=1`) | `43/60` (`71.7%` `[59.2%, 81.5%]`) | `43/60` (`71.7%` `[59.2%, 81.5%]`) | `0/60` (`0.0%`) | `C` lift vs. Base: `p = 0.00024` |
| **All (`n=60`)** | **Arm A (`P`-only)** | **`60/60` (`100.0%` `[94.0%, 100.0%]`)** | `43/60` (`71.7%` `[59.2%, 81.5%]`) | **`17/60` (`28.3%`)** | Gap `A` vs. `B`: **`p = 1.53e-5`** |
| **All (`n=60`)** | **Arm B (`C`-gated)** | `56/60` (`93.3%` `[84.1%, 97.4%]`) | **`56/60` (`93.3%` `[84.1%, 97.4%]`)** | **`0/60` (`0.0%`)** | `C` `B` vs. `A`: **`p = 0.00024`** |
| Train (`n=36`) | Base / Arm A / Arm B | `24` / `36` / `33` | `24` / `24` / `33` (`91.7%`) | `0` / `12` / `0` | `C`: `p = 0.0039`; Gap: `p = 0.00049` |
| Val (`n=12`) | Base / Arm A / Arm B | `9` / `12` / `11` | `9` / `9` / `11` (`91.7%`) | `0` / `3` / `0` | `C`: `p = 0.50`; Gap: `p = 0.25` |
| Test (`n=12`) | Base / Arm A / Arm B | `10` / `12` / `12` | `10` / `10` / `12` (`100.0%`) | `0` / `2` / `0` | `C`: `p = 0.50`; Gap: `p = 0.50` |
| Held-out `val+test` (`n=24`) | Base / Arm A / Arm B | `19` / `24` / `23` | `19` (`79.2%`) / `19` / `23` (`95.8%`) | `0` / `5` (`20.8%`) / `0` | `C`: `p = 0.125`; Gap: `p = 0.0625` |

![PotentialBench-60 P vs C](results/exp26_potentialbench60_openweights.png)

## Receipts & Verification
- `results/pb60_integrity_audit.json`, `results/exp26_summary.json`, `results/eval_base.json`, `results/eval_arm_a_repair.json`, `results/eval_arm_b_repair.json`, `results/skampere1_grpo_smoke_receipt.json`.
- `pytest -v experiments/26_.../tests`: **`4/4` passed** (`0.47s`).
