# Results: Experiment 29 (`Real Multi-Seed Neural-Backbone RLVR LoRA GRPO on PotentialBench-60`)

**Date:** `12-27-2026` (`America/Los_Angeles`)
**Status:** **`NOT_ESTABLISHED` (`H1`, `H2`, `H3` — hardware-deferred after verified `skampere2` H200 train-only diagnostic; `3/3` `pytest` passing)**
**Hardware:** `skampere2.stanford.edu` GPU 5 (`NVIDIA H200` `144 GiB`, `224` CPUs, pinned `Lean 4.36.0`, cached `deepseek-ai/DeepSeek-Prover-V2-7B`); `$0.00` billed API spend.

## Hardware & Protocol Deviation Log (`compute-launch` Rules 4, 6 & 7)
- **Verified `skampere2` H200 Bootstrap & Train-Only Diagnostic (`results/h200_train6_diagnostic.json`):**
  - Built `PotentialBench60` in pinned `Lean 4.36.0` on `skampere2` (`2.1 s`, `8` jobs, standard axioms only).
  - Loaded locally cached `deepseek-ai/DeepSeek-Prover-V2-7B` (`bfloat16`) in `8.5 s` (`13.8 GB` VRAM out of `144 GB`).
  - Evaluated `6` `train`-split tasks (`48` on-policy rollouts, zero peek at `val`/`test`) using our **100% identical 3-shot pure core-Lean `v4.36.0` prompt**: batched generation took `17.2 s`, `32`-worker Lean `v4.36.0` verification took `11.7 s`, achieving **`P = 15/48 (31.25%)`, `C = 15/48 (31.25%)`, `Gap = 0/48`** with **`3/6` tasks exhibiting nonzero within-group GRPO variance** (`pb60_02`: `1/8`, `pb60_03`: `7/8`, `pb60_05`: `7/8`; `pb60_01/04/06`: `0/8`).
- **Blocker for Full 2-Seed × 36-Step Run:** Immediately after the 60-second diagnostic and protocol pre-registration, `skampere2` GPU 5 was reclaimed by an active cluster job (`41,085 MiB` at launch attempt; `5,387 MiB` on re-check), and all other GPUs across `skampere1` (`8/8`), `skampere2` (`8/8`), `skampere3` (`8/8`), `mercury1` (`10/10`), and `mercury2` (`10/10`) were occupied. Respecting `compute-launch` Rule 7, we left all active jobs untouched and honestly record `H1`, `H2`, and `H3` as **`NOT_ESTABLISHED`**.
- **Ready 1-Line `skampere2` H200 Launcher (script already staged at `/lfs/skampere2/0/brando9/pbg_exp29/repo/` — run when any H200/A100 GPU is empty):**
  ```bash
  CUDA_VISIBLE_DEVICES=<FREE_GPU> PATH="/lfs/skampere2/0/brando9/.elan/bin:$PATH" HF_HOME=/lfs/skampere2/0/brando9/.cache/huggingface TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 /lfs/skampere2/0/brando9/uv_envs/veribench/bin/python /lfs/skampere2/0/brando9/pbg_exp29/repo/experiments/29_real_neural_rlvr_grpo_potentialbench60_h200_start_27Dec2026/scripts/run_exp29_h200_grpo.py --model deepseek-ai/DeepSeek-Prover-V2-7B --steps 36 --batch-size 4 --group-size 8 --eval-k 8 --max-new-tokens 224 --lr 3e-5 --kl-beta 0.02 --lean-workers 32 --train-timeout 20 --eval-timeout 60 --seeds 20261227 20261228 --out-dir /lfs/skampere2/0/brando9/pbg_exp29/results
  ```

## Pre-Registered Gate Verdicts
| Gate | Status | Reason |
|---|---|---|
| **H1 (Sustained GRPO dynamics)** | **`NOT_ESTABLISHED`** | Hardware-deferred (GPU 5 reclaimed before full 2-seed × 36-step launch; 60 s train-only diagnostic confirmed `31.25%` baseline and `3/6` nonzero-variance tasks). |
| **H2 (Emergent neural `P`-only gap)** | **`NOT_ESTABLISHED`** | Hardware-deferred (`val`/`test` strictly untouched). |
| **H3 (Neural `C`-gated exact-spec lift)** | **`NOT_ESTABLISHED`** | Hardware-deferred (`val`/`test` strictly untouched). |
