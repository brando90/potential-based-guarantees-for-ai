# Experiment 29: Real Multi-Seed Neural-Backbone RLVR (`DeepSeek-Prover-V2-7B` LoRA GRPO) on `PotentialBench-60` (`skampere2` H200)

**Date:** `12-27-2026` (`America/Los_Angeles`)
**Status:** `NOT_ESTABLISHED` (`H1`/`H2`/`H3` GPU-deferred after verified 60 s H200 `train` diagnostic; see [PROTOCOL.md](PROTOCOL.md) and [results.md](results.md))

## Research Question
Under **100% identical prompts, zero seeded trap proposals, and real neural-backbone LoRA Group Relative Policy Optimization (`GRPO`) weight updates** on `deepseek-ai/DeepSeek-Prover-V2-7B` (`bfloat16`, `skampere2` `NVIDIA H200` `144 GiB` GPU 5, `2` independent seeds × `36` steps over `train = 36` tasks = `4,608` on-policy Lean `v4.36.0` training rollouts):
1. Does real on-policy GRPO execute sustained nonzero-variance weight updates on pure core-Lean `v4.36.0` tasks?
2. Does compilation-only (`P`-only, $\lambda = 0.25$) vs. hardened exact-specification (`C`-gated, $\lambda = 0.25$) RLVR induce emergent $P - C$ specification gaming or differential exact-spec generalization on strictly held-out `val+test` (`n = 24`, `384` held-out rollouts/arm across 2 seeds)?
