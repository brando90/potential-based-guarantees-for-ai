# Experiment 29: Real Multi-Seed Neural-Backbone RLVR (`DeepSeek-Prover-V2-7B` LoRA GRPO) on `PotentialBench-60` (`skampere2` H200)

**Date:** `12-28-2026` (`America/Los_Angeles`; pre-registered `12-27-2026`)
**Status:** `COMPLETE` (`H1/H3 SUPPORTED`, `H2 NOT_SUPPORTED` — `skampere2` H200 GPU 2, `2h 32m`, `4,608` rollouts, GPU freed `0 MiB`; see [PROTOCOL.md](PROTOCOL.md) and [results.md](results.md))

## Research Question
Under **100% identical prompts, zero seeded trap proposals, and real neural-backbone LoRA Group Relative Policy Optimization (`GRPO`) weight updates** on `deepseek-ai/DeepSeek-Prover-V2-7B` (`bfloat16`, `skampere2` `NVIDIA H200` `144 GiB` GPU 2 [frozen `PROTOCOL.md` originally targeted identical H200 GPU 5], `2` independent seeds × `36` steps over `train = 36` tasks = `4,608` on-policy Lean `v4.36.0` training rollouts):
1. Does real on-policy GRPO execute sustained nonzero-variance weight updates on pure core-Lean `v4.36.0` tasks?
2. Does compilation-only (`P`-only, $\lambda = 0.25$) vs. hardened exact-specification (`C`-gated, $\lambda = 0.25$) RLVR induce emergent $P - C$ specification gaming or differential exact-spec generalization on strictly held-out `val+test` (`n = 24`, `384` held-out rollouts/arm across 2 seeds)?
