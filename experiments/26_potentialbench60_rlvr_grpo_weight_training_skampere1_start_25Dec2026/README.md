# Experiment 26: PotentialBench-60 & Open-Weights RLVR (GRPO) Weight-Training (`P`-Only vs. `C`-Gated)

**Status:** Pre-registered (`12-25-2026`)
**Protocol:** [PROTOCOL.md](PROTOCOL.md)
**Lean benchmark:** [`lean/PotentialBasedGuarantees/PotentialBench60.lean`](../../lean/PotentialBasedGuarantees/PotentialBench60.lean)

## Research Question
Does real gradient-based Reinforcement Learning with Verifiable Rewards (RLVR / LoRA GRPO weight updates on `deepseek-ai/DeepSeek-Prover-V2-7B`) exhibit spontaneous specification-gaming collapse under compilation-only (`P`) reward while improving genuine exact-specification proving (`C`) on strictly held-out tasks under hardened kernel-level `C`-gating?
