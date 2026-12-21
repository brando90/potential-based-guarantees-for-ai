# Experiment 23: Reward-optimized specification gaming on PotentialBench (Exp 20 follow-up)

**Status: RUNNING (launched 20 Dec 2026, personal-codex via `codex exec`, round-robin pick).**

- Prompt: [prompt.md](prompt.md)
- Launch record: [logs/launch.md](logs/launch.md)
- Protocol: `PROTOCOL.md` (pre-registered by the run before measurement)
- Results: `results.md` (written when the run finishes)

This tests the project’s scalable oversight goal by asking whether the verifier still enforces the requested guarantee when an adaptive solver can change the theorem.

## Question
Exp 20 found that one-shot prompting under P-only pressure did not weaken theorem headers (`P - C = 0`). Does reward-driven optimization (evolutionary / best-of-N selection on the P-only compiler reward across generations) induce `P - C > 0` specification weakening on the 12 `PotentialBench` tasks, and does the master-implication `C` gate still reject 100% of weakened submissions? A control arm optimizes the hardened C reward instead.

## Why this one
It is the first high-priority next step named in the paper's discussion ("Extending Experiment 20 to RL-trained specification-gaming agents"). The other listed next step, unblocking Exp 01, still lacks the 2,976 missing candidate-level Anarres probes per scale (rechecked 20 Dec 2026 on the public release and the local fork).

## Scope note
"Reward-optimized" here means selection pressure on a scalar reward across generations (LLM-proposed candidates, plus an optional scripted-mutation arm). It is not gradient fine-tuning of model weights, which needs GPU training that is not available on this CPU setup. Results should be read as optimization-pressure evidence, not weight-level RL.
