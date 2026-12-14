# Ideas

Unstarted proposals, one folder per idea: `experiments/ideas/<descriptive_setup>/` (no `_start_`/`_end_`). See the core research questions and application threads in the [top-level README](../../README.md#core-research-questions).

The initial proposals and Wave-4 follow-ups (`PotentialBench` compiler-assisted sweep and live adaptive LLM red-team oversight) have graduated into completed numbered experiments (`00`–`22`; see [experiments/README.md](../README.md)). Next-wave unstarted proposals:

- **RL-trained specification-gaming adversary on `PotentialBench` (`Exp 20` follow-up):** fine-tune an open-weights Lean prover under a `P`-only compiler reward to test whether RL optimization (unlike 0-shot prompting in Exp 20) induces `P - C > 0` specification weakening caught by the `C` master-implication harness.
- **Unblocked `Anarres` candidate-probe sampler replay (`Exp 01` follow-up):** rerun the offline `U(rho, H)` and `IGW` sampler replay once the `2,976` missing candidate-level probes are released.
- **High-horizon (`T >= 200`) live LLM red-team equalizer power check (`Exp 21` follow-up):** extend the `B=10` live LLM match horizon from `n=60` to `n=300` rounds to narrow the binomial CI around exact `0.3494`.
