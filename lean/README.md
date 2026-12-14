# Lean 4 formalization

Lean 4 (`v4.36.0`) formalization of potential-function and individual-sequence guarantees, planned to use models' strength at math and Lean 4 for drafting and repair, with the Lean kernel as the final check.

Planned targets:

1. **Cover (1965) potential-function lemma:** if a mistake bound $\phi$ changes by at most $1/n$ when one label is flipped and $\mathbb{E}\phi \ge 1/2$ under fair coin-flip labels, then some algorithm makes at most $\phi$ mistakes on every binary sequence.
2. **Regret bounds** for prediction with expert advice (Hedge / multiplicative weights) and the minimax value as a potential over remaining rounds.
3. **Relaxations** (sequential Rademacher complexity, admissible relaxations) as upper bounds on the minimax value.

Build:

```bash
cd lean && lake build
```

Status: the library currently contains only a placeholder module with no theorems. Nothing here has been proved yet.
