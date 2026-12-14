# Experiment index

**Doc link:** <https://github.com/brando90/potential-based-guarantees-for-ai/blob/main/experiments/README.md>

Each new study goes in `experiments/NN_<descriptive_setup>_start_<DDMonYYYY>/` on `main`, starting at `01_`; unstarted proposals go in [`ideas/`](ideas/). Add a row here in the same commit as any new folder. (`00_` is reserved for this preliminary numerical check.)

| Experiment | Setup | Status |
|---|---|---|
| [`00_cover_lemma_check_start_14Dec2026`](00_cover_lemma_check_start_14Dec2026/README.md) | Exhaustive numerical check of the Cover (1965) identity $\mu_A(y)=\phi(y)+\tfrac12-\mathbb E\phi$ for $n\le 10$, imbalance and constant potentials; deterministic absolute loss compared with the randomized expected mistake fraction | Complete (`12-14-2026`): identity holds to floating-point error; numerically checked, Lean pending |
