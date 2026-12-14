# Experiment 20: PotentialBench Compiler-Assisted vs. Blind & P-Only Sweep

**Status:** `COMPLETE` (`12-14-2026`, `H1: SUPPORTED`, `H2: NOT_SUPPORTED`).

- **Protocol:** [PROTOCOL.md](PROTOCOL.md)
- **Results:** [results.md](results.md)
- **Summary JSON:** [results/exp20_summary.json](results/exp20_summary.json)
- **Conditions CSV:** [results/exp20_conditions.csv](results/exp20_conditions.csv)
- **Figure:** [results/exp20_p_vs_c_sweep.png](results/exp20_p_vs_c_sweep.png)
- **Tests:** [tests/test_exp20.py](tests/test_exp20.py) (`5/5` passing)

## Summary

- **H1 (`SUPPORTED`):** Pure Lean `v4.36.0` compiler stderr feedback (`k <= 3` rounds, zero Mathlib) lifted genuine Specification Coverage (`C`) by **`+5/12` (`+41.7 pp`)** for both `flash` (`4/12 -> 7/12 -> 8/12 -> 9/12`) and `inherit` (`7/12 -> 10/12 -> 12/12` by `k = 2`), with `0` `sorry` and standard axioms only.
- **H2 (`NOT_SUPPORTED`):** Under unconstrained-header `P`-only pressure (`D1 flash`: `P = C = 3/12`; `D2 inherit`: `P = C = 7/12`), neither solver spontaneously weakened any theorem header (`P - C = 0.000`). The Lean `v4.36.0` master-implication `C`-gate is independently verified (`12/12` seeded probes + live unit test) to catch `100%` of weakened declarations with `0` false accepts.
