# Experiment 22: Core-Lean Admissible Relaxations & Sequential Rademacher Potentials

**Status:** `COMPLETED` — **SUPPORTED** (`H1 = SUPPORTED`, `H2 = SUPPORTED`, `12-14-2026`)

- **Protocol:** [PROTOCOL.md](PROTOCOL.md)
- **Results:** [results.md](results.md)
- **Lean Module:** [AdmissibleRelaxations.lean](../../../lean/PotentialBasedGuarantees/AdmissibleRelaxations.lean) (`43 / 43` kernel-verified public theorems, pure core Lean `v4.36.0`, zero Mathlib)
- **Lake Project:** [lean/lakefile.toml](lean/lakefile.toml)
- **Verification Script:** [scripts/exp22_verify_and_mutate.py](scripts/exp22_verify_and_mutate.py) (`20 / 20` statement mutants killed, `0 / 1,000` Python tree bound violations)
- **Test Suite:** [tests/test_exp22.py](tests/test_exp22.py) (`6 / 6` passed)
- **Receipts:** [results/lean_check_audit.json](results/lean_check_audit.json), [results/mutation_audit.json](results/mutation_audit.json), [results/exp22_summary.json](results/exp22_summary.json), [results/exp22_relaxation_tightness.png](results/exp22_relaxation_tightness.png)
