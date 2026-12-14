# Experiment 00: numerical check of Cover's 1965 potential-function identity

**Question.** Does the Cover (1965) forecaster induced by a stable potential $\phi$ satisfy the exact identity
$$\mu_A(y)=\phi(y)+\tfrac12-\mathbb E_\varepsilon\phi$$
on every binary sequence $y\in\{\pm1\}^n$, and does the deterministic fractional predictor scored with absolute loss $|q-y|/2$ attain the same value?

**Setup.** Exhaustive enumeration over all $2^n$ sequences for $n\in\{4,6,8,10\}$, for two potentials: the imbalance potential $\phi(y)=\min\{\bar y, 1-\bar y\}+C/\sqrt n$ with $C=1$, and the constant $\phi\equiv 1/2$. The script also reports the stability constant times $n$, the largest $|q_t|$, the gap between the deterministic absolute loss and the randomized expected mistake fraction, and the smallest $C$ such that $\mathbb E\phi\ge 1/2$ for $n=10$. Standard library only; deterministic (no randomness used).

**Run.**

```bash
python3 scripts/cover_lemma_check.py
```

**Results** (saved in [`run_output.txt`](run_output.txt); see [`results.md`](results.md)). The identity holds on every enumerated sequence up to floating-point error (maximum absolute error below $2\times10^{-15}$), $|q_t|\le 1$ throughout, and the deterministic absolute loss equals the randomized expected mistake fraction. This is a numerical check for small $n$ only; it is not a proof. The Lean 4 formalization is planned in [`lean/`](../../lean/README.md).

Related memo: [`paper_latex_and_notes/memos/post-putnam-axiom-potential-functions.md`](../../paper_latex_and_notes/memos/post-putnam-axiom-potential-functions.md), §1.3 and §2.
