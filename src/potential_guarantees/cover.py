"""Cover (1965) potential-function predictors and finite-horizon admissibility checks."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from typing import Callable, Sequence

import numpy as np


@dataclass(frozen=True)
class CoverRunResult:
    """Result of running Cover's (1965) potential-function predictor on a binary sequence."""

    n: int
    expected_mistakes: float
    expected_mistake_rate: float
    bound_rate: float
    slack: float
    violated: bool
    probabilities: tuple[float, ...]


def cover_expectation_floor(phi_values: Sequence[float | Fraction]) -> Fraction:
    """Return the exact fair-coin expectation E[phi(Y)] over all 2^n binary sequences.

    Parameters
    ----------
    phi_values:
        Sequence of length 2^n indexed by integer bitmask of y in {0, 1}^n.
    """
    m = len(phi_values)
    if m == 0 or (m & (m - 1)) != 0:
        raise ValueError(f"phi_values length must be a power of 2, got {m}")
    total = sum(
        (v if isinstance(v, Fraction) else Fraction(v).limit_denominator(10**9))
        for v in phi_values
    )
    return total / Fraction(m, 1)


def cover_lipschitz_check(
    phi_values: Sequence[float | Fraction],
    n: int,
    tol: float = 1e-12,
) -> tuple[bool, float]:
    """Check Cover's 1/n Hamming-1 stability condition on {0, 1}^n.

    Returns ``(is_stable, max_step)`` where ``is_stable`` holds iff every
    single-bit flip changes ``phi`` by at most ``1/n + tol``.
    """
    if len(phi_values) != (1 << n):
        raise ValueError(f"Expected 2^{n}={1 << n} values, got {len(phi_values)}")
    limit = (1.0 / n) + tol
    max_step = 0.0
    for mask in range(1 << n):
        v0 = float(phi_values[mask])
        for bit in range(n):
            nbr = mask ^ (1 << bit)
            if nbr > mask:
                step = abs(v0 - float(phi_values[nbr]))
                if step > max_step:
                    max_step = step
    return (max_step <= limit), max_step


def cover_symmetric_potential_table(
    n: int,
    phi_of_k: Callable[[int], float],
) -> np.ndarray:
    """Compute exact backward-DP Cover potential table V[t, s] for symmetric phi(sum y).

    ``V[t, s]`` is the expected terminal mistake-rate allowance ``E[phi(s + Bin(n - t, 1/2))]``
    after observing ``t`` labels with ``s`` ones.
    """
    if n <= 0:
        raise ValueError(f"n must be positive, got {n}")
    v = np.zeros((n + 1, n + 1), dtype=np.float64)
    for k in range(n + 1):
        v[n, k] = float(phi_of_k(k))
    for t in range(n - 1, -1, -1):
        for s in range(t + 1):
            v[t, s] = 0.5 * (v[t + 1, s] + v[t + 1, s + 1])
    return v


def run_cover_symmetric(
    labels: Sequence[int],
    phi_of_k: Callable[[int], float],
    tol: float = 1e-12,
) -> CoverRunResult:
    """Run Cover's (1965) randomized potential predictor for a symmetric mistake bound.

    At step ``t`` with running sum ``s``, Cover's predictor plays ``1`` with probability
        ``p_t = clip(0.5 + (n / 2) * (V[t + 1, s] - V[t + 1, s + 1]), 0, 1)``.
    For any 1/n-Lipschitz bound ``phi`` with fair-coin expectation ``E[phi(Y)] >= 1/2``,
    the exact expected mistake rate ``(1/n) sum_t (y_t (1 - p_t) + (1 - y_t) p_t)``
    satisfies ``expected_mistake_rate <= phi(sum y)`` on EVERY sequence ``y in {0, 1}^n``.
    """
    y = [int(v) for v in labels]
    n = len(y)
    if n == 0:
        raise ValueError("labels must be non-empty")
    if any(v not in (0, 1) for v in y):
        raise ValueError("labels must be binary (0 or 1)")

    v = cover_symmetric_potential_table(n, phi_of_k)
    s = 0
    exp_mistakes = 0.0
    probs: list[float] = []
    for t, yt in enumerate(y):
        p_one = 0.5 + 0.5 * n * (v[t + 1, s] - v[t + 1, s + 1])
        p_one = min(max(float(p_one), 0.0), 1.0)
        probs.append(p_one)
        exp_mistakes += (1.0 - p_one) if yt == 1 else p_one
        s += yt

    rate = exp_mistakes / n
    bound = float(phi_of_k(s))
    slack = bound - rate
    return CoverRunResult(
        n=n,
        expected_mistakes=exp_mistakes,
        expected_mistake_rate=rate,
        bound_rate=bound,
        slack=slack,
        violated=(rate > bound + tol),
        probabilities=tuple(probs),
    )


def piecewise_cover_symmetric(
    labels: Sequence[int],
    split_idx: int,
    phi_left: Callable[[int], float],
    phi_right: Callable[[int], float],
    tol: float = 1e-12,
) -> tuple[CoverRunResult, CoverRunResult, float, float]:
    """Run a 2-partition piecewise Cover predictor split at ``split_idx``.

    Returns ``(left_res, right_res, combined_expected_mistake_rate, combined_bound_rate)``.
    """
    y = [int(v) for v in labels]
    n = len(y)
    if not (0 < split_idx < n):
        raise ValueError(f"split_idx must satisfy 0 < split_idx < {n}, got {split_idx}")
    left = run_cover_symmetric(y[:split_idx], phi_left, tol=tol)
    right = run_cover_symmetric(y[split_idx:], phi_right, tol=tol)
    combined_rate = (left.expected_mistakes + right.expected_mistakes) / n
    combined_bound = (split_idx * left.bound_rate + (n - split_idx) * right.bound_rate) / n
    return left, right, combined_rate, combined_bound
