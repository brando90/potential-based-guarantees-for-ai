"""Cover (1965) potential-function predictors and finite-horizon admissibility checks."""

from __future__ import annotations

import math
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


def _to_exact_fraction(v: float | int | Fraction) -> Fraction:
    if isinstance(v, Fraction):
        return v
    if isinstance(v, bool):
        raise ValueError("Boolean values are not valid numeric potential values")
    fv = float(v)
    if not math.isfinite(fv):
        raise ValueError(f"Potential value must be finite, got {v}")
    return Fraction(fv)


def _validate_binary_labels(labels: Sequence[int]) -> list[int]:
    if len(labels) == 0:
        raise ValueError("labels must be non-empty")
    out: list[int] = []
    for v in labels:
        if isinstance(v, bool) or not isinstance(v, (int, np.integer)):
            raise ValueError(f"labels must be integer 0 or 1, got {v!r} ({type(v).__name__})")
        iv = int(v)
        if iv not in (0, 1):
            raise ValueError(f"labels must be binary (0 or 1), got {iv}")
        out.append(iv)
    return out


def cover_expectation_floor(phi_values: Sequence[float | Fraction]) -> Fraction:
    """Return the exact fair-coin expectation E[phi(Y)] over all 2^n binary sequences."""
    m = len(phi_values)
    if m == 0 or (m & (m - 1)) != 0:
        raise ValueError(f"phi_values length must be a power of 2, got {m}")
    total = sum((_to_exact_fraction(v) for v in phi_values), Fraction(0, 1))
    return total / Fraction(m, 1)


def cover_lipschitz_check(
    phi_values: Sequence[float | Fraction],
    n: int,
    tol: float = 1e-12,
) -> tuple[bool, float]:
    """Check Cover's 1/n Hamming-1 stability condition on {0, 1}^n."""
    if n <= 0:
        raise ValueError(f"n must be positive, got {n}")
    if len(phi_values) != (1 << n):
        raise ValueError(f"Expected 2^{n}={1 << n} values, got {len(phi_values)}")
    vals = [float(_to_exact_fraction(v)) for v in phi_values]
    limit = (1.0 / n) + tol
    max_step = 0.0
    for mask in range(1 << n):
        v0 = vals[mask]
        for bit in range(n):
            nbr = mask ^ (1 << bit)
            if nbr > mask:
                step = abs(v0 - vals[nbr])
                if step > max_step:
                    max_step = step
    return (max_step <= limit), max_step


def cover_symmetric_potential_table(
    n: int,
    phi_of_k: Callable[[int], float],
) -> np.ndarray:
    """Compute exact backward-DP Cover potential table V[t, s] for symmetric phi(sum y)."""
    if n <= 0:
        raise ValueError(f"n must be positive, got {n}")
    v = np.zeros((n + 1, n + 1), dtype=np.float64)
    for k in range(n + 1):
        val = float(phi_of_k(k))
        if not math.isfinite(val):
            raise ValueError(f"phi_of_k({k}) must be finite, got {val}")
        v[n, k] = val
    for t in range(n - 1, -1, -1):
        for s in range(t + 1):
            v[t, s] = 0.5 * (v[t + 1, s] + v[t + 1, s + 1])
    return v


def run_cover_symmetric(
    labels: Sequence[int],
    phi_of_k: Callable[[int], float],
    tol: float = 1e-12,
) -> CoverRunResult:
    """Run Cover's (1965) randomized potential predictor for a symmetric mistake bound."""
    y = _validate_binary_labels(labels)
    n = len(y)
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
    """Run a 2-partition piecewise Cover predictor split at ``split_idx``."""
    y = _validate_binary_labels(labels)
    n = len(y)
    if not (0 < split_idx < n):
        raise ValueError(f"split_idx must satisfy 0 < split_idx < {n}, got {split_idx}")
    left = run_cover_symmetric(y[:split_idx], phi_left, tol=tol)
    right = run_cover_symmetric(y[split_idx:], phi_right, tol=tol)
    combined_rate = (left.expected_mistakes + right.expected_mistakes) / n
    combined_bound = (split_idx * left.bound_rate + (n - split_idx) * right.bound_rate) / n
    return left, right, combined_rate, combined_bound
