"""Adversarial bandits (Exp3), Inverse Gap Weighting (IGW / SquareCB), and equalizer bounds."""

from __future__ import annotations

import math
from fractions import Fraction
from typing import Sequence

import numpy as np


class Exp3:
    """Adversarial multi-armed bandit Exp3 for bounded losses in [0, 1]."""

    def __init__(
        self,
        n_arms: int,
        gamma: float = 0.05,
        eta: float | None = None,
        horizon: int | None = None,
    ) -> None:
        if n_arms <= 0:
            raise ValueError(f"n_arms must be positive, got {n_arms}")
        if not (0.0 <= gamma < 1.0):
            raise ValueError(f"gamma must lie in [0, 1), got {gamma}")
        self.n_arms = int(n_arms)
        self.gamma = float(gamma)
        if eta is None:
            if horizon is None or horizon <= 0:
                eta = math.sqrt(2.0 * math.log(max(self.n_arms, 2)) / (self.n_arms * 100.0))
            else:
                eta = math.sqrt(2.0 * math.log(max(self.n_arms, 2)) / (self.n_arms * horizon))
        if eta <= 0:
            raise ValueError(f"eta must be positive, got {eta}")
        self.eta = float(eta)
        self.est_cum_losses = np.zeros(self.n_arms, dtype=np.float64)
        self.rounds = 0

    def probabilities(self) -> np.ndarray:
        shifted = self.eta * self.est_cum_losses
        shifted -= np.min(shifted)
        w = np.exp(-shifted)
        w /= np.sum(w)
        return (1.0 - self.gamma) * w + (self.gamma / self.n_arms)

    def select_arm(self, rng: np.random.Generator) -> tuple[int, float]:
        p = self.probabilities()
        arm = int(rng.choice(self.n_arms, p=p))
        return arm, float(p[arm])

    def update(self, arm: int, loss: float, prob: float | None = None) -> None:
        if not (0 <= arm < self.n_arms):
            raise ValueError(f"Invalid arm index {arm}")
        p = float(self.probabilities()[arm]) if prob is None else float(prob)
        if p <= 0.0:
            raise ValueError("Selection probability must be positive")
        self.est_cum_losses[arm] += float(loss) / p
        self.rounds += 1

    def regret_bound(self, horizon: int | None = None) -> float:
        """Standard Exp3 expected regret upper bound sqrt(2 * T * K * ln(K))."""
        t = self.rounds if horizon is None else int(horizon)
        return math.sqrt(2.0 * t * self.n_arms * math.log(max(self.n_arms, 2)))


def igw_probabilities(
    predicted_losses: Sequence[float],
    gamma: float,
    floor: float = 0.0,
) -> np.ndarray:
    """Compute Inverse Gap Weighting (SquareCB) action probabilities.

    For K arms with predicted losses ell_hat and best arm a* = argmin ell_hat:
        p_a = 1 / (K + gamma * (ell_hat_a - ell_hat_{a*}))   for a != a*
        p_{a*} = 1 - sum_{a != a*} p_a
    Optionally mixes with a uniform exploration floor in [0, 1).
    """
    ell = np.asarray(predicted_losses, dtype=np.float64)
    k = len(ell)
    if k == 0:
        raise ValueError("predicted_losses must be non-empty")
    if gamma < 0.0:
        raise ValueError(f"gamma must be non-negative, got {gamma}")
    if not (0.0 <= floor < 1.0):
        raise ValueError(f"floor must lie in [0, 1), got {floor}")

    best = int(np.argmin(ell))
    gaps = np.maximum(ell - ell[best], 0.0)
    p = np.zeros(k, dtype=np.float64)
    for a in range(k):
        if a != best:
            p[a] = 1.0 / (k + gamma * gaps[a])
    p[best] = max(0.0, 1.0 - float(np.sum(p)))
    p /= np.sum(p)
    if floor > 0.0:
        p = (1.0 - floor) * p + (floor / k)
    return p


class IGW:
    """Stateful Inverse Gap Weighting (SquareCB) wrapper."""

    def __init__(self, n_arms: int, gamma: float = 10.0, floor: float = 0.0) -> None:
        self.n_arms = int(n_arms)
        self.gamma = float(gamma)
        self.floor = float(floor)

    def probabilities(self, predicted_losses: Sequence[float]) -> np.ndarray:
        if len(predicted_losses) != self.n_arms:
            raise ValueError(f"Expected {self.n_arms} losses, got {len(predicted_losses)}")
        return igw_probabilities(predicted_losses, gamma=self.gamma, floor=self.floor)

    def select_arm(self, predicted_losses: Sequence[float], rng: np.random.Generator) -> tuple[int, float]:
        p = self.probabilities(predicted_losses)
        arm = int(rng.choice(self.n_arms, p=p))
        return arm, float(p[arm])


def minimax_equalizer_miss_prob(n_total: int, n_bad: int, n_queries: int) -> Fraction:
    """Exact without-replacement hypergeometric miss probability C(N-B, q) / C(N, q)."""
    if n_total <= 0 or n_bad < 0 or n_queries < 0 or n_bad > n_total or n_queries > n_total:
        raise ValueError(f"Invalid parameters: N={n_total}, B={n_bad}, q={n_queries}")
    if n_queries > n_total - n_bad:
        return Fraction(0, 1)
    return Fraction(math.comb(n_total - n_bad, n_queries), math.comb(n_total, n_queries))
