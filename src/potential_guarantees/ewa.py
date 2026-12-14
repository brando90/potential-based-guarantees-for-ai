"""Exponentially Weighted Average (EWA), Hedge, and fixed-share/discounted variants."""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np


def _logsumexp(a: np.ndarray) -> float:
    m = float(np.max(a))
    return m + math.log(float(np.sum(np.exp(a - m))))


def _softmax_neg(scores: np.ndarray) -> np.ndarray:
    shifted = scores - np.min(scores)
    w = np.exp(-shifted)
    return w / np.sum(w)


class Hedge:
    """Standard Hedge (multiplicative weights) for bounded losses in [0, 1]."""

    def __init__(self, n_experts: int, eta: float | None = None, horizon: int | None = None) -> None:
        if n_experts <= 0:
            raise ValueError(f"n_experts must be positive, got {n_experts}")
        self.n_experts = int(n_experts)
        if eta is None:
            if horizon is None or horizon <= 0:
                raise ValueError("Provide either eta or a positive horizon T")
            eta = math.sqrt(8.0 * math.log(max(self.n_experts, 2)) / horizon)
        if eta <= 0:
            raise ValueError(f"eta must be positive, got {eta}")
        self.eta = float(eta)
        self.cum_losses = np.zeros(self.n_experts, dtype=np.float64)
        self.rounds = 0
        self.learner_loss = 0.0

    def weights(self) -> np.ndarray:
        return _softmax_neg(self.eta * self.cum_losses)

    def update(self, losses: Sequence[float]) -> float:
        ell = np.asarray(losses, dtype=np.float64)
        if ell.shape != (self.n_experts,):
            raise ValueError(f"Expected losses of shape ({self.n_experts},), got {ell.shape}")
        w = self.weights()
        step_loss = float(np.dot(w, ell))
        self.learner_loss += step_loss
        self.cum_losses += ell
        self.rounds += 1
        return step_loss

    def regret(self) -> float:
        return self.learner_loss - float(np.min(self.cum_losses))

    def regret_bound(self, horizon: int | None = None) -> float:
        """Hoeffding-lemma worst-case regret bound: ln(K)/eta + eta*T/8."""
        t = self.rounds if horizon is None else int(horizon)
        return (math.log(self.n_experts) / self.eta) + (self.eta * t / 8.0)


class MixableEWA(Hedge):
    """Exp-concave / mixable EWA for bounded squared loss on [0, 1] (requires 0 < eta <= 0.5)."""

    def __init__(self, n_experts: int, eta: float = 0.5) -> None:
        if not (0.0 < eta <= 0.5):
            raise ValueError(
                f"Squared loss on [0, 1] is 0.5-exp-concave; require 0 < eta <= 0.5, got {eta}"
            )
        super().__init__(n_experts=n_experts, eta=eta)
        self._non_mixable_updates = 0

    def update(self, losses: Sequence[float]) -> float:
        self._non_mixable_updates += 1
        return super().update(losses)

    def update_squared_loss(self, expert_preds: Sequence[float], target: float) -> float:
        """Predict weighted average p_t = <w_t, f_t> and incur squared loss (p_t - y_t)^2."""
        f = np.asarray(expert_preds, dtype=np.float64)
        if f.shape != (self.n_experts,):
            raise ValueError(f"Expected expert_preds of shape ({self.n_experts},), got {f.shape}")
        if np.any(f < 0.0) or np.any(f > 1.0) or not (0.0 <= float(target) <= 1.0):
            raise ValueError("expert_preds and target must lie in [0, 1] for 0.5-exp-concavity")
        w = self.weights()
        pred = float(np.dot(w, f))
        step_loss = (pred - float(target)) ** 2
        expert_losses = (f - float(target)) ** 2
        self.learner_loss += step_loss
        self.cum_losses += expert_losses
        self.rounds += 1
        return step_loss

    def mixable_regret_bound(self) -> float:
        """Constant regret bound ln(K) / eta for 0.5-exp-concave squared loss on [0, 1]."""
        if self._non_mixable_updates > 0:
            raise RuntimeError(
                "mixable_regret_bound() is invalid after linear update(); use update_squared_loss() only"
            )
        return math.log(self.n_experts) / self.eta


class DiscountedHedge:
    """Log-space fixed-share / discounted Hedge (numerically stable for arbitrary eta and T)."""

    def __init__(
        self,
        n_experts: int,
        eta: float,
        alpha: float = 0.05,
        discount: float = 1.0,
    ) -> None:
        if n_experts <= 0:
            raise ValueError(f"n_experts must be positive, got {n_experts}")
        if eta <= 0.0:
            raise ValueError(f"eta must be positive, got {eta}")
        if not (0.0 <= alpha < 1.0):
            raise ValueError(f"alpha must lie in [0, 1), got {alpha}")
        if not (0.0 < discount <= 1.0):
            raise ValueError(f"discount must lie in (0, 1], got {discount}")
        self.n_experts = int(n_experts)
        self.eta = float(eta)
        self.alpha = float(alpha)
        self.discount = float(discount)
        self._log_weights = np.full(self.n_experts, -math.log(self.n_experts), dtype=np.float64)
        self.cum_losses = np.zeros(self.n_experts, dtype=np.float64)
        self.learner_loss = 0.0
        self.rounds = 0

    def weights(self) -> np.ndarray:
        shifted = self._log_weights - float(np.max(self._log_weights))
        w = np.exp(shifted)
        return w / float(np.sum(w))

    def update(self, losses: Sequence[float]) -> float:
        ell = np.asarray(losses, dtype=np.float64)
        if ell.shape != (self.n_experts,):
            raise ValueError(f"Expected losses of shape ({self.n_experts},), got {ell.shape}")
        w = self.weights()
        step_loss = float(np.dot(w, ell))
        self.learner_loss += step_loss
        self.cum_losses += ell
        self.rounds += 1

        # Log-space exponential tilt + optional discounting + fixed-share mixing
        log_tilted = self._log_weights - self.eta * ell
        if self.discount < 1.0:
            log_tilted = self.discount * log_tilted
        log_tilted = log_tilted - _logsumexp(log_tilted)
        if self.alpha == 0.0:
            self._log_weights = log_tilted
        else:
            log_a = math.log(1.0 - self.alpha) + log_tilted
            log_b = math.log(self.alpha / self.n_experts)
            self._log_weights = np.logaddexp(log_a, log_b)
            self._log_weights = self._log_weights - _logsumexp(self._log_weights)
        return step_loss
