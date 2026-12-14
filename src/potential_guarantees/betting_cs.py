"""Anytime-valid betting confidence sequences (Waudby-Smith & Ramdas, 2024)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np


@dataclass(frozen=True)
class BettingCSResult:
    """Anytime-valid confidence interval [lower, upper] at significance level alpha."""

    n: int
    alpha: float
    lower: float
    upper: float
    width: float
    empirical_mean: float


def _log_wealth_predictable(
    x: np.ndarray,
    mu: float,
    sign: float,
    lambd_cap: float = 0.5,
) -> float:
    """Compute running maximum log-wealth of a predictable plugin betting martingale.

    For bounded observations X_t in [0, 1] with conditional mean mu, the wealth factor
    1 + sign * lambda_t * (X_t - mu) is non-negative when lambda_t in [0, 1 / max(mu, 1-mu)].
    We use a variance-adaptive predictable bet capped safely below the bankruptcy boundary.
    """
    n = len(x)
    if n == 0:
        return 0.0
    mu_hat = 0.5
    var_hat = 0.25
    log_w = 0.0
    max_log_w = 0.0
    # Safe cap so 1 + sign * lam * (X_t - mu) > 0 for all X_t in [0, 1]
    denom = max(mu, 1.0 - mu, 1e-6)
    safe_max = min(lambd_cap / denom, 0.95 / denom)

    for t in range(n):
        # Predictable bet using only observations strictly before t
        raw_lam = math.sqrt(2.0 * math.log(2.0 / 0.05) / (max(var_hat, 1e-4) * (t + 1.0) * math.log(t + 2.0)))
        lam = min(max(raw_lam, 0.0), safe_max)
        step = 1.0 + sign * lam * (float(x[t]) - mu)
        if step <= 0.0:
            return -float("inf")
        log_w += math.log(step)
        if log_w > max_log_w:
            max_log_w = log_w
        # Online update of empirical mean and regularized variance
        delta = float(x[t]) - mu_hat
        mu_hat += delta / (t + 2.0)
        var_hat = ((t + 1.0) * var_hat + delta * (float(x[t]) - mu_hat)) / (t + 2.0)
    return max_log_w


def wsr_betting_cs(
    samples: Sequence[float],
    alpha: float = 0.05,
    lambd_cap: float = 0.5,
    grid_size: int = 201,
) -> BettingCSResult:
    """Anytime-valid WSR-style hedged betting confidence sequence for X_t in [0, 1]."""
    x = np.asarray(samples, dtype=np.float64)
    if x.ndim != 1:
        raise ValueError("samples must be 1D")
    if len(x) > 0 and (np.min(x) < -1e-12 or np.max(x) > 1.0 + 1e-12):
        raise ValueError("samples must lie in [0, 1]")
    x = np.clip(x, 0.0, 1.0)
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must lie in (0, 1), got {alpha}")

    if len(x) == 0:
        return BettingCSResult(n=0, alpha=alpha, lower=0.0, upper=1.0, width=1.0, empirical_mean=float("nan"))

    threshold = math.log(2.0 / alpha)
    grid = np.linspace(0.0, 1.0, grid_size)
    kept: list[float] = []
    for mu in grid:
        lw_pos = _log_wealth_predictable(x, float(mu), sign=1.0, lambd_cap=lambd_cap)
        lw_neg = _log_wealth_predictable(x, float(mu), sign=-1.0, lambd_cap=lambd_cap)
        if max(lw_pos, lw_neg) < threshold:
            kept.append(float(mu))

    if not kept:
        emp = float(np.mean(x))
        return BettingCSResult(n=len(x), alpha=alpha, lower=emp, upper=emp, width=0.0, empirical_mean=emp)
    lo, hi = kept[0], kept[-1]
    return BettingCSResult(
        n=len(x),
        alpha=alpha,
        lower=lo,
        upper=hi,
        width=hi - lo,
        empirical_mean=float(np.mean(x)),
    )


def wsr_wor_betting_cs(
    samples: Sequence[float],
    population_size: int,
    alpha: float = 0.05,
    lambd_cap: float = 0.5,
    grid_size: int = 201,
) -> BettingCSResult:
    """Without-replacement (WoR) anytime-valid WSR betting CS for a finite population of size N."""
    x = np.asarray(samples, dtype=np.float64)
    n = len(x)
    N = int(population_size)
    if N <= 0 or n > N:
        raise ValueError(f"Require 0 <= n <= N and N > 0, got n={n}, N={N}")
    if n > 0 and (np.min(x) < -1e-12 or np.max(x) > 1.0 + 1e-12):
        raise ValueError("samples must lie in [0, 1]")
    x = np.clip(x, 0.0, 1.0)
    if n == 0:
        return BettingCSResult(n=0, alpha=alpha, lower=0.0, upper=1.0, width=1.0, empirical_mean=float("nan"))

    threshold = math.log(2.0 / alpha)
    grid = np.linspace(0.0, 1.0, grid_size)
    kept: list[float] = []
    for mu in grid:
        # Check deterministic feasibility first: sum(x) <= N*mu <= sum(x) + (N - n)
        s_total = float(np.sum(x))
        if N * mu < s_total - 1e-12 or N * mu > s_total + (N - n) + 1e-12:
            continue
        # Running conditional mean mu_t = (N*mu - sum_{i<t} x_i) / (N - t)
        rejected = False
        for sign in (1.0, -1.0):
            log_w = 0.0
            max_lw = 0.0
            prefix = 0.0
            var_hat = 0.25
            mu_hat = 0.5
            for t in range(n):
                rem = N - t
                mu_t = (N * float(mu) - prefix) / rem
                if mu_t < -1e-12 or mu_t > 1.0 + 1e-12:
                    rejected = True
                    break
                mu_t = min(max(mu_t, 0.0), 1.0)
                denom = max(mu_t, 1.0 - mu_t, 1e-6)
                safe_max = min(lambd_cap / denom, 0.95 / denom)
                raw_lam = math.sqrt(
                    2.0 * math.log(2.0 / alpha) / (max(var_hat, 1e-4) * (t + 1.0) * math.log(t + 2.0))
                )
                lam = min(max(raw_lam, 0.0), safe_max)
                step = 1.0 + sign * lam * (float(x[t]) - mu_t)
                if step <= 0.0:
                    rejected = True
                    break
                log_w += math.log(step)
                if log_w > max_lw:
                    max_lw = log_w
                prefix += float(x[t])
                delta = float(x[t]) - mu_hat
                mu_hat += delta / (t + 2.0)
                var_hat = ((t + 1.0) * var_hat + delta * (float(x[t]) - mu_hat)) / (t + 2.0)
            if rejected or max_lw >= threshold:
                rejected = True
                break
        if not rejected:
            kept.append(float(mu))

    if not kept:
        emp = float(np.mean(x))
        return BettingCSResult(n=n, alpha=alpha, lower=emp, upper=emp, width=0.0, empirical_mean=emp)
    lo, hi = kept[0], kept[-1]
    return BettingCSResult(
        n=n,
        alpha=alpha,
        lower=lo,
        upper=hi,
        width=hi - lo,
        empirical_mean=float(np.mean(x)),
    )


def hoeffding_anytime_cs(samples: Sequence[float], alpha: float = 0.05) -> BettingCSResult:
    """Simple union-bound anytime-valid Hoeffding CS (width O(sqrt(log(n)/n))) for [0, 1]."""
    x = np.asarray(samples, dtype=np.float64)
    n = len(x)
    if n == 0:
        return BettingCSResult(n=0, alpha=alpha, lower=0.0, upper=1.0, width=1.0, empirical_mean=float("nan"))
    emp = float(np.mean(x))
    # Union bound over t >= 1 with alpha_t = alpha / (t * (t + 1)) -> sum alpha_t = alpha
    radius = math.sqrt(math.log(2.0 * n * (n + 1.0) / alpha) / (2.0 * n))
    lo = max(0.0, emp - radius)
    hi = min(1.0, emp + radius)
    return BettingCSResult(n=n, alpha=alpha, lower=lo, upper=hi, width=hi - lo, empirical_mean=emp)
