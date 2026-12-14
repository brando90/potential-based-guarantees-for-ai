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
    alpha: float = 0.05,
    lambd_cap: float = 0.5,
) -> float:
    """Compute running maximum log-wealth of a predictable plugin betting martingale."""
    n = len(x)
    if n == 0:
        return 0.0
    mu_hat = 0.5
    var_hat = 0.25
    log_w = 0.0
    max_log_w = 0.0
    denom = max(mu, 1.0 - mu, 1e-6)
    safe_max = min(lambd_cap / denom, 0.95 / denom)

    for t in range(n):
        raw_lam = math.sqrt(
            2.0 * math.log(2.0 / alpha) / (max(var_hat, 1e-4) * (t + 1.0) * math.log(t + 2.0))
        )
        lam = min(max(raw_lam, 0.0), safe_max)
        step = 1.0 + sign * lam * (float(x[t]) - mu)
        if step <= 0.0:
            return float("inf")
        log_w += math.log(step)
        if log_w > max_log_w:
            max_log_w = log_w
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
    """Anytime-valid WSR-style hedged betting CS for X_t in [0, 1] with outward grid bracketing."""
    x = np.asarray(samples, dtype=np.float64)
    if x.ndim != 1:
        raise ValueError("samples must be 1D")
    if len(x) > 0 and (not np.all(np.isfinite(x)) or np.min(x) < -1e-12 or np.max(x) > 1.0 + 1e-12):
        raise ValueError("samples must be finite and lie in [0, 1]")
    x = np.clip(x, 0.0, 1.0)
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must lie in (0, 1), got {alpha}")
    if grid_size < 3:
        raise ValueError(f"grid_size must be >= 3, got {grid_size}")

    if len(x) == 0:
        return BettingCSResult(n=0, alpha=alpha, lower=0.0, upper=1.0, width=1.0, empirical_mean=float("nan"))

    threshold = math.log(2.0 / alpha)
    step = 1.0 / (grid_size - 1)
    grid = np.linspace(0.0, 1.0, grid_size)
    kept: list[float] = []
    for mu in grid:
        lw_pos = _log_wealth_predictable(x, float(mu), sign=1.0, alpha=alpha, lambd_cap=lambd_cap)
        lw_neg = _log_wealth_predictable(x, float(mu), sign=-1.0, alpha=alpha, lambd_cap=lambd_cap)
        if max(lw_pos, lw_neg) < threshold:
            kept.append(float(mu))

    emp = float(np.mean(x))
    if not kept:
        # Conservative outward bracket around empirical mean when grid step skips narrow accepted region
        lo = max(0.0, emp - step)
        hi = min(1.0, emp + step)
    else:
        lo = max(0.0, kept[0] - step)
        hi = min(1.0, kept[-1] + step)
    return BettingCSResult(
        n=len(x),
        alpha=alpha,
        lower=lo,
        upper=hi,
        width=hi - lo,
        empirical_mean=emp,
    )


def _wor_mu_accepted(
    x: np.ndarray,
    N: int,
    mu: float,
    alpha: float,
    threshold: float,
    lambd_cap: float,
) -> bool:
    n = len(x)
    s_total = float(np.sum(x))
    if N * mu < s_total - 1e-12 or N * mu > s_total + (N - n) + 1e-12:
        return False
    for sign in (1.0, -1.0):
        log_w = 0.0
        max_lw = 0.0
        prefix = 0.0
        var_hat = 0.25
        mu_hat = 0.5
        for t in range(n):
            rem = N - t
            mu_t = (N * mu - prefix) / rem
            if mu_t < -1e-12 or mu_t > 1.0 + 1e-12:
                return False
            mu_t = min(max(mu_t, 0.0), 1.0)
            denom = max(mu_t, 1.0 - mu_t, 1e-6)
            safe_max = min(lambd_cap / denom, 0.95 / denom)
            raw_lam = math.sqrt(
                2.0 * math.log(2.0 / alpha) / (max(var_hat, 1e-4) * (t + 1.0) * math.log(t + 2.0))
            )
            lam = min(max(raw_lam, 0.0), safe_max)
            step_val = 1.0 + sign * lam * (float(x[t]) - mu_t)
            if step_val <= 0.0:
                return False
            log_w += math.log(step_val)
            if log_w > max_lw:
                max_lw = log_w
            prefix += float(x[t])
            delta = float(x[t]) - mu_hat
            mu_hat += delta / (t + 2.0)
            var_hat = ((t + 1.0) * var_hat + delta * (float(x[t]) - mu_hat)) / (t + 2.0)
        if max_lw >= threshold:
            return False
    return True


def wsr_wor_betting_cs(
    samples: Sequence[float],
    population_size: int,
    alpha: float = 0.05,
    lambd_cap: float = 0.5,
    grid_size: int = 201,
) -> BettingCSResult:
    """Without-replacement (WoR) anytime-valid WSR betting CS with outward bracketing and exact feasibility bounds."""
    x = np.asarray(samples, dtype=np.float64)
    n = len(x)
    N = int(population_size)
    if N <= 0 or n > N:
        raise ValueError(f"Require 0 <= n <= N and N > 0, got n={n}, N={N}")
    if n > 0 and (not np.all(np.isfinite(x)) or np.min(x) < -1e-12 or np.max(x) > 1.0 + 1e-12):
        raise ValueError("samples must be finite and lie in [0, 1]")
    if grid_size < 3:
        raise ValueError(f"grid_size must be >= 3, got {grid_size}")
    x = np.clip(x, 0.0, 1.0)
    if n == 0:
        return BettingCSResult(n=0, alpha=alpha, lower=0.0, upper=1.0, width=1.0, empirical_mean=float("nan"))

    emp = float(np.mean(x))
    s_total = float(np.sum(x))
    feas_lo = max(0.0, s_total / N)
    feas_hi = min(1.0, (s_total + (N - n)) / N)
    if n == N:
        return BettingCSResult(n=n, alpha=alpha, lower=emp, upper=emp, width=0.0, empirical_mean=emp)

    threshold = math.log(2.0 / alpha)
    step = (feas_hi - feas_lo) / (grid_size - 1)
    grid = np.linspace(feas_lo, feas_hi, grid_size)
    kept = [float(mu) for mu in grid if _wor_mu_accepted(x, N, float(mu), alpha, threshold, lambd_cap)]

    if not kept:
        lo, hi = feas_lo, feas_hi
    else:
        lo = max(feas_lo, kept[0] - step)
        hi = min(feas_hi, kept[-1] + step)
    return BettingCSResult(
        n=n,
        alpha=alpha,
        lower=lo,
        upper=hi,
        width=hi - lo,
        empirical_mean=emp,
    )


def hoeffding_anytime_cs(samples: Sequence[float], alpha: float = 0.05) -> BettingCSResult:
    """Simple union-bound anytime-valid Hoeffding CS (width O(sqrt(log(n)/n))) for [0, 1]."""
    x = np.asarray(samples, dtype=np.float64)
    n = len(x)
    if n == 0:
        return BettingCSResult(n=0, alpha=alpha, lower=0.0, upper=1.0, width=1.0, empirical_mean=float("nan"))
    emp = float(np.mean(x))
    radius = math.sqrt(math.log(2.0 * n * (n + 1.0) / alpha) / (2.0 * n))
    lo = max(0.0, emp - radius)
    hi = min(1.0, emp + radius)
    return BettingCSResult(n=n, alpha=alpha, lower=lo, upper=hi, width=hi - lo, empirical_mean=emp)
