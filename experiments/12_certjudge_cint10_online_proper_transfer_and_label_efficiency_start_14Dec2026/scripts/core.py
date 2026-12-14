"""Core mathematical primitives for Experiment 12:
Online Proper-Score Judge Transfer and Label-Efficient Selection vs. Correlation.

Implements:
- Exact expected normalized Ranked Probability Score (nRPS) in [0, 1]
- Cross-Entropy (CE), Total Variation Distance (TVD), MAE, mean bias
- Pearson, Spearman, Kendall rank correlations on expected scores
- Affine / temperature recalibration grid (G = 15 maps on the 6-class simplex)
- Exponential Weights Algorithm (EWA, eta = 0.5) with uniform or prior-tilted weights
- Label-free per-item forecast diversity (for disagreement-weighted querying)
- Task-clustered bootstrap 95% CIs (2,000 draws, seed = 20261214)
- Holm-Bonferroni multiplicity correction
"""
from __future__ import annotations

from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.stats import kendalltau, pearsonr, spearmanr

SEED_DEFAULT = 20261214
BOOT_DRAWS_DEFAULT = 2000
CE_EPS = 1e-6


def expected_scores(probs: np.ndarray) -> np.ndarray:
    """Expected score E[r] on {0, ..., K-1} along axis=-1."""
    K = probs.shape[-1]
    grid = np.arange(K, dtype=np.float64)
    return np.tensordot(probs, grid, axes=([-1], [0]))


def nrps_matrix(forecasts: np.ndarray, targets: np.ndarray) -> np.ndarray:
    """Per-item, per-judge expected nRPS in [0, 1].

    Args:
        forecasts: shape (T, N, K), simplex along axis=-1
        targets: shape (T, K), empirical rating distribution along axis=-1
    Returns:
        losses: shape (T, N)
    """
    Fq = np.cumsum(forecasts, axis=-1)[:, :, :-1]  # (T, N, K-1)
    Fy = np.cumsum(targets, axis=-1)[:, :-1]  # (T, K-1)
    var_y = np.mean(Fy * (1.0 - Fy), axis=-1)  # (T,)
    sq_err = np.mean((Fq - Fy[:, None, :]) ** 2, axis=-1)  # (T, N)
    return sq_err + var_y[:, None]


def nrps_single(p: np.ndarray, targets: np.ndarray) -> np.ndarray:
    """Per-item expected nRPS for a single forecast array p of shape (T, K)."""
    Fp = np.cumsum(p, axis=-1)[:, :-1]
    Fy = np.cumsum(targets, axis=-1)[:, :-1]
    var_y = np.mean(Fy * (1.0 - Fy), axis=-1)
    sq_err = np.mean((Fp - Fy) ** 2, axis=-1)
    return sq_err + var_y


def ce_matrix(forecasts: np.ndarray, targets: np.ndarray, eps: float = CE_EPS) -> np.ndarray:
    """Per-item, per-judge Cross-Entropy -sum_k y_k log(clip(q_k, eps, 1))."""
    q = np.clip(forecasts, eps, 1.0)
    q = q / np.sum(q, axis=-1, keepdims=True)
    return -np.sum(targets[:, None, :] * np.log(q), axis=-1)


def tvd_matrix(forecasts: np.ndarray, targets: np.ndarray) -> np.ndarray:
    """Per-item, per-judge Total Variation Distance 0.5 * sum_k |q_k - y_k|."""
    return 0.5 * np.sum(np.abs(forecasts - targets[:, None, :]), axis=-1)


def mae_matrix(forecasts: np.ndarray, targets: np.ndarray) -> np.ndarray:
    """Per-item, per-judge MAE |E[q] - E[y]|."""
    eq = expected_scores(forecasts)  # (T, N)
    ey = expected_scores(targets)  # (T,)
    return np.abs(eq - ey[:, None])


def bias_matrix(forecasts: np.ndarray, targets: np.ndarray) -> np.ndarray:
    """Per-item, per-judge signed bias E[q] - E[y]."""
    eq = expected_scores(forecasts)  # (T, N)
    ey = expected_scores(targets)  # (T,)
    return eq - ey[:, None]


def safe_corr(x: np.ndarray, y: np.ndarray, kind: str) -> float:
    """Compute Pearson, Spearman, or Kendall correlation; return 0.0 if degenerate."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if x.size < 3 or np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return 0.0
    if kind == "pearson":
        val = float(pearsonr(x, y)[0])
    elif kind == "spearman":
        val = float(spearmanr(x, y)[0])
    elif kind == "kendall":
        val = float(kendalltau(x, y)[0])
    else:
        raise ValueError(f"Unknown correlation kind: {kind}")
    return 0.0 if np.isnan(val) else val


def vectorized_pearson(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Vectorized Pearson correlation between each column of X (T, N) and y (T,)."""
    Xc = X - np.mean(X, axis=0, keepdims=True)
    yc = y - np.mean(y)
    denom = np.sqrt(np.sum(Xc * Xc, axis=0) * np.sum(yc * yc))
    out = np.zeros(X.shape[1], dtype=np.float64)
    valid = denom > 1e-12
    if np.any(valid):
        out[valid] = (Xc[:, valid].T @ yc) / denom[valid]
    return np.where(np.isnan(out), 0.0, out)


def vectorized_spearman(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Vectorized Spearman correlation between each column of X (T, N) and y (T,)."""
    from scipy.stats import rankdata

    Xr = rankdata(X, axis=0, method="average")
    yr = rankdata(y, method="average")
    return vectorized_pearson(Xr, yr)


def diversity_per_item(forecasts: np.ndarray, weights: Optional[np.ndarray] = None) -> np.ndarray:
    """Label-free per-item forecast diversity D_t(w) = (1/(K-1)) sum_i w_i ||F(q_i) - F(p(w))||^2."""
    T, N, _ = forecasts.shape
    if weights is None:
        weights = np.full(N, 1.0 / N, dtype=np.float64)
    Fq = np.cumsum(forecasts, axis=-1)[:, :, :-1]  # (T, N, K-1)
    Fbar = np.tensordot(Fq, weights, axes=([1], [0]))  # (T, K-1)
    diff_sq = np.mean((Fq - Fbar[:, None, :]) ** 2, axis=-1)  # (T, N)
    return diff_sq @ weights  # (T,)


# --- Affine / Temperature Recalibration Grid (G = 15) ---

RECAL_TEMPS: Tuple[float, ...] = (0.6, 1.0, 1.6)
RECAL_SHIFTS: Tuple[float, ...] = (-0.8, -0.4, 0.0, 0.4, 0.8)


def build_recalibrator_grid(
    temps: Sequence[float] = RECAL_TEMPS,
    shifts: Sequence[float] = RECAL_SHIFTS,
) -> List[Tuple[float, float, str]]:
    """Return list of (tau, delta, name) recalibrator specifications (default G = 15)."""
    grid = []
    for tau in temps:
        for delta in shifts:
            name = f"tau{tau:.1f}_d{delta:+.1f}"
            grid.append((float(tau), float(delta), name))
    return grid


def apply_recalibrator(
    forecasts: np.ndarray,
    tau: float,
    delta: float,
    eps: float = 1e-6,
) -> np.ndarray:
    """Apply simplex-preserving temperature + linear score-tilt recalibration.

    For (tau=1.0, delta=0.0), returns exact copy of `forecasts`.
    Otherwise: log p_k = (1 / tau) * log(clip(q_k, eps, 1)) + delta * (k - (K-1)/2),
    followed by stabilized softmax.
    """
    if abs(tau - 1.0) < 1e-12 and abs(delta) < 1e-12:
        return forecasts.copy()
    K = forecasts.shape[-1]
    center = 0.5 * (K - 1)
    k_vec = np.arange(K, dtype=np.float64) - center
    q = np.clip(forecasts, eps, 1.0)
    logits = (1.0 / tau) * np.log(q) + delta * k_vec
    logits = logits - np.max(logits, axis=-1, keepdims=True)
    e = np.exp(logits)
    return e / np.sum(e, axis=-1, keepdims=True)


def expand_judge_recalibrator_panel(
    forecasts: np.ndarray,
    judge_names: Sequence[str],
    grid: Optional[List[Tuple[float, float, str]]] = None,
) -> Tuple[np.ndarray, List[str], List[int]]:
    """Expand (T, N, K) forecasts into (T, N*G, K) judge x recalibrator experts.

    Returns:
        expanded_forecasts: shape (T, N*G, K)
        expert_names: length N*G
        parent_judge_idx: length N*G mapping each expert back to its base judge index
    """
    if grid is None:
        grid = build_recalibrator_grid()
    T, N, K = forecasts.shape
    G = len(grid)
    out = np.empty((T, N * G, K), dtype=np.float64)
    names: List[str] = []
    parents: List[int] = []
    col = 0
    for j in range(N):
        fj = forecasts[:, j, :]  # (T, K)
        for tau, delta, gname in grid:
            out[:, col, :] = apply_recalibrator(fj, tau=tau, delta=delta)
            names.append(f"{judge_names[j]}@@{gname}")
            parents.append(j)
            col += 1
    return out, names, parents


def run_ewa(
    forecasts: np.ndarray,
    targets: np.ndarray,
    eta: float = 0.5,
    order: Optional[Sequence[int]] = None,
    prior: Optional[np.ndarray] = None,
) -> Dict[str, object]:
    """Run deterministic pooled Exponential Weights Algorithm (EWA) along `order`.

    With prior pi_0 in Delta_M (default uniform 1/M):
        w_{t,i} proportional to pi_{0,i} * exp(-eta * sum_{s < t} l_{s,i}).
    Theoretical regret bound against expert i: (1/eta) * ln(1 / pi_{0,i}).
    For eta = 0.5 and uniform prior: 2 * ln(M).
    """
    T, M, K = forecasts.shape
    if order is None:
        idx = np.arange(T, dtype=np.int64)
    else:
        idx = np.asarray(order, dtype=np.int64)
    F_ord = forecasts[idx]
    Y_ord = targets[idx]

    if prior is None:
        log_prior = np.full(M, -np.log(float(M)), dtype=np.float64)
    else:
        pr = np.asarray(prior, dtype=np.float64)
        pr = pr / np.sum(pr)
        log_prior = np.log(np.clip(pr, 1e-15, 1.0))

    L_mat = nrps_matrix(F_ord, Y_ord)  # (T, M)
    cum_expert = np.zeros(M, dtype=np.float64)
    pool_losses = np.zeros(T, dtype=np.float64)
    pool_forecasts = np.zeros((T, K), dtype=np.float64)
    cum_best_curve = np.zeros(T, dtype=np.float64)
    mix_slacks = np.zeros(T, dtype=np.float64)

    Fy_all = np.cumsum(Y_ord, axis=-1)[:, :-1]
    var_y_all = np.mean(Fy_all * (1.0 - Fy_all), axis=-1)

    for t in range(T):
        logits = log_prior - eta * cum_expert
        logits -= np.max(logits)
        w = np.exp(logits)
        w /= np.sum(w)

        p_t = np.tensordot(w, F_ord[t], axes=([0], [0]))  # (K,)
        pool_forecasts[t] = p_t
        Fp = np.cumsum(p_t)[:-1]
        lp = float(np.mean((Fp - Fy_all[t]) ** 2)) + float(var_y_all[t])
        pool_losses[t] = lp

        lhs = float(np.sum(w * np.exp(-eta * L_mat[t])))
        rhs = float(np.exp(-eta * lp))
        mix_slacks[t] = lhs - rhs

        cum_expert += L_mat[t]
        cum_best_curve[t] = float(np.min(cum_expert))

    cum_pool_curve = np.cumsum(pool_losses)
    reg_curve = cum_pool_curve - cum_best_curve
    best_idx = int(np.argmin(cum_expert))
    best_prior_bound = float((1.0 / eta) * (-log_prior[best_idx]))
    uniform_bound = float((1.0 / eta) * np.log(float(M)))

    return {
        "eta": float(eta),
        "M": int(M),
        "pool_losses": pool_losses,
        "pool_forecasts": pool_forecasts,
        "cum_pool_curve": cum_pool_curve,
        "cum_best_curve": cum_best_curve,
        "reg_curve": reg_curve,
        "cum_regret": float(reg_curve[-1]),
        "per_item_regret": float(reg_curve[-1] / T),
        "mean_pool_nrps": float(np.mean(pool_losses)),
        "best_single_nrps": float(cum_best_curve[-1] / T),
        "best_expert_idx": best_idx,
        "uniform_bound": uniform_bound,
        "prior_bound_at_best": best_prior_bound,
        "max_mixability_slack": float(np.max(mix_slacks)),
        "bound_violated": bool(reg_curve[-1] > best_prior_bound + 1e-9),
    }


def task_cluster_bootstrap_ci(
    values: np.ndarray,
    tasks: Sequence[str],
    n_draws: int = BOOT_DRAWS_DEFAULT,
    seed: int = SEED_DEFAULT,
) -> Dict[str, float]:
    """Task-clustered bootstrap 95% CI and two-sided p-value for mean(values)."""
    vals = np.asarray(values, dtype=np.float64)
    uniq_tasks = sorted(set(tasks))
    task_to_idx = [np.array([i for i, t in enumerate(tasks) if t == u], dtype=np.int64) for u in uniq_tasks]
    n_tasks = len(uniq_tasks)
    task_sums = np.array([np.sum(vals[ix]) for ix in task_to_idx], dtype=np.float64)
    task_lens = np.array([len(ix) for ix in task_to_idx], dtype=np.float64)

    rng = np.random.default_rng(seed)
    draws = rng.integers(0, n_tasks, size=(n_draws, n_tasks))
    boot_means = np.sum(task_sums[draws], axis=1) / np.sum(task_lens[draws], axis=1)

    point = float(np.mean(vals))
    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    p_pos = float(np.mean(boot_means >= 0.0))
    p_neg = float(np.mean(boot_means <= 0.0))
    p_two = float(min(1.0, 2.0 * min(p_pos, p_neg)))
    return {
        "mean": point,
        "ci_lo": float(lo),
        "ci_hi": float(hi),
        "p_two_sided": p_two,
        "n_items": int(len(vals)),
        "n_tasks": int(n_tasks),
        "draws": int(n_draws),
    }


def holm_bonferroni(p_values: Sequence[float]) -> List[float]:
    """Holm-Bonferroni step-down adjusted p-values (preserving input order)."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(p_values), key=lambda x: x[1])
    adj = [0.0] * m
    running_max = 0.0
    for rank, (orig_idx, p) in enumerate(indexed):
        val = min(1.0, float(p) * (m - rank))
        running_max = max(running_max, val)
        adj[orig_idx] = running_max
    return adj
