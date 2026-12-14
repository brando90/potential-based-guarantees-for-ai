"""Core mathematical primitives for Experiment 07 (Mixture of Judges: E1 & E2).

Implements:
- Exact expected normalized Ranked Probability Score (nRPS) in [0, 1]
- Exact ambiguity / diversity decomposition (T5)
- Exponential Weights Algorithm (EWA) and uniform pool (T1, T4)
- Exact convex simplex QP solver for hindsight optimal mixture (FISTA + SLSQP)
- Task-clustered bootstrap 95% CIs (2,000 draws, deterministic seed)
- Holm-Bonferroni multiple-testing correction
"""
from __future__ import annotations

from typing import Callable, Dict, List, Sequence, Tuple

import numpy as np
from scipy.optimize import minimize


def _cum_indicator_matrix(K: int) -> np.ndarray:
    """Matrix I of shape (K, K-1) where I[r, k] = 1{r <= k}."""
    return np.triu(np.ones((K, K - 1), dtype=np.float64))


def nrps_matrix(forecasts: np.ndarray, targets: np.ndarray) -> np.ndarray:
    """Compute per-item, per-judge expected nRPS in [0, 1].

    Args:
        forecasts: shape (T, N, K), simplex along axis=-1
        targets: shape (T, K), empirical rating distribution along axis=-1
    Returns:
        losses: shape (T, N)
    """
    T, N, K = forecasts.shape
    Fq = np.cumsum(forecasts, axis=-1)[:, :, :-1]  # (T, N, K-1)
    I = _cum_indicator_matrix(K)  # (K, K-1)
    # Expected nRPS over r ~ targets[t]:
    # sum_r y[t, r] * (1/(K-1)) * sum_k (Fq[t, i, k] - I[r, k])^2
    # Expand: mean_k Fq^2 - 2 mean_k (Fq * Fy) + sum_r y[t, r] * mean_k I[r, k]^2
    # where Fy[t, k] = sum_r y[t, r] * I[r, k] = cumsum(y)[t, k]
    Fy = np.cumsum(targets, axis=-1)[:, :-1]  # (T, K-1)
    # Using bias-variance identity directly (exact to machine precision):
    # E_r ||Fq - I_r||^2 = ||Fq - Fy||^2 + E_r ||I_r - Fy||^2
    # Since I_r in {0,1}, Var(I_r)_k = Fy_k * (1 - Fy_k)
    var_y = np.mean(Fy * (1.0 - Fy), axis=-1)  # (T,)
    sq_err = np.mean((Fq - Fy[:, None, :]) ** 2, axis=-1)  # (T, N)
    return sq_err + var_y[:, None]


def nrps_pool(forecasts: np.ndarray, targets: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Per-item expected nRPS of linear pool p_t(w) = sum_i w_i q_{t,i}.

    Args:
        forecasts: shape (T, N, K)
        targets: shape (T, K)
        weights: shape (N,) or (T, N), simplex along last axis
    Returns:
        losses: shape (T,)
    """
    K = forecasts.shape[-1]
    if weights.ndim == 1:
        p = np.tensordot(forecasts, weights, axes=([1], [0]))  # (T, K)
    else:
        p = np.einsum("tn,tnk->tk", weights, forecasts)  # (T, K)
    Fp = np.cumsum(p, axis=-1)[:, :-1]
    Fy = np.cumsum(targets, axis=-1)[:, :-1]
    var_y = np.mean(Fy * (1.0 - Fy), axis=-1)
    sq_err = np.mean((Fp - Fy) ** 2, axis=-1)
    return sq_err + var_y


def diversity_per_item(forecasts: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Label-free per-item forecast diversity D_t(w) = (1/(K-1)) sum_i w_i ||F(q_i) - F(p(w))||^2.

    Args:
        forecasts: shape (T, N, K)
        weights: shape (N,) on simplex
    Returns:
        D_t: shape (T,)
    """
    Fq = np.cumsum(forecasts, axis=-1)[:, :, :-1]  # (T, N, K-1)
    Fbar = np.tensordot(Fq, weights, axes=([1], [0]))  # (T, K-1)
    diff_sq = np.mean((Fq - Fbar[:, None, :]) ** 2, axis=-1)  # (T, N)
    return diff_sq @ weights  # (T,)


def diversity_batch(forecasts: np.ndarray, W: np.ndarray) -> np.ndarray:
    """Vectorized label-free mean diversity D(w) for M weight vectors W of shape (M, N).

    Uses the exact identity:
        D(w) = sum_i w_i * (1/T) sum_t mean_k Fq[t,i,k]^2 - w^T G w
    where G[i, j] = (1/T) sum_t mean_k (Fq[t,i,k] * Fq[t,j,k]).
    """
    Fq = np.cumsum(forecasts, axis=-1)[:, :, :-1]  # (T, N, K-1)
    T, N, Km1 = Fq.shape
    X = Fq.transpose(1, 0, 2).reshape(N, T * Km1)  # (N, T*(K-1))
    G = (X @ X.T) / float(T * Km1)  # (N, N)
    diag = np.diag(G)  # (N,)
    # For each row w of W: w . diag - w^T G w
    term1 = W @ diag
    term2 = np.einsum("mi,ij,mj->m", W, G, W)
    return np.maximum(0.0, term1 - term2)


def project_simplex(v: np.ndarray) -> np.ndarray:
    """Euclidean projection onto the probability simplex {w >= 0, sum w = 1}."""
    n = v.shape[0]
    u = np.sort(v)[::-1]
    cssv = np.cumsum(u) - 1.0
    ind = np.arange(1, n + 1)
    cond = u - cssv / ind > 0
    rho = ind[cond][-1]
    theta = cssv[cond][-1] / float(rho)
    return np.maximum(v - theta, 0.0)


def solve_hindsight_mixture(forecasts: np.ndarray, targets: np.ndarray) -> Tuple[np.ndarray, float]:
    """Find exact hindsight optimal convex mixture w* in Delta_N minimizing mean nRPS.

    Minimizes (1/T) sum_t ||F(p_t(w)) - F(y_t)||^2 / (K-1) + const(y) over Delta_N.
    Uses FISTA with exact Lipschitz step size, cross-checked with SLSQP.
    """
    T, N, K = forecasts.shape
    Km1 = K - 1
    Fq = np.cumsum(forecasts, axis=-1)[:, :, :-1]  # (T, N, K-1)
    Fy = np.cumsum(targets, axis=-1)[:, :-1]  # (T, K-1)
    var_y = float(np.mean(Fy * (1.0 - Fy)))

    # Reshape into matrix A of shape (T*(K-1), N) and vector b of shape (T*(K-1),)
    A = Fq.transpose(0, 2, 1).reshape(T * Km1, N)
    b = Fy.reshape(T * Km1)
    scale = 1.0 / float(T * Km1)

    Q = (A.T @ A) * scale  # (N, N)
    c = (A.T @ b) * scale  # (N,)
    b_norm_sq = float(np.dot(b, b)) * scale

    def obj(w: np.ndarray) -> float:
        return float(w @ Q @ w - 2.0 * (c @ w) + b_norm_sq + var_y)

    def grad(w: np.ndarray) -> np.ndarray:
        return 2.0 * (Q @ w - c)

    # FISTA
    eigmax = float(np.linalg.eigvalsh(Q)[-1])
    L = max(2.0 * eigmax, 1e-12)
    step = 1.0 / L
    # Initialize at best single judge
    judge_losses = np.diag(Q) - 2.0 * c + b_norm_sq + var_y
    best_i = int(np.argmin(judge_losses))
    w = np.zeros(N, dtype=np.float64)
    w[best_i] = 1.0
    z = w.copy()
    t_fista = 1.0
    for _ in range(3000):
        w_next = project_simplex(z - step * grad(z))
        if np.linalg.norm(w_next - w, ord=1) < 1e-12:
            w = w_next
            break
        t_next = 0.5 * (1.0 + np.sqrt(1.0 + 4.0 * t_fista * t_fista))
        z = w_next + ((t_fista - 1.0) / t_next) * (w_next - w)
        w = w_next
        t_fista = t_next

    best_w = w
    best_val = obj(w)

    # Cross-check with SLSQP from uniform & best_w
    for w0 in [np.full(N, 1.0 / N), best_w]:
        res = minimize(
            obj,
            w0,
            jac=grad,
            method="SLSQP",
            bounds=[(0.0, 1.0)] * N,
            constraints={"type": "eq", "fun": lambda x: np.sum(x) - 1.0},
            options={"ftol": 1e-14, "maxiter": 500},
        )
        if res.success:
            wc = project_simplex(res.x)
            vc = obj(wc)
            if vc < best_val:
                best_val = vc
                best_w = wc

    return best_w, float(best_val)


def run_ewa(
    forecasts: np.ndarray,
    targets: np.ndarray,
    eta: float,
    order: Sequence[int],
) -> Dict[str, object]:
    """Run deterministic pooled Exponential Weights Algorithm along `order`."""
    idx = np.asarray(order, dtype=np.int64)
    F_ord = forecasts[idx]
    Y_ord = targets[idx]
    T, N, K = F_ord.shape

    L_mat = nrps_matrix(F_ord, Y_ord)  # (T, N)
    cum_expert = np.zeros(N, dtype=np.float64)
    weights_hist = np.zeros((T, N), dtype=np.float64)
    pool_losses = np.zeros(T, dtype=np.float64)
    cum_best_curve = np.zeros(T, dtype=np.float64)
    mix_slacks = np.zeros(T, dtype=np.float64)

    for t in range(T):
        # Stabilized softmax(-eta * cum_expert)
        logits = -eta * cum_expert
        logits -= np.max(logits)
        w = np.exp(logits)
        w /= np.sum(w)
        weights_hist[t] = w

        p_t = np.tensordot(w, F_ord[t], axes=([0], [0]))  # (K,)
        Fp = np.cumsum(p_t)[:-1]
        Fy = np.cumsum(Y_ord[t])[:-1]
        var_y = float(np.mean(Fy * (1.0 - Fy)))
        lp = float(np.mean((Fp - Fy) ** 2)) + var_y
        pool_losses[t] = lp

        # Mixability check: sum_i w_i exp(-eta * l_i) - exp(-eta * lp) <= 0 for eta <= 0.5
        lhs = float(np.sum(w * np.exp(-eta * L_mat[t])))
        rhs = float(np.exp(-eta * lp))
        mix_slacks[t] = lhs - rhs

        cum_expert += L_mat[t]
        cum_best_curve[t] = float(np.min(cum_expert))

    cum_pool_curve = np.cumsum(pool_losses)
    reg_curve = cum_pool_curve - cum_best_curve
    t_axis = np.arange(1, T + 1, dtype=np.float64)
    per_item_reg_curve = reg_curve / t_axis
    w_bar = np.mean(weights_hist, axis=0)

    return {
        "eta": float(eta),
        "pool_losses": pool_losses,
        "cum_pool_curve": cum_pool_curve,
        "cum_best_curve": cum_best_curve,
        "reg_curve": reg_curve,
        "per_item_reg_curve": per_item_reg_curve,
        "cum_regret": float(reg_curve[-1]),
        "per_item_regret": float(per_item_reg_curve[-1]),
        "mean_pool_nrps": float(np.mean(pool_losses)),
        "best_single_nrps": float(cum_best_curve[-1] / T),
        "w_bar": w_bar,
        "weights_hist": weights_hist,
        "max_mixability_slack": float(np.max(mix_slacks)),
    }


def run_uniform(forecasts: np.ndarray, targets: np.ndarray, order: Sequence[int]) -> Dict[str, object]:
    """Run fixed uniform linear pool w_i = 1/N along `order`."""
    idx = np.asarray(order, dtype=np.int64)
    F_ord = forecasts[idx]
    Y_ord = targets[idx]
    T, N, _ = F_ord.shape
    w = np.full(N, 1.0 / N, dtype=np.float64)
    L_mat = nrps_matrix(F_ord, Y_ord)
    pool_losses = nrps_pool(F_ord, Y_ord, w)
    cum_pool_curve = np.cumsum(pool_losses)
    cum_best_curve = np.min(np.cumsum(L_mat, axis=0), axis=1)
    reg_curve = cum_pool_curve - cum_best_curve
    t_axis = np.arange(1, T + 1, dtype=np.float64)
    return {
        "pool_losses": pool_losses,
        "cum_pool_curve": cum_pool_curve,
        "cum_best_curve": cum_best_curve,
        "reg_curve": reg_curve,
        "per_item_reg_curve": reg_curve / t_axis,
        "cum_regret": float(reg_curve[-1]),
        "per_item_regret": float(reg_curve[-1] / T),
        "mean_pool_nrps": float(np.mean(pool_losses)),
        "best_single_nrps": float(cum_best_curve[-1] / T),
        "w_bar": w,
    }


def first_t_eps(per_item_reg_curve: np.ndarray, eps: float) -> int | None:
    """First 1-indexed round t where per-item regret stays <= eps (or first hitting <= eps).

    Returns first t >= 1 such that per_item_reg_curve[s] <= eps for all s >= t-1
    (sustained convergence), or None if not achieved by T.
    """
    T = len(per_item_reg_curve)
    for t in range(T):
        if np.all(per_item_reg_curve[t:] <= eps):
            return t + 1
    return None


def task_cluster_bootstrap_indices(
    tasks: Sequence[str], n_draws: int = 2000, seed: int = 20261214
) -> List[np.ndarray]:
    """Pre-generate task-clustered bootstrap item index arrays."""
    rng = np.random.default_rng(seed)
    unique_tasks = sorted(set(tasks))
    task_to_idx = {t: np.array([i for i, x in enumerate(tasks) if x == t], dtype=np.int64) for t in unique_tasks}
    n_clusters = len(unique_tasks)
    draws: List[np.ndarray] = []
    for _ in range(n_draws):
        chosen = rng.integers(0, n_clusters, size=n_clusters)
        idx = np.concatenate([task_to_idx[unique_tasks[c]] for c in chosen])
        draws.append(idx)
    return draws


def bootstrap_ci_from_samples(samples: np.ndarray, alpha: float = 0.05) -> Tuple[float, float]:
    lo = float(np.quantile(samples, alpha / 2.0))
    hi = float(np.quantile(samples, 1.0 - alpha / 2.0))
    return lo, hi


def holm_bonferroni(p_values: Sequence[float]) -> List[float]:
    """Holm-Bonferroni step-down adjusted p-values."""
    m = len(p_values)
    order = np.argsort(p_values)
    adj = np.empty(m, dtype=np.float64)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, float(p_values[idx]) * (m - rank))
        running_max = max(running_max, val)
        adj[idx] = running_max
    return adj.tolist()
