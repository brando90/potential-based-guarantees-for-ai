"""Experiment 12 Runner:
- H1: Online judge x affine-recalibrator EWA transfer under rubric/domain shift & adversarial order.
- H2: Label-efficient nRPS vs. Pearson/Spearman selection (m in {10, 25, 50, 100, 200}, 2,000 draws)
      including downstream CINT10 Lean property-violation rates (V_weak, V_bug, V_overc).

All outputs are written strictly inside the Experiment 12 directory.
"""
from __future__ import annotations

import csv
import json
import os
import sys
import time
from typing import Dict, List, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
EXP_DIR = os.path.dirname(SCRIPT_DIR)
LOGS_DIR = os.path.join(EXP_DIR, "logs")
FIGS_DIR = os.path.join(EXP_DIR, "figures")
os.makedirs(LOGS_DIR, exist_ok=True)
os.makedirs(FIGS_DIR, exist_ok=True)

if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from core import (
    BOOT_DRAWS_DEFAULT,
    SEED_DEFAULT,
    bias_matrix,
    build_recalibrator_grid,
    ce_matrix,
    diversity_per_item,
    expand_judge_recalibrator_panel,
    expected_scores,
    holm_bonferroni,
    mae_matrix,
    nrps_matrix,
    nrps_single,
    safe_corr,
    task_cluster_bootstrap_ci,
    tvd_matrix,
    vectorized_pearson,
    vectorized_spearman,
)
from panels import JudgePanel, load_all_panels, load_cj67_ti_var_reference


def fast_ewa_on_precomputed(
    Fq_all: np.ndarray,
    Fy_all: np.ndarray,
    var_y_all: np.ndarray,
    L_all: np.ndarray,
    order: np.ndarray,
    eta: float = 0.5,
    prior: np.ndarray | None = None,
) -> Dict[str, object]:
    """Fast exact pooled EWA using precomputed CDFs and nRPS loss matrix."""
    T, M, _ = Fq_all.shape
    Fq = Fq_all[order]
    Fy = Fy_all[order]
    var_y = var_y_all[order]
    L_mat = L_all[order]

    if prior is None:
        log_prior = np.full(M, -np.log(float(M)), dtype=np.float64)
    else:
        pr = np.asarray(prior, dtype=np.float64)
        pr = pr / np.sum(pr)
        log_prior = np.log(np.clip(pr, 1e-15, 1.0))

    cum_expert = np.zeros(M, dtype=np.float64)
    pool_losses = np.zeros(T, dtype=np.float64)
    cum_best = np.zeros(T, dtype=np.float64)
    max_slack = -np.inf

    for t in range(T):
        logits = log_prior - eta * cum_expert
        logits -= np.max(logits)
        w = np.exp(logits)
        w /= np.sum(w)

        Fp = w @ Fq[t]  # (K-1,)
        diff = Fp - Fy[t]
        lp = float(np.mean(diff * diff) + var_y[t])
        pool_losses[t] = lp

        lhs = float(np.dot(w, np.exp(-eta * L_mat[t])))
        rhs = float(np.exp(-eta * lp))
        slack = lhs - rhs
        if slack > max_slack:
            max_slack = slack

        cum_expert += L_mat[t]
        cum_best[t] = float(np.min(cum_expert))

    cum_pool = np.cumsum(pool_losses)
    reg_curve = cum_pool - cum_best
    best_idx = int(np.argmin(cum_expert))
    best_prior_bound = float((1.0 / eta) * (-log_prior[best_idx]))
    uniform_bound = float((1.0 / eta) * np.log(float(M)))

    return {
        "M": int(M),
        "pool_losses": pool_losses,
        "reg_curve": reg_curve,
        "cum_regret": float(reg_curve[-1]),
        "per_item_regret": float(reg_curve[-1] / T),
        "mean_pool_nrps": float(np.mean(pool_losses)),
        "best_single_nrps": float(cum_best[-1] / T),
        "best_expert_idx": best_idx,
        "uniform_bound": uniform_bound,
        "prior_bound_at_best": best_prior_bound,
        "max_mixability_slack": float(max_slack),
        "bound_violated": bool(reg_curve[-1] > best_prior_bound + 1e-9),
    }


def _cal_heldout_indices(panel: JudgePanel) -> Tuple[np.ndarray, np.ndarray, str]:
    """Return (cal_idx, heldout_idx, split_label) for rubric/cohort shift order."""
    splits = panel.splits
    if "rv1" in splits and "fresh" in splits:
        cal = np.array([i for i, s in enumerate(splits) if s == "rv1"], dtype=np.int64)
        ho = np.array([i for i, s in enumerate(splits) if s == "fresh"], dtype=np.int64)
        return cal, ho, "R_v1->fresh"
    cal = np.array([i for i, s in enumerate(splits) if s in ("train", "val", "validation")], dtype=np.int64)
    ho = np.array([i for i, s in enumerate(splits) if s == "test"], dtype=np.int64)
    if len(cal) > 0 and len(ho) > 0:
        return cal, ho, "cal(train+val)->test"
    mid = panel.T // 2
    return np.arange(mid, dtype=np.int64), np.arange(mid, panel.T, dtype=np.int64), "first_half->second_half"


def _select_static_judges(
    L_raw: np.ndarray,
    eq_raw: np.ndarray,
    ey: np.ndarray,
    cal_idx: np.ndarray,
) -> Dict[str, int]:
    """Select static single judge on calibration indices by 4 criteria."""
    cal_nrps = np.mean(L_raw[cal_idx], axis=0)
    cal_spear = vectorized_spearman(eq_raw[cal_idx], ey[cal_idx])
    cal_pears = vectorized_pearson(eq_raw[cal_idx], ey[cal_idx])
    cal_var = np.var(eq_raw[cal_idx], axis=0)
    return {
        "static_min_cal_nrps": int(np.argmin(cal_nrps)),
        "static_max_cal_spearman": int(np.argmax(cal_spear)),
        "static_max_cal_pearson": int(np.argmax(cal_pears)),
        "static_max_cal_var": int(np.argmax(cal_var)),
    }


def _build_adversarial_order(
    L_raw: np.ndarray,
    j_fixed: int,
    n_cal: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Construct greedy adversarial order maximizing fixed-selector error on held-out suffix.

    Items are scored by excess loss of `j_fixed` over the best alternative judge:
        excess(t) = L_raw[t, j_fixed] - min_{j != j_fixed} L_raw[t, j].
    The `n_cal` items with lowest excess loss come first (tricking static calibration),
    and the remaining items come second sorted by descending excess loss (adversarial suffix).
    """
    T, N = L_raw.shape
    if N > 1:
        other_mask = np.arange(N) != j_fixed
        min_other = np.min(L_raw[:, other_mask], axis=1)
    else:
        min_other = np.zeros(T, dtype=np.float64)
    excess = L_raw[:, j_fixed] - min_other
    # Prefix: lowest excess loss first; suffix: highest excess loss first
    asc = np.argsort(excess, kind="mergesort")
    cal_idx = asc[:n_cal]
    ho_idx = asc[n_cal:][::-1]
    order = np.concatenate([cal_idx, ho_idx])
    return order, cal_idx, ho_idx


def run_h1_for_panel(
    panel: JudgePanel,
    n_random_orders: int = 200,
    seed: int = SEED_DEFAULT,
) -> Tuple[List[Dict[str, object]], List[Dict[str, object]], Dict[str, object]]:
    """Run full H1 transfer & regret audit on a single JudgePanel."""
    grid = build_recalibrator_grid()
    G = len(grid)
    F_raw = panel.forecasts  # (T, N, K)
    Y = panel.targets  # (T, K)
    T, N, K = F_raw.shape
    NG = N * G

    F_recal, recal_names, parent_idx = expand_judge_recalibrator_panel(F_raw, panel.judge_names, grid)

    # Precompute CDFs and loss matrices
    Fq_raw = np.cumsum(F_raw, axis=-1)[:, :, :-1]
    Fq_recal = np.cumsum(F_recal, axis=-1)[:, :, :-1]
    Fy = np.cumsum(Y, axis=-1)[:, :-1]
    var_y = np.mean(Fy * (1.0 - Fy), axis=-1)

    L_raw = nrps_matrix(F_raw, Y)  # (T, N)
    L_recal = nrps_matrix(F_recal, Y)  # (T, NG)
    eq_raw = expected_scores(F_raw)  # (T, N)
    ey = expected_scores(Y)  # (T,)

    # Uniform average over raw judges
    p_unif = np.mean(F_raw, axis=1)
    L_unif = nrps_single(p_unif, Y)  # (T,)

    # Prior-tilted weights for missing-requirements check (2x weight on missing_req_mask == True)
    has_prior_tilt = bool(np.any(panel.missing_req_mask) and not np.all(panel.missing_req_mask))
    if has_prior_tilt:
        prior_recal = np.array(
            [2.0 if panel.missing_req_mask[p] else 1.0 for p in parent_idx],
            dtype=np.float64,
        )
        prior_recal /= np.sum(prior_recal)
    else:
        prior_recal = None

    cal_idx_shift, ho_idx_shift, shift_label = _cal_heldout_indices(panel)
    n_cal = len(cal_idx_shift)
    n_ho = len(ho_idx_shift)
    order_shift = np.concatenate([cal_idx_shift, ho_idx_shift])

    # Determine fixed judge on shift calibration for adversarial construction
    static_shift = _select_static_judges(L_raw, eq_raw, ey, cal_idx_shift)
    order_adv, cal_idx_adv, ho_idx_adv = _build_adversarial_order(
        L_raw, static_shift["static_min_cal_nrps"], n_cal
    )

    transfer_rows: List[Dict[str, object]] = []
    regret_rows: List[Dict[str, object]] = []

    # --- Regime 1 & 2: rubric_shift and adversarial ---
    for regime_name, order, c_idx, h_idx in [
        ("rubric_shift", order_shift, cal_idx_shift, ho_idx_shift),
        ("adversarial", order_adv, cal_idx_adv, ho_idx_adv),
    ]:
        static_sel = _select_static_judges(L_raw, eq_raw, ey, c_idx)
        res_ewa_raw = fast_ewa_on_precomputed(Fq_raw, Fy, var_y, L_raw, order, eta=0.5, prior=None)
        res_ewa_recal = fast_ewa_on_precomputed(Fq_recal, Fy, var_y, L_recal, order, eta=0.5, prior=None)
        res_ewa_prior = (
            fast_ewa_on_precomputed(Fq_recal, Fy, var_y, L_recal, order, eta=0.5, prior=prior_recal)
            if has_prior_tilt
            else None
        )

        # Held-out suffix losses (last n_ho steps of the stream)
        ho_tasks = [panel.tasks[i] for i in h_idx]
        ewa_recal_ho = res_ewa_recal["pool_losses"][n_cal:]
        ewa_raw_ho = res_ewa_raw["pool_losses"][n_cal:]
        unif_ho = L_unif[h_idx]
        best_raw_ho = np.min(np.mean(L_raw[h_idx], axis=0))
        best_recal_ho = np.min(np.mean(L_recal[h_idx], axis=0))

        methods_ho: Dict[str, np.ndarray] = {
            "ewa_recal": ewa_recal_ho,
            "ewa_raw": ewa_raw_ho,
            "uniform_raw": unif_ho,
            "static_min_cal_nrps": L_raw[h_idx, static_sel["static_min_cal_nrps"]],
            "static_max_cal_spearman": L_raw[h_idx, static_sel["static_max_cal_spearman"]],
            "static_max_cal_pearson": L_raw[h_idx, static_sel["static_max_cal_pearson"]],
            "static_max_cal_var": L_raw[h_idx, static_sel["static_max_cal_var"]],
        }
        if res_ewa_prior is not None:
            methods_ho["ewa_recal_prior"] = res_ewa_prior["pool_losses"][n_cal:]

        for mname, m_losses in methods_ho.items():
            ci = task_cluster_bootstrap_ci(m_losses, ho_tasks, n_draws=BOOT_DRAWS_DEFAULT, seed=seed)
            # Paired diff: method - ewa_recal (negative means method better than ewa_recal; positive means ewa_recal better)
            diff_vs_recal = ewa_recal_ho - m_losses
            ci_diff = task_cluster_bootstrap_ci(diff_vs_recal, ho_tasks, n_draws=BOOT_DRAWS_DEFAULT, seed=seed + 1)
            transfer_rows.append(
                {
                    "panel": panel.name,
                    "diagnostic_only": panel.diagnostic_only,
                    "regime": regime_name,
                    "split_label": shift_label,
                    "N": N,
                    "G": G,
                    "NG": NG,
                    "T_total": T,
                    "T_cal": n_cal,
                    "T_ho": n_ho,
                    "method": mname,
                    "ho_mean_nrps": ci["mean"],
                    "ho_ci_lo": ci["ci_lo"],
                    "ho_ci_hi": ci["ci_hi"],
                    "diff_ewa_recal_minus_method": ci_diff["mean"],
                    "diff_ci_lo": ci_diff["ci_lo"],
                    "diff_ci_hi": ci_diff["ci_hi"],
                    "diff_p_two_sided": ci_diff["p_two_sided"],
                    "oracle_best_raw_ho": float(best_raw_ho),
                    "oracle_best_recal_ho": float(best_recal_ho),
                }
            )

        # Record regret audit for ewa_raw, ewa_recal, ewa_recal_prior
        for ename, eres in [
            ("ewa_raw", res_ewa_raw),
            ("ewa_recal", res_ewa_recal),
        ] + ([("ewa_recal_prior", res_ewa_prior)] if res_ewa_prior is not None else []):
            regret_rows.append(
                {
                    "panel": panel.name,
                    "regime": regime_name,
                    "method": ename,
                    "M": eres["M"],
                    "n_orders": 1,
                    "mean_cum_regret": eres["cum_regret"],
                    "max_cum_regret": eres["cum_regret"],
                    "bound_2lnM": eres["uniform_bound"],
                    "prior_bound_at_best": eres["prior_bound_at_best"],
                    "n_bound_violations": int(eres["bound_violated"]),
                    "max_mixability_slack": eres["max_mixability_slack"],
                    "mean_full_pool_nrps": eres["mean_pool_nrps"],
                    "best_single_full_nrps": eres["best_single_nrps"],
                }
            )

    # --- Regime 3: 200 random item orders ---
    rng = np.random.default_rng(seed)
    rand_reg_raw = np.zeros(n_random_orders, dtype=np.float64)
    rand_reg_recal = np.zeros(n_random_orders, dtype=np.float64)
    rand_reg_prior = np.zeros(n_random_orders, dtype=np.float64)
    rand_viol_raw = 0
    rand_viol_recal = 0
    rand_viol_prior = 0
    rand_slack_raw = -np.inf
    rand_slack_recal = -np.inf
    rand_slack_prior = -np.inf

    rand_ho_means: Dict[str, List[float]] = {
        "ewa_recal": [],
        "ewa_raw": [],
        "uniform_raw": [],
        "static_min_cal_nrps": [],
        "static_max_cal_spearman": [],
        "static_max_cal_pearson": [],
        "static_max_cal_var": [],
    }
    if has_prior_tilt:
        rand_ho_means["ewa_recal_prior"] = []

    for r in range(n_random_orders):
        perm = rng.permutation(T)
        c_idx = perm[:n_cal]
        h_idx = perm[n_cal:]
        static_sel = _select_static_judges(L_raw, eq_raw, ey, c_idx)

        eraw = fast_ewa_on_precomputed(Fq_raw, Fy, var_y, L_raw, perm, eta=0.5, prior=None)
        erecal = fast_ewa_on_precomputed(Fq_recal, Fy, var_y, L_recal, perm, eta=0.5, prior=None)

        rand_reg_raw[r] = eraw["cum_regret"]
        rand_reg_recal[r] = erecal["cum_regret"]
        rand_viol_raw += int(eraw["bound_violated"])
        rand_viol_recal += int(erecal["bound_violated"])
        rand_slack_raw = max(rand_slack_raw, eraw["max_mixability_slack"])
        rand_slack_recal = max(rand_slack_recal, erecal["max_mixability_slack"])

        rand_ho_means["ewa_recal"].append(float(np.mean(erecal["pool_losses"][n_cal:])))
        rand_ho_means["ewa_raw"].append(float(np.mean(eraw["pool_losses"][n_cal:])))
        rand_ho_means["uniform_raw"].append(float(np.mean(L_unif[h_idx])))
        for sk, jidx in static_sel.items():
            rand_ho_means[sk].append(float(np.mean(L_raw[h_idx, jidx])))

        if has_prior_tilt:
            eprior = fast_ewa_on_precomputed(Fq_recal, Fy, var_y, L_recal, perm, eta=0.5, prior=prior_recal)
            rand_reg_prior[r] = eprior["cum_regret"]
            rand_viol_prior += int(eprior["bound_violated"])
            rand_slack_prior = max(rand_slack_prior, eprior["max_mixability_slack"])
            rand_ho_means["ewa_recal_prior"].append(float(np.mean(eprior["pool_losses"][n_cal:])))

    ewa_recal_arr = np.asarray(rand_ho_means["ewa_recal"], dtype=np.float64)
    for mname, vals in rand_ho_means.items():
        arr = np.asarray(vals, dtype=np.float64)
        diff = ewa_recal_arr - arr
        lo, hi = np.percentile(arr, [2.5, 97.5])
        d_lo, d_hi = np.percentile(diff, [2.5, 97.5])
        p_two = float(min(1.0, 2.0 * min(np.mean(diff >= 0.0), np.mean(diff <= 0.0))))
        transfer_rows.append(
            {
                "panel": panel.name,
                "diagnostic_only": panel.diagnostic_only,
                "regime": "random_200",
                "split_label": f"rand({n_cal}->{n_ho})",
                "N": N,
                "G": G,
                "NG": NG,
                "T_total": T,
                "T_cal": n_cal,
                "T_ho": n_ho,
                "method": mname,
                "ho_mean_nrps": float(np.mean(arr)),
                "ho_ci_lo": float(lo),
                "ho_ci_hi": float(hi),
                "diff_ewa_recal_minus_method": float(np.mean(diff)),
                "diff_ci_lo": float(d_lo),
                "diff_ci_hi": float(d_hi),
                "diff_p_two_sided": p_two,
                "oracle_best_raw_ho": float(np.min(np.mean(L_raw, axis=0))),
                "oracle_best_recal_ho": float(np.min(np.mean(L_recal, axis=0))),
            }
        )

    regret_rows.append(
        {
            "panel": panel.name,
            "regime": "random_200",
            "method": "ewa_raw",
            "M": N,
            "n_orders": n_random_orders,
            "mean_cum_regret": float(np.mean(rand_reg_raw)),
            "max_cum_regret": float(np.max(rand_reg_raw)),
            "bound_2lnM": float(2.0 * np.log(float(N))),
            "prior_bound_at_best": float(2.0 * np.log(float(N))),
            "n_bound_violations": int(rand_viol_raw),
            "max_mixability_slack": float(rand_slack_raw),
            "mean_full_pool_nrps": float(np.mean(L_raw) * 0.0 + np.min(np.mean(L_raw, axis=0)) + np.mean(rand_reg_raw) / T),
            "best_single_full_nrps": float(np.min(np.mean(L_raw, axis=0))),
        }
    )
    regret_rows.append(
        {
            "panel": panel.name,
            "regime": "random_200",
            "method": "ewa_recal",
            "M": NG,
            "n_orders": n_random_orders,
            "mean_cum_regret": float(np.mean(rand_reg_recal)),
            "max_cum_regret": float(np.max(rand_reg_recal)),
            "bound_2lnM": float(2.0 * np.log(float(NG))),
            "prior_bound_at_best": float(2.0 * np.log(float(NG))),
            "n_bound_violations": int(rand_viol_recal),
            "max_mixability_slack": float(rand_slack_recal),
            "mean_full_pool_nrps": float(np.min(np.mean(L_recal, axis=0)) + np.mean(rand_reg_recal) / T),
            "best_single_full_nrps": float(np.min(np.mean(L_recal, axis=0))),
        }
    )
    if has_prior_tilt:
        best_recal_full = int(np.argmin(np.mean(L_recal, axis=0)))
        regret_rows.append(
            {
                "panel": panel.name,
                "regime": "random_200",
                "method": "ewa_recal_prior",
                "M": NG,
                "n_orders": n_random_orders,
                "mean_cum_regret": float(np.mean(rand_reg_prior)),
                "max_cum_regret": float(np.max(rand_reg_prior)),
                "bound_2lnM": float(2.0 * np.log(float(NG))),
                "prior_bound_at_best": float(-2.0 * np.log(prior_recal[best_recal_full])),
                "n_bound_violations": int(rand_viol_prior),
                "max_mixability_slack": float(rand_slack_prior),
                "mean_full_pool_nrps": float(np.min(np.mean(L_recal, axis=0)) + np.mean(rand_reg_prior) / T),
                "best_single_full_nrps": float(np.min(np.mean(L_recal, axis=0))),
            }
        )

    # Save shift regret curve for plotting
    res_shift_recal = fast_ewa_on_precomputed(Fq_recal, Fy, var_y, L_recal, order_shift, eta=0.5, prior=None)
    res_adv_recal = fast_ewa_on_precomputed(Fq_recal, Fy, var_y, L_recal, order_adv, eta=0.5, prior=None)
    plot_bundle = {
        "panel": panel.name,
        "T": T,
        "NG": NG,
        "bound_2lnNG": float(2.0 * np.log(float(NG))),
        "shift_reg_curve": res_shift_recal["reg_curve"].tolist(),
        "adv_reg_curve": res_adv_recal["reg_curve"].tolist(),
    }
    return transfer_rows, regret_rows, plot_bundle


def run_h2_for_panel(
    panel: JudgePanel,
    budgets: Sequence[int] = (10, 25, 50, 100, 200),
    n_draws: int = BOOT_DRAWS_DEFAULT,
    seed: int = SEED_DEFAULT,
) -> Tuple[List[Dict[str, object]], List[Dict[str, object]], List[Dict[str, object]]]:
    """Run H2 label-efficient proper-score vs correlation selection on a single panel."""
    F = panel.forecasts  # (T, N, K)
    Y = panel.targets  # (T, K)
    T, N, K = F.shape

    L_nrps = nrps_matrix(F, Y)  # (T, N)
    L_ce = ce_matrix(F, Y)  # (T, N)
    L_tvd = tvd_matrix(F, Y)  # (T, N)
    L_mae = mae_matrix(F, Y)  # (T, N)
    L_bias = bias_matrix(F, Y)  # (T, N)
    eq = expected_scores(F)  # (T, N)
    ey = expected_scores(Y)  # (T,)

    # Disagreement weights (label-free diversity D_t(uniform))
    div = diversity_per_item(F)
    dis_probs = div + 1e-6
    dis_probs /= np.sum(dis_probs)

    lean_viol_map = panel.extra.get("lean_violations")  # Only on CINT10_2x75

    summary_rows: List[Dict[str, object]] = []
    paired_rows: List[Dict[str, object]] = []
    cint_rows: List[Dict[str, object]] = []

    valid_budgets = [m for m in budgets if m <= T - 5]

    for mode in ("uniform", "disagreement"):
        rng = np.random.default_rng(seed + (0 if mode == "uniform" else 10007))
        for m in valid_budgets:
            # Draw n_draws subsets of size m without replacement
            sel_counts = {s: np.zeros(N, dtype=np.int64) for s in ("nrps", "pearson", "spearman")}

            # Track per-item expected held-out loss for exact task-clustered bootstrap
            item_sum_nrps = {s: np.zeros(T, dtype=np.float64) for s in ("nrps", "pearson", "spearman")}
            item_cnt = np.zeros(T, dtype=np.float64)

            # Track per-draw held-out metrics
            metric_names = ["nrps", "ce", "tvd", "pearson", "spearman", "kendall", "mae", "bias"]
            draw_metrics = {
                s: {k: np.zeros(n_draws, dtype=np.float64) for k in metric_names}
                for s in ("nrps", "pearson", "spearman")
            }
            if lean_viol_map is not None:
                v_keys = ["V_weak", "V_bug", "V_overc", "V_mean"]
                draw_viols = {
                    s: {k: np.zeros(n_draws, dtype=np.float64) for k in v_keys}
                    for s in ("nrps", "pearson", "spearman")
                }

            all_idx = np.arange(T, dtype=np.int64)
            for d in range(n_draws):
                if mode == "uniform":
                    q_idx = rng.choice(T, size=m, replace=False)
                else:
                    q_idx = rng.choice(T, size=m, replace=False, p=dis_probs)
                mask = np.ones(T, dtype=bool)
                mask[q_idx] = False
                h_idx = all_idx[mask]

                # Select top judge by each criterion on queried subset q_idx
                j_nrps = int(np.argmin(np.mean(L_nrps[q_idx], axis=0)))
                j_pears = int(np.argmax(vectorized_pearson(eq[q_idx], ey[q_idx])))
                j_spear = int(np.argmax(vectorized_spearman(eq[q_idx], ey[q_idx])))

                chosen = {"nrps": j_nrps, "pearson": j_pears, "spearman": j_spear}
                item_cnt[h_idx] += 1.0

                for s, j in chosen.items():
                    sel_counts[s][j] += 1
                    item_sum_nrps[s][h_idx] += L_nrps[h_idx, j]
                    draw_metrics[s]["nrps"][d] = float(np.mean(L_nrps[h_idx, j]))
                    draw_metrics[s]["ce"][d] = float(np.mean(L_ce[h_idx, j]))
                    draw_metrics[s]["tvd"][d] = float(np.mean(L_tvd[h_idx, j]))
                    draw_metrics[s]["mae"][d] = float(np.mean(L_mae[h_idx, j]))
                    draw_metrics[s]["bias"][d] = float(np.mean(L_bias[h_idx, j]))
                    draw_metrics[s]["pearson"][d] = safe_corr(eq[h_idx, j], ey[h_idx], "pearson")
                    draw_metrics[s]["spearman"][d] = safe_corr(eq[h_idx, j], ey[h_idx], "spearman")
                    draw_metrics[s]["kendall"][d] = safe_corr(eq[h_idx, j], ey[h_idx], "kendall")

                    if lean_viol_map is not None:
                        jname = panel.judge_names[j]
                        for vk in v_keys:
                            draw_viols[s][vk][d] = lean_viol_map[jname][vk]

            # Summarize each selector
            for s in ("nrps", "pearson", "spearman"):
                row: Dict[str, object] = {
                    "panel": panel.name,
                    "diagnostic_only": panel.diagnostic_only,
                    "sampling": mode,
                    "m": int(m),
                    "T_total": T,
                    "T_ho": T - m,
                    "N": N,
                    "selector": s,
                    "draws": n_draws,
                }
                for mk in metric_names:
                    arr = draw_metrics[s][mk]
                    lo, hi = np.percentile(arr, [2.5, 97.5])
                    row[f"ho_{mk}_mean"] = float(np.mean(arr))
                    row[f"ho_{mk}_p025"] = float(lo)
                    row[f"ho_{mk}_p975"] = float(hi)
                summary_rows.append(row)

            # Task-clustered bootstrap CI on expected per-item held-out nRPS difference:
            # delta = E[nRPS(nrps_sel)] - E[nRPS(corr_sel)] (negative => nRPS selector better)
            valid_items = item_cnt > 0
            valid_tasks = [panel.tasks[i] for i in range(T) if valid_items[i]]
            exp_nrps = {s: item_sum_nrps[s][valid_items] / item_cnt[valid_items] for s in ("nrps", "pearson", "spearman")}

            for baseline in ("spearman", "pearson"):
                diff_item = exp_nrps["nrps"] - exp_nrps[baseline]
                ci_tc = task_cluster_bootstrap_ci(diff_item, valid_tasks, n_draws=BOOT_DRAWS_DEFAULT, seed=seed + m)
                diff_draw = draw_metrics["nrps"]["nrps"] - draw_metrics[baseline]["nrps"]
                paired_rows.append(
                    {
                        "panel": panel.name,
                        "diagnostic_only": panel.diagnostic_only,
                        "sampling": mode,
                        "m": int(m),
                        "comparison": f"nrps_minus_{baseline}",
                        "metric": "ho_nrps",
                        "diff_mean": ci_tc["mean"],
                        "tc_ci_lo": ci_tc["ci_lo"],
                        "tc_ci_hi": ci_tc["ci_hi"],
                        "tc_p_two_sided": ci_tc["p_two_sided"],
                        "draw_win_rate_nrps": float(np.mean(diff_draw < -1e-12)),
                        "draw_tie_rate": float(np.mean(np.abs(diff_draw) <= 1e-12)),
                        "draw_loss_rate_nrps": float(np.mean(diff_draw > 1e-12)),
                        "n_tasks": ci_tc["n_tasks"],
                    }
                )

            # Downstream CINT10 Lean property violations + task-clustered bootstrap of selection rates
            if lean_viol_map is not None:
                # Task-clustered bootstrap: resample the 25 tasks with replacement and run 1 query draw per bootstrap
                uniq_tasks = sorted(set(panel.tasks))
                task_to_idx = [np.array([i for i, t in enumerate(panel.tasks) if t == u], dtype=np.int64) for u in uniq_tasks]
                n_tasks = len(uniq_tasks)
                rng_b = np.random.default_rng(seed + 50000 + m + (0 if mode == "uniform" else 999))

                boot_viols = {
                    s: {vk: np.zeros(BOOT_DRAWS_DEFAULT, dtype=np.float64) for vk in v_keys}
                    for s in ("nrps", "pearson", "spearman")
                }
                for b in range(BOOT_DRAWS_DEFAULT):
                    sampled_tasks = rng_b.integers(0, n_tasks, size=n_tasks)
                    pool_ix = np.concatenate([task_to_idx[ti] for ti in sampled_tasks])
                    if mode == "uniform":
                        q_local = rng_b.choice(len(pool_ix), size=min(m, len(pool_ix)), replace=False)
                    else:
                        p_local = div[pool_ix] + 1e-6
                        p_local /= np.sum(p_local)
                        q_local = rng_b.choice(len(pool_ix), size=min(m, len(pool_ix)), replace=False, p=p_local)
                    q_ix = pool_ix[q_local]
                    j_n = int(np.argmin(np.mean(L_nrps[q_ix], axis=0)))
                    j_p = int(np.argmax(vectorized_pearson(eq[q_ix], ey[q_ix])))
                    j_s = int(np.argmax(vectorized_spearman(eq[q_ix], ey[q_ix])))
                    for s, j in (("nrps", j_n), ("pearson", j_p), ("spearman", j_s)):
                        jname = panel.judge_names[j]
                        for vk in v_keys:
                            boot_viols[s][vk][b] = lean_viol_map[jname][vk]

                for vk in v_keys:
                    for baseline in ("spearman", "pearson"):
                        diff_mc = draw_viols["nrps"][vk] - draw_viols[baseline][vk]
                        diff_tc = boot_viols["nrps"][vk] - boot_viols[baseline][vk]
                        tc_lo, tc_hi = np.percentile(diff_tc, [2.5, 97.5])
                        p_pos = float(np.mean(diff_tc >= 0.0))
                        p_neg = float(np.mean(diff_tc <= 0.0))
                        p_two = float(min(1.0, 2.0 * min(p_pos, p_neg)))
                        cint_rows.append(
                            {
                                "panel": panel.name,
                                "sampling": mode,
                                "m": int(m),
                                "property": vk,
                                "comparison": f"nrps_minus_{baseline}",
                                "nrps_mean": float(np.mean(draw_viols["nrps"][vk])),
                                "baseline_mean": float(np.mean(draw_viols[baseline][vk])),
                                "diff_mean": float(np.mean(diff_mc)),
                                "tc_boot_diff_mean": float(np.mean(diff_tc)),
                                "tc_ci_lo": float(tc_lo),
                                "tc_ci_hi": float(tc_hi),
                                "tc_p_two_sided": p_two,
                                "p_select_opus_nrps": float(sel_counts["nrps"][1] / n_draws),
                                "p_select_opus_baseline": float(sel_counts[baseline][1] / n_draws),
                            }
                        )

    return summary_rows, paired_rows, cint_rows


def _write_csv(path: str, rows: List[Dict[str, object]]) -> None:
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def make_figures(
    h1_transfer: List[Dict[str, object]],
    h1_plot_bundles: List[Dict[str, object]],
    h2_summary: List[Dict[str, object]],
    h2_cint: List[Dict[str, object]],
) -> None:
    """Generate 3 publication-quality gridded Matplotlib figures (ax.grid(True))."""
    # --- Figure 1: H1 Transfer (Rubric Shift & Adversarial) + Cumulative Regret vs 2 ln(NG) ---
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=160)

    # Panel A: Held-out nRPS on rubric_shift & adversarial for primary panels
    primary_panels = ["CJ84_llm_46x100", "CJ86_frontier_6x100", "TTJ28_new_7x100", "CJ96_openweight_72x249", "TTJ28_Rv1_to_fresh_7x175"]
    short_names = ["CJ84\n(46x100)", "CJ86\n(6x100)", "TTJ28-new\n(7x100)", "CJ96\n(72x249)", "TTJ28\nRv1->fresh"]
    ax = axes[0]
    x = np.arange(len(primary_panels))
    width = 0.2
    methods_plot = [
        ("ewa_recal", "EWA recal (eta=0.5)", "#1f77b4"),
        ("ewa_raw", "EWA raw (eta=0.5)", "#2ca02c"),
        ("static_min_cal_nrps", "Static min-cal nRPS", "#ff7f0e"),
        ("static_max_cal_spearman", "Static max-cal Spearman", "#d62728"),
    ]
    for k_i, (mkey, mlabel, color) in enumerate(methods_plot):
        vals = []
        for pname in primary_panels:
            match = [r for r in h1_transfer if r["panel"] == pname and r["regime"] == "adversarial" and r["method"] == mkey]
            vals.append(match[0]["ho_mean_nrps"] if match else np.nan)
        ax.bar(x + (k_i - 1.5) * width, vals, width=width, label=mlabel, color=color, alpha=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels(short_names, fontsize=9)
    ax.set_ylabel("Held-Out Suffix Mean nRPS (lower is better)", fontsize=10)
    ax.set_title("H1: Adversarial-Order Held-Out Suffix nRPS", fontsize=11, fontweight="bold")
    ax.legend(fontsize=8, loc="upper right")
    ax.grid(True, linestyle="--", alpha=0.45)

    # Panel B: Cumulative regret normalized by 2 ln(NG) along adversarial stream
    ax2 = axes[1]
    for b in h1_plot_bundles:
        if b["panel"] == "CINT10_2x75":
            continue
        reg = np.asarray(b["adv_reg_curve"], dtype=np.float64)
        bound = float(b["bound_2lnNG"])
        frac = np.linspace(0.0, 1.0, len(reg))
        ax2.plot(frac, reg / bound, linewidth=2.0, label=f"{b['panel']} (NG={b['NG']})")
    ax2.axhline(1.0, color="black", linestyle="--", linewidth=1.5, label="Theoretical bound: 2 ln(NG)")
    ax2.set_xlabel("Stream Progress (t / T)", fontsize=10)
    ax2.set_ylabel("Cumulative Regret / [2 ln(NG)]", fontsize=10)
    ax2.set_title("H1: Normalized Cumulative Regret (Adversarial Order)", fontsize=11, fontweight="bold")
    ax2.set_ylim(-0.05, 1.15)
    ax2.legend(fontsize=8, loc="upper left")
    ax2.grid(True, linestyle="--", alpha=0.45)

    fig.tight_layout()
    fig.savefig(os.path.join(FIGS_DIR, "fig1_h1_transfer_and_regret.png"))
    plt.close(fig)

    # --- Figure 2: H2 Label-Efficient Selection Curves (Held-Out nRPS vs Query Budget m) ---
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.8), dpi=160)
    plot_panels = [
        ("CJ84_llm_46x100", "CJ84 (N=46, T=100)"),
        ("CJ96_openweight_72x249", "CJ96 (N=72, T=249)"),
        ("TTJ28_new_7x100", "TTJ28-new (N=7, T=100)"),
        ("TTJ28_Rv1_to_fresh_7x175", "TTJ28 Rv1->fresh (N=7, T=175)"),
    ]
    sel_styles = [
        ("nrps", "nRPS selector", "#1f77b4", "-o"),
        ("pearson", "Pearson selector", "#ff7f0e", "--s"),
        ("spearman", "Spearman selector", "#d62728", ":^"),
    ]
    for ax, (pname, title) in zip(axes.flat, plot_panels):
        for skey, slabel, col, fmt in sel_styles:
            sub = [r for r in h2_summary if r["panel"] == pname and r["sampling"] == "uniform" and r["selector"] == skey]
            sub.sort(key=lambda r: r["m"])
            ms = [r["m"] for r in sub]
            ys = [r["ho_nrps_mean"] for r in sub]
            ax.plot(ms, ys, fmt, color=col, linewidth=2.0, markersize=6, label=slabel)
        ax.set_xlabel("Queried Labels m (Uniform Sampling, 2,000 draws)", fontsize=9.5)
        ax.set_ylabel("Held-Out Mean nRPS (lower is better)", fontsize=9.5)
        ax.set_title(title, fontsize=10.5, fontweight="bold")
        ax.legend(fontsize=8.5)
        ax.grid(True, linestyle="--", alpha=0.45)
    fig.suptitle("H2: Label-Efficient Judge Selection — Proper Score (nRPS) vs. Correlation", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(os.path.join(FIGS_DIR, "fig2_h2_label_efficiency_curves.png"))
    plt.close(fig)

    # --- Figure 3: H2 CINT10 Downstream Lean Property Violations ---
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8), dpi=160)
    for ax, mode, mtitle in [
        (axes[0], "uniform", "Uniform Queries"),
        (axes[1], "disagreement", "Disagreement-Weighted Queries"),
    ]:
        props = ["V_weak", "V_bug", "V_overc", "V_mean"]
        x = np.arange(len(props))
        w = 0.25
        # Show at m = 50
        sub50 = [r for r in h2_cint if r["sampling"] == mode and r["m"] == 50 and r["comparison"] == "nrps_minus_spearman"]
        sub50_p = [r for r in h2_cint if r["sampling"] == mode and r["m"] == 50 and r["comparison"] == "nrps_minus_pearson"]
        by_prop_s = {r["property"]: r for r in sub50}
        by_prop_p = {r["property"]: r for r in sub50_p}

        v_nrps = [by_prop_s[p]["nrps_mean"] for p in props]
        v_spear = [by_prop_s[p]["baseline_mean"] for p in props]
        v_pears = [by_prop_p[p]["baseline_mean"] for p in props]

        ax.bar(x - w, v_nrps, width=w, label="nRPS selector (m=50)", color="#1f77b4")
        ax.bar(x, v_pears, width=w, label="Pearson selector (m=50)", color="#ff7f0e")
        ax.bar(x + w, v_spear, width=w, label="Spearman selector (m=50)", color="#d62728")
        ax.set_xticks(x)
        ax.set_xticklabels(props, fontsize=10)
        ax.set_ylabel("Expected Downstream Lean Violation Rate (lower better)", fontsize=9.5)
        ax.set_title(f"CINT10 Downstream Violations at m=50 ({mtitle})", fontsize=10.5, fontweight="bold")
        ax.set_ylim(0, 0.95)
        ax.legend(fontsize=8.5)
        ax.grid(True, linestyle="--", alpha=0.45)

    fig.tight_layout()
    fig.savefig(os.path.join(FIGS_DIR, "fig3_h2_cint10_lean_violations.png"))
    plt.close(fig)


def main() -> None:
    t0 = time.time()
    panels = load_all_panels()
    ti_var_ref = load_cj67_ti_var_reference()

    # Save panel inventory
    inv_lines = ["# Experiment 12 Panel Inventory (Read-Only In-Place)\n"]
    for p in panels:
        inv_lines.append(
            f"- {p.name}: N={p.N}, T={p.T}, K={p.K}, tasks={p.n_tasks}, "
            f"target={p.target_type}, diagnostic_only={p.diagnostic_only}, "
            f"missing_req_judges={int(np.sum(p.missing_req_mask))}/{p.N}"
        )
    with open(os.path.join(LOGS_DIR, "panels_inventory.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(inv_lines) + "\n")

    all_h1_transfer: List[Dict[str, object]] = []
    all_h1_regret: List[Dict[str, object]] = []
    all_h1_plots: List[Dict[str, object]] = []

    all_h2_summary: List[Dict[str, object]] = []
    all_h2_paired: List[Dict[str, object]] = []
    all_h2_cint: List[Dict[str, object]] = []

    for p in panels:
        print(f"Running H1 on {p.name} (N={p.N}, T={p.T})...")
        tr, rg, pb = run_h1_for_panel(p, n_random_orders=200, seed=SEED_DEFAULT)
        all_h1_transfer.extend(tr)
        all_h1_regret.extend(rg)
        all_h1_plots.append(pb)

        print(f"Running H2 on {p.name} (N={p.N}, T={p.T})...")
        s2, p2, c2 = run_h2_for_panel(p, budgets=(10, 25, 50, 100, 200), n_draws=BOOT_DRAWS_DEFAULT, seed=SEED_DEFAULT)
        all_h2_summary.extend(s2)
        all_h2_paired.extend(p2)
        all_h2_cint.extend(c2)

    # Apply Holm-Bonferroni correction within primary H1 comparisons, H2 paired tests, and H2 CINT10 tests
    # 1. H1 primary comparisons (rubric_shift & adversarial, ewa_recal vs static selectors)
    h1_primary_idx = [
        i
        for i, r in enumerate(all_h1_transfer)
        if not r["diagnostic_only"]
        and r["regime"] in ("rubric_shift", "adversarial")
        and r["method"] in ("static_min_cal_nrps", "static_max_cal_spearman")
    ]
    h1_p_adj = holm_bonferroni([all_h1_transfer[i]["diff_p_two_sided"] for i in h1_primary_idx])
    for r in all_h1_transfer:
        r["diff_p_holm"] = ""
    for i, padj in zip(h1_primary_idx, h1_p_adj):
        all_h1_transfer[i]["diff_p_holm"] = float(padj)

    # 2. H2 paired tests (all primary panels, all m & sampling)
    h2_p_adj = holm_bonferroni([r["tc_p_two_sided"] for r in all_h2_paired])
    for r, padj in zip(all_h2_paired, h2_p_adj):
        r["tc_p_holm"] = float(padj)

    # 3. H2 CINT10 violations
    cint_p_adj = holm_bonferroni([r["tc_p_two_sided"] for r in all_h2_cint])
    for r, padj in zip(all_h2_cint, cint_p_adj):
        r["tc_p_holm"] = float(padj)

    _write_csv(os.path.join(LOGS_DIR, "h1_transfer_results.csv"), all_h1_transfer)
    _write_csv(os.path.join(LOGS_DIR, "h1_regret_audit.csv"), all_h1_regret)
    _write_csv(os.path.join(LOGS_DIR, "h2_label_efficiency.csv"), all_h2_summary)
    _write_csv(os.path.join(LOGS_DIR, "h2_paired_tests.csv"), all_h2_paired)
    _write_csv(os.path.join(LOGS_DIR, "h2_cint10_violations.csv"), all_h2_cint)

    make_figures(all_h1_transfer, all_h1_plots, all_h2_summary, all_h2_cint)

    total_regret_violations = sum(int(r["n_bound_violations"]) for r in all_h1_regret)
    max_mix_slack = max(float(r["max_mixability_slack"]) for r in all_h1_regret)

    summary = {
        "experiment": "12_certjudge_cint10_online_proper_transfer_and_label_efficiency_start_14Dec2026",
        "seed": SEED_DEFAULT,
        "boot_draws": BOOT_DRAWS_DEFAULT,
        "recalibrator_grid_size": len(build_recalibrator_grid()),
        "runtime_sec": round(time.time() - t0, 2),
        "total_regret_bound_violations": total_regret_violations,
        "max_mixability_slack": max_mix_slack,
        "cj67_ti_var_reference": ti_var_ref,
        "panels": [p.name for p in panels],
    }
    with open(os.path.join(LOGS_DIR, "exp12_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"Done in {summary['runtime_sec']}s. Total regret violations: {total_regret_violations}, max mixability slack: {max_mix_slack:.3e}")


if __name__ == "__main__":
    main()
