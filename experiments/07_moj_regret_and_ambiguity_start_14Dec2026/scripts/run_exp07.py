"""Run Experiment 07 (E1: Regret curves vs 2 ln N; E2: Ambiguity audit of mixing gain).

Deterministic, seeded (SEED = 20261214). Reads panels read-only in-place via panels.py,
writes CSV/JSON logs to logs/ and gridded Matplotlib figures to plots/.
"""
from __future__ import annotations

import csv
import json
import math
import os
import sys
import time
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import spearmanr

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
EXP_DIR = os.path.dirname(SCRIPT_DIR)
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from core import (
    bootstrap_ci_from_samples,
    diversity_batch,
    diversity_per_item,
    first_t_eps,
    holm_bonferroni,
    nrps_matrix,
    nrps_pool,
    run_ewa,
    run_uniform,
    solve_hindsight_mixture,
    task_cluster_bootstrap_indices,
)
from panels import JudgePanel, load_all_panels, write_panels_report

SEED = 20261214
N_PERMS = 100
N_BOOT = 2000
N_SUBSETS = 3000
SESOI = 0.005


def _adversarial_orders(panel: JudgePanel, L_mat: np.ndarray) -> Dict[str, np.ndarray]:
    """Construct deterministic adversarial/non-exchangeable item orders."""
    T = panel.T
    # 1. Task-file / task-cluster contiguous order
    order_task = np.array(
        sorted(range(T), key=lambda t: (panel.tasks[t], panel.item_ids[t])),
        dtype=np.int64,
    )
    # 2. Difficulty descending (hardest items first by mean judge nRPS)
    item_diff = L_mat.mean(axis=1)
    order_diff_desc = np.argsort(-item_diff, kind="mergesort")
    # 3. Difficulty ascending (easiest items first, hardest last)
    order_diff_asc = np.argsort(item_diff, kind="mergesort")
    # 4. Best-judge worst-first (adversarial to hindsight best judge)
    best_j = int(np.argmin(L_mat.mean(axis=0)))
    order_best_worst = np.argsort(-L_mat[:, best_j], kind="mergesort")
    return {
        "adv_task_file": order_task,
        "adv_diff_desc": order_diff_desc,
        "adv_diff_asc": order_diff_asc,
        "adv_best_worst_first": order_best_worst,
    }


def _heldout_5fold_task_cv(panel: JudgePanel, eta_fixed: float = 0.5) -> Dict[str, float]:
    """5-fold task-grouped CV comparing held-out online-to-batch EWA vs best single & uniform."""
    unique_tasks = sorted(set(panel.tasks))
    task_to_fold = {t: i % 5 for i, t in enumerate(unique_tasks)}
    folds = np.array([task_to_fold[t] for t in panel.tasks], dtype=np.int64)

    T = panel.T
    ewa05_losses = np.zeros(T, dtype=np.float64)
    ewa_ada_losses = np.zeros(T, dtype=np.float64)
    best1_losses = np.zeros(T, dtype=np.float64)
    unif_losses = np.zeros(T, dtype=np.float64)
    opt_train_losses = np.zeros(T, dtype=np.float64)

    rng = np.random.default_rng(SEED + 777)
    for k in range(5):
        tr = np.where(folds != k)[0]
        te = np.where(folds == k)[0]
        tr_perm = rng.permutation(tr)
        # EWA eta=0.5 on train -> online-to-batch w_bar evaluated on test
        r05 = run_ewa(panel.forecasts, panel.targets, eta=eta_fixed, order=tr_perm)
        ewa05_losses[te] = nrps_pool(panel.forecasts[te], panel.targets[te], r05["w_bar"])

        eta_ada = math.sqrt(8.0 * math.log(panel.N) / max(len(tr), 1))
        rada = run_ewa(panel.forecasts, panel.targets, eta=eta_ada, order=tr_perm)
        ewa_ada_losses[te] = nrps_pool(panel.forecasts[te], panel.targets[te], rada["w_bar"])

        # Best single judge selected on train
        L_tr = nrps_matrix(panel.forecasts[tr], panel.targets[tr])
        best_j = int(np.argmin(L_tr.mean(axis=0)))
        w_best = np.zeros(panel.N, dtype=np.float64)
        w_best[best_j] = 1.0
        best1_losses[te] = nrps_pool(panel.forecasts[te], panel.targets[te], w_best)

        # Uniform
        w_unif = np.full(panel.N, 1.0 / panel.N, dtype=np.float64)
        unif_losses[te] = nrps_pool(panel.forecasts[te], panel.targets[te], w_unif)

        # Train-fit simplex QP mixture evaluated on test
        w_qp, _ = solve_hindsight_mixture(panel.forecasts[tr], panel.targets[tr])
        opt_train_losses[te] = nrps_pool(panel.forecasts[te], panel.targets[te], w_qp)

    # Task-clustered bootstrap CI for (ewa05 - best1) on held-out folds
    boot_idx = task_cluster_bootstrap_indices(panel.tasks, n_draws=N_BOOT, seed=SEED + 101)
    diff_ewa05_vs_best1 = ewa05_losses - best1_losses
    diff_qp_vs_best1 = opt_train_losses - best1_losses
    b_ewa = np.array([diff_ewa05_vs_best1[idx].mean() for idx in boot_idx])
    b_qp = np.array([diff_qp_vs_best1[idx].mean() for idx in boot_idx])
    ewa_lo, ewa_hi = bootstrap_ci_from_samples(b_ewa)
    qp_lo, qp_hi = bootstrap_ci_from_samples(b_qp)

    return {
        "cv5_ewa05_nrps": float(ewa05_losses.mean()),
        "cv5_ewa_ada_nrps": float(ewa_ada_losses.mean()),
        "cv5_best1_nrps": float(best1_losses.mean()),
        "cv5_uniform_nrps": float(unif_losses.mean()),
        "cv5_qp_train_nrps": float(opt_train_losses.mean()),
        "cv5_ewa05_minus_best1": float(diff_ewa05_vs_best1.mean()),
        "cv5_ewa05_minus_best1_ci_lo": ewa_lo,
        "cv5_ewa05_minus_best1_ci_hi": ewa_hi,
        "cv5_qp_minus_best1": float(diff_qp_vs_best1.mean()),
        "cv5_qp_minus_best1_ci_lo": qp_lo,
        "cv5_qp_minus_best1_ci_hi": qp_hi,
    }


def run_e1_panel(panel: JudgePanel) -> Dict[str, object]:
    T, N = panel.T, panel.N
    L_mat = nrps_matrix(panel.forecasts, panel.targets)
    bound_2lnN = 2.0 * math.log(N)
    per_item_bound = bound_2lnN / T
    eta_ada = math.sqrt(8.0 * math.log(N) / T)

    best_single_idx = int(np.argmin(L_mat.mean(axis=0)))
    best_single_name = panel.judge_names[best_single_idx]
    best_single_nrps = float(L_mat[:, best_single_idx].mean())

    w_star, opt_mix_nrps = solve_hindsight_mixture(panel.forecasts, panel.targets)
    hindsight_gain = best_single_nrps - opt_mix_nrps
    opt_losses = nrps_pool(panel.forecasts, panel.targets, w_star)
    best_losses = L_mat[:, best_single_idx]
    gain_per_item = best_losses - opt_losses

    boot_idx = task_cluster_bootstrap_indices(panel.tasks, n_draws=N_BOOT, seed=SEED + 202)
    boot_gains = np.array([gain_per_item[idx].mean() for idx in boot_idx])
    gain_lo, gain_hi = bootstrap_ci_from_samples(boot_gains)

    # Random permutations (100)
    rng = np.random.default_rng(SEED)
    perms = [rng.permutation(T) for _ in range(N_PERMS)]

    rand_results = {}
    for alg_name, eta_val in [("ewa_0.5", 0.5), ("ewa_ada", eta_ada), ("uniform", None)]:
        reg_curves = np.zeros((N_PERMS, T), dtype=np.float64)
        pi_curves = np.zeros((N_PERMS, T), dtype=np.float64)
        cum_regs = np.zeros(N_PERMS, dtype=np.float64)
        wbar_nrps = np.zeros(N_PERMS, dtype=np.float64)
        max_mix_slack = -1e9
        for p_i, perm in enumerate(perms):
            if eta_val is None:
                res = run_uniform(panel.forecasts, panel.targets, perm)
            else:
                res = run_ewa(panel.forecasts, panel.targets, eta_val, perm)
                max_mix_slack = max(max_mix_slack, res["max_mixability_slack"])
            reg_curves[p_i] = res["reg_curve"]
            pi_curves[p_i] = res["per_item_reg_curve"]
            cum_regs[p_i] = res["cum_regret"]
            wbar_nrps[p_i] = float(nrps_pool(panel.forecasts, panel.targets, res["w_bar"]).mean())

        mean_reg_curve = reg_curves.mean(axis=0)
        mean_pi_curve = pi_curves.mean(axis=0)
        rand_results[alg_name] = {
            "eta": eta_val,
            "cum_regret_mean": float(cum_regs.mean()),
            "cum_regret_std": float(cum_regs.std(ddof=1)),
            "cum_regret_min": float(cum_regs.min()),
            "cum_regret_max": float(cum_regs.max()),
            "ratio_to_2lnN_mean": float(cum_regs.mean() / bound_2lnN),
            "ratio_to_2lnN_max": float(cum_regs.max() / bound_2lnN),
            "per_item_regret_mean": float(cum_regs.mean() / T),
            "per_item_regret_max": float(cum_regs.max() / T),
            "t_eps_0.01": first_t_eps(mean_pi_curve, 0.01),
            "t_eps_0.005": first_t_eps(mean_pi_curve, 0.005),
            "t_eps_0.002": first_t_eps(mean_pi_curve, 0.002),
            "wbar_insample_nrps_mean": float(wbar_nrps.mean()),
            "max_mixability_slack": float(max_mix_slack) if eta_val is not None else None,
            "mean_reg_curve": mean_reg_curve.tolist(),
            "q05_reg_curve": np.quantile(reg_curves, 0.05, axis=0).tolist(),
            "q95_reg_curve": np.quantile(reg_curves, 0.95, axis=0).tolist(),
        }

    # Adversarial orders
    adv_orders = _adversarial_orders(panel, L_mat)
    adv_results = {}
    for ord_name, order in adv_orders.items():
        adv_results[ord_name] = {}
        for alg_name, eta_val in [("ewa_0.5", 0.5), ("ewa_ada", eta_ada), ("uniform", None)]:
            if eta_val is None:
                res = run_uniform(panel.forecasts, panel.targets, order)
            else:
                res = run_ewa(panel.forecasts, panel.targets, eta_val, order)
            adv_results[ord_name][alg_name] = {
                "cum_regret": res["cum_regret"],
                "ratio_to_2lnN": float(res["cum_regret"] / bound_2lnN),
                "per_item_regret": res["per_item_regret"],
                "t_eps_0.01": first_t_eps(res["per_item_reg_curve"], 0.01),
                "t_eps_0.005": first_t_eps(res["per_item_reg_curve"], 0.005),
                "wbar_insample_nrps": float(nrps_pool(panel.forecasts, panel.targets, res["w_bar"]).mean()),
                "reg_curve": res["reg_curve"].tolist(),
                "max_mixability_slack": res.get("max_mixability_slack"),
            }

    # Worst-case adversarial cumulative regret for EWA 0.5 and EWA ada
    worst_adv_05_name = max(adv_orders.keys(), key=lambda o: adv_results[o]["ewa_0.5"]["cum_regret"])
    worst_adv_ada_name = max(adv_orders.keys(), key=lambda o: adv_results[o]["ewa_ada"]["cum_regret"])

    cv5 = _heldout_5fold_task_cv(panel, eta_fixed=0.5)

    # E1 gate checks
    all_ewa_below_2lnN = (
        rand_results["ewa_0.5"]["cum_regret_max"] < bound_2lnN
        and rand_results["ewa_ada"]["cum_regret_max"] < bound_2lnN
        and max(adv_results[o]["ewa_0.5"]["cum_regret"] for o in adv_orders) < bound_2lnN
        and max(adv_results[o]["ewa_ada"]["cum_regret"] for o in adv_orders) < bound_2lnN
    )
    # Per-item gap at T <= 250: check BOTH worst-case theory (2 ln N / T >= 1e-2) AND observed per-item regret
    worst_obs_pi_05 = max(
        rand_results["ewa_0.5"]["per_item_regret_max"],
        max(adv_results[o]["ewa_0.5"]["per_item_regret"] for o in adv_orders),
    )

    return {
        "panel": panel.name,
        "diagnostic_only": panel.diagnostic_only,
        "target_type": panel.target_type,
        "N": N,
        "T": T,
        "n_tasks": panel.n_tasks,
        "bound_2lnN": bound_2lnN,
        "theoretical_per_item_gap_2lnN_over_T": per_item_bound,
        "theoretical_T_eps_0.01": math.ceil(bound_2lnN / 0.01),
        "theoretical_T_eps_0.005": math.ceil(bound_2lnN / 0.005),
        "eta_ada": eta_ada,
        "best_single_judge": best_single_name,
        "best_single_nrps": best_single_nrps,
        "hindsight_opt_mix_nrps": opt_mix_nrps,
        "hindsight_opt_mix_nnz": int(np.sum(w_star > 1e-4)),
        "hindsight_mixing_gain": hindsight_gain,
        "hindsight_mixing_gain_ci_lo": gain_lo,
        "hindsight_mixing_gain_ci_hi": gain_hi,
        "random_100": rand_results,
        "adversarial": adv_results,
        "worst_adv_05_order": worst_adv_05_name,
        "worst_adv_05_cum_regret": adv_results[worst_adv_05_name]["ewa_0.5"]["cum_regret"],
        "worst_adv_ada_order": worst_adv_ada_name,
        "worst_adv_ada_cum_regret": adv_results[worst_adv_ada_name]["ewa_ada"]["cum_regret"],
        "worst_obs_per_item_regret_05": worst_obs_pi_05,
        "cv5": cv5,
        "gate_regret_lt_2lnN": bool(all_ewa_below_2lnN),
        "gate_theoretical_gap_ge_1e2": bool(per_item_bound >= 1e-2),
        "gate_observed_gap_ge_1e2": bool(worst_obs_pi_05 >= 1e-2),
    }


def _sample_weight_matrix(N: int, n_subsets: int, seed: int) -> Tuple[np.ndarray, np.ndarray]:
    """Generate n_subsets random judge subsets + Dirichlet/uniform weightings.

    Returns:
        W: shape (n_subsets, N), simplex rows
        support_mask: bool shape (n_subsets, N) where weight > 0
    """
    rng = np.random.default_rng(seed)
    W = np.zeros((n_subsets, N), dtype=np.float64)
    support = np.zeros((n_subsets, N), dtype=bool)
    alphas = [0.3, 1.0, 3.0]
    for m in range(n_subsets):
        if N <= 3:
            k = 2 if (m % 3 == 0) else N
        else:
            # Mix small, medium, and large subsets
            k = int(rng.integers(2, N + 1))
        chosen = rng.choice(N, size=k, replace=False)
        support[m, chosen] = True
        if m < n_subsets // 3:
            W[m, chosen] = 1.0 / k
        else:
            alpha = alphas[m % len(alphas)]
            w = rng.dirichlet(np.full(k, alpha, dtype=np.float64))
            W[m, chosen] = w
    return W, support


def run_e2_panel(panel: JudgePanel) -> Dict[str, object]:
    """Run E2 ambiguity audit across 3,000 random subsets/weightings."""
    T, N = panel.T, panel.N
    L_mat = nrps_matrix(panel.forecasts, panel.targets)  # (T, N)
    mean_L = L_mat.mean(axis=0)  # (N,)

    W, support = _sample_weight_matrix(N, N_SUBSETS, seed=SEED + 303)
    # Exact label-free diversity D(w) on full panel
    D_full = diversity_batch(panel.forecasts, W)  # (M,)

    # Exact average judge loss and spread S(w) relative to best judge in subset support
    avg_L_full = W @ mean_L  # (M,)
    # Best judge loss in each subset's support
    masked_L = np.where(support, mean_L[None, :], np.inf)  # (M, N)
    min_L_sub = np.min(masked_L, axis=1)  # (M,)
    best_i_sub = np.argmin(masked_L, axis=1)  # (M,)
    S_full = avg_L_full - min_L_sub  # (M,)

    # Exact realized pool loss (verify T5 identity directly on 50 random rows + vectorized all)
    # Vectorized exact pool loss using ambiguity identity cross-check on all 3,000 rows:
    # Let's compute exact pool loss directly on 200 rows to verify max_identity_err < 1e-12!
    max_id_err = 0.0
    for m in range(min(200, N_SUBSETS)):
        lp = float(nrps_pool(panel.forecasts, panel.targets, W[m]).mean())
        rhs = float(avg_L_full[m] - D_full[m])
        max_id_err = max(max_id_err, abs(lp - rhs))
    assert max_id_err < 1e-12, f"Ambiguity identity violation on {panel.name}: {max_id_err}"

    # Realized mixing gain = min_{i in supp(w)} L(i) - L(pool(w)) = D_full - S_full
    gain_full = D_full - S_full  # exact by T5
    frac_positive_gain = float(np.mean(gain_full > 0.0))

    # Also compute panel-best spread S_panel = avg_L_full - min_all L(i)
    min_L_all = float(np.min(mean_L))
    S_panel_full = avg_L_full - min_L_all
    gain_panel_full = D_full - S_panel_full

    # Analytical & empirical labels m needed to estimate S(w) within +-0.002
    # For each subset w, per-item spread variable is s_t(w) = sum_i w_i L_{t,i} - L_{t, i*(w)}
    # Vectorized:
    pool_avg_per_item = L_mat @ W.T  # (T, M)
    best_per_item = L_mat[:, best_i_sub]  # (T, M)
    s_per_item = pool_avg_per_item - best_per_item  # (T, M)
    sigma_S = np.std(s_per_item, axis=0, ddof=1)  # (M,)
    # 95% half-width <= 0.002 -> m >= (1.96 * sigma_S / 0.002)^2
    # Median abs error <= 0.002 -> m >= (0.6745 * sigma_S / 0.002)^2
    m_needed_med_arr = np.ceil((0.67448975 * sigma_S / 0.002) ** 2)
    m_needed_95_arr = np.ceil((1.95996398 * sigma_S / 0.002) ** 2)

    # In E2, we evaluate predicting realized mixing gain using label-free D(w) across all items
    # and few-label S_hat_m(w) estimated from m in {10, 25, 50} labeled calibration items.
    # For each m, we compute:
    #  1) Point estimate: averaged over 100 random m-label draws (evaluated on the remaining T-m held-out items!)
    #  2) Task-clustered bootstrap 95% CI (2,000 draws): on each bootstrap replicate of tasks,
    #     separate b_items into m calibration items (lab_items) and remaining held-out items (ho_items);
    #     compute label-free D_b on all b_items, S_hat_b on lab_items, and realized gain_b strictly on ho_items!
    rng_eval = np.random.default_rng(SEED + 404)
    budgets = [10, 25, 50]
    budget_results = {}

    # Precompute per-item diversity matrix D_item_mat of shape (T, M) and task-level aggregates once per panel
    D_item_mat = np.stack([diversity_batch(panel.forecasts[t : t + 1], W) for t in range(T)], axis=0)
    unique_tasks = sorted(set(panel.tasks))
    task_to_idx = {
        tk: np.array([i for i, x in enumerate(panel.tasks) if x == tk], dtype=np.int64)
        for tk in unique_tasks
    }
    n_cl = len(unique_tasks)
    task_D_sum_arr = np.stack([D_item_mat[task_to_idx[tk]].sum(axis=0) for tk in unique_tasks], axis=0)  # (n_cl, M)

    # Also save one representative scatter (m=25) for plotting
    scatter_m25 = None

    for m_lab in budgets:
        if m_lab >= T:
            continue
        # 1) Multi-draw held-out evaluation (100 draws of m labels, evaluated on remaining T-m items)
        n_draws_eval = 100
        rhos_ho = np.zeros(n_draws_eval, dtype=np.float64)
        accs_ho = np.zeros(n_draws_eval, dtype=np.float64)
        mae_S_arr = np.zeros(n_draws_eval, dtype=np.float64)
        within_002_arr = np.zeros(n_draws_eval, dtype=np.float64)
        prec_arr = np.zeros(n_draws_eval, dtype=np.float64)
        rec_arr = np.zeros(n_draws_eval, dtype=np.float64)
        false_mix_arr = np.zeros(n_draws_eval, dtype=np.float64)
        nrps_delta_rule_vs_nomix = np.zeros(n_draws_eval, dtype=np.float64)
        nrps_delta_alwaysmix_vs_nomix = np.zeros(n_draws_eval, dtype=np.float64)

        for d_i in range(n_draws_eval):
            perm = rng_eval.permutation(T)
            lab = perm[:m_lab]
            ho = perm[m_lab:]

            # Label-free D on all T items (uses zero labels!)
            # Few-label S_hat on `lab` items:
            mean_L_lab = L_mat[lab].mean(axis=0)  # (N,)
            avg_L_lab = W @ mean_L_lab
            min_L_lab = np.min(np.where(support, mean_L_lab[None, :], np.inf), axis=1)
            S_hat = avg_L_lab - min_L_lab
            pred_gain = D_full - S_hat

            # Held-out realized mixing gain on `ho` items:
            D_ho = diversity_batch(panel.forecasts[ho], W)
            mean_L_ho = L_mat[ho].mean(axis=0)
            S_ho = (W @ mean_L_ho) - np.min(np.where(support, mean_L_ho[None, :], np.inf), axis=1)
            real_gain_ho = D_ho - S_ho

            rho_val = float(spearmanr(pred_gain, real_gain_ho).statistic)
            rhos_ho[d_i] = rho_val
            pred_mix = pred_gain > 0.0
            true_mix = real_gain_ho > 0.0
            accs_ho[d_i] = float(np.mean(pred_mix == true_mix))
            mae_S_arr[d_i] = float(np.mean(np.abs(S_hat - S_full)))
            within_002_arr[d_i] = float(np.mean(np.abs(S_hat - S_full) <= 0.002))

            tp = int(np.sum(pred_mix & true_mix))
            fp = int(np.sum(pred_mix & (~true_mix)))
            fn = int(np.sum((~pred_mix) & true_mix))
            prec_arr[d_i] = tp / (tp + fp) if (tp + fp) > 0 else 1.0
            rec_arr[d_i] = tp / (tp + fn) if (tp + fn) > 0 else 1.0
            false_mix_arr[d_i] = fp / float(N_SUBSETS)
            # Average realized nRPS gain (positive = better than best single in subset)
            nrps_delta_rule_vs_nomix[d_i] = float(np.mean(np.where(pred_mix, real_gain_ho, 0.0)))
            nrps_delta_alwaysmix_vs_nomix[d_i] = float(np.mean(real_gain_ho))

            if m_lab == 25 and d_i == 0:
                scatter_m25 = {
                    "pred_gain": pred_gain.tolist(),
                    "real_gain_ho": real_gain_ho.tolist(),
                    "rho_draw0": rho_val,
                    "acc_draw0": accs_ho[d_i],
                }

        # 2) Task-clustered bootstrap 95% CI (2,000 draws, seed=20261214)
        # Strict zero-overlap calibration/held-out separation inside every replicate:
        #   - Sample m_lab distinct calibration items WITHOUT replacement from 0..T-1.
        #   - Remaining items form the strictly disjoint held-out pool (grouped by task cluster).
        #   - Bootstrap held-out task clusters WITH replacement strictly from the disjoint held-out pool.
        #   - Guarantee: set(lab_items).isdisjoint(set(ho_items)) in 2,000/2,000 draws.
        boot_rhos = np.zeros(N_BOOT, dtype=np.float64)
        boot_accs = np.zeros(N_BOOT, dtype=np.float64)
        rng_cl = np.random.default_rng(SEED)
        rng_lab = np.random.default_rng(SEED + 1000 + m_lab)
        for b_i in range(N_BOOT):
            perm_orig = rng_lab.permutation(T)
            lab_items = perm_orig[:m_lab]
            lab_set = set(lab_items.tolist())
            # Build disjoint held-out cluster list
            ho_clusters = [
                np.array([idx for idx in task_to_idx[t] if idx not in lab_set], dtype=np.int64)
                for t in unique_tasks
            ]
            ho_clusters = [c for c in ho_clusters if len(c) > 0]
            n_ho_cl = len(ho_clusters)
            chosen_ho = rng_cl.integers(0, n_ho_cl, size=n_ho_cl)
            ho_items = np.concatenate([ho_clusters[c] for c in chosen_ho])
            all_b_items = np.concatenate([lab_items, ho_items])

            # Label-free diversity D_b on all_b_items; held-out diversity D_ho_b strictly on ho_items
            D_b = D_item_mat[all_b_items].mean(axis=0)
            D_ho_b = D_item_mat[ho_items].mean(axis=0)

            # Calibration spread S_hat_b strictly on lab_items
            mean_L_lab_b = L_mat[lab_items].mean(axis=0)
            S_hat_b = (W @ mean_L_lab_b) - np.min(np.where(support, mean_L_lab_b[None, :], np.inf), axis=1)
            pred_b = D_b - S_hat_b

            # Held-out realized mixing gain strictly on disjoint ho_items
            mean_L_ho_b = L_mat[ho_items].mean(axis=0)
            S_ho_b = (W @ mean_L_ho_b) - np.min(np.where(support, mean_L_ho_b[None, :], np.inf), axis=1)
            gain_b = D_ho_b - S_ho_b

            boot_rhos[b_i] = float(spearmanr(pred_b, gain_b).statistic)
            boot_accs[b_i] = float(np.mean((pred_b > 0.0) == (gain_b > 0.0)))

        rho_lo, rho_hi = bootstrap_ci_from_samples(boot_rhos)
        acc_lo, acc_hi = bootstrap_ci_from_samples(boot_accs)
        # One-sided bootstrap p-value for H0: Spearman <= 0.3
        p_val_gt_03 = float((np.sum(boot_rhos <= 0.3) + 1.0) / (N_BOOT + 1.0))

        budget_results[f"m_{m_lab}"] = {
            "m": m_lab,
            "heldout_spearman_mean": float(rhos_ho.mean()),
            "heldout_spearman_std": float(rhos_ho.std(ddof=1)),
            "boot_spearman_mean": float(boot_rhos.mean()),
            "boot_spearman_ci_lo": rho_lo,
            "boot_spearman_ci_hi": rho_hi,
            "p_val_spearman_gt_0.3": p_val_gt_03,
            "heldout_sign_acc_mean": float(accs_ho.mean()),
            "boot_sign_acc_mean": float(boot_accs.mean()),
            "boot_sign_acc_ci_lo": acc_lo,
            "boot_sign_acc_ci_hi": acc_hi,
            "precision_mean": float(prec_arr.mean()),
            "recall_mean": float(rec_arr.mean()),
            "false_mix_rate_mean": float(false_mix_arr.mean()),
            "mae_S_mean": float(mae_S_arr.mean()),
            "frac_S_within_0.002": float(within_002_arr.mean()),
            "mean_nrps_gain_following_rule": float(nrps_delta_rule_vs_nomix.mean()),
            "mean_nrps_gain_always_mix": float(nrps_delta_alwaysmix_vs_nomix.mean()),
        }

    # Exact S (m = T, oracle spread)
    exact_rho = float(spearmanr(D_full - S_full, gain_full).statistic)
    exact_acc = float(np.mean(((D_full - S_full) > 0.0) == (gain_full > 0.0)))

    return {
        "panel": panel.name,
        "diagnostic_only": panel.diagnostic_only,
        "target_type": panel.target_type,
        "N": N,
        "T": T,
        "n_tasks": panel.n_tasks,
        "n_subsets": N_SUBSETS,
        "max_ambiguity_identity_err": float(max_id_err),
        "frac_subsets_beating_best_in_subset": frac_positive_gain,
        "frac_subsets_beating_best_in_panel": float(np.mean(gain_panel_full > 0.0)),
        "mean_D": float(D_full.mean()),
        "mean_S": float(S_full.mean()),
        "mean_gain": float(gain_full.mean()),
        "exact_S_spearman": exact_rho,
        "exact_S_sign_acc": exact_acc,
        "m_needed_for_0.002_median_across_subsets_50pct_err": int(np.median(m_needed_med_arr)),
        "m_needed_for_0.002_median_across_subsets_95pct_ci": int(np.median(m_needed_95_arr)),
        "m_needed_for_0.002_p90_across_subsets_95pct_ci": int(np.quantile(m_needed_95_arr, 0.90)),
        "budgets": budget_results,
        "scatter_m25": scatter_m25,
    }


def make_plots(e1_all: List[Dict], e2_all: List[Dict], plots_dir: str) -> None:
    os.makedirs(plots_dir, exist_ok=True)

    # --- Plot 1: E1 Cumulative Regret Curves vs 2 ln N ---
    fig, axes = plt.subplots(2, 3, figsize=(16, 9.5), dpi=160)
    axes = axes.ravel()
    for ax, r in zip(axes, e1_all):
        T = r["T"]
        t_axis = np.arange(1, T + 1)
        b2 = r["bound_2lnN"]

        # EWA 0.5 random mean + 5-95% band
        m05 = np.array(r["random_100"]["ewa_0.5"]["mean_reg_curve"])
        lo05 = np.array(r["random_100"]["ewa_0.5"]["q05_reg_curve"])
        hi05 = np.array(r["random_100"]["ewa_0.5"]["q95_reg_curve"])
        ax.plot(t_axis, m05, color="#1f77b4", lw=2.0, label=r"EWA ($\eta=0.5$, rand mean)")
        ax.fill_between(t_axis, lo05, hi05, color="#1f77b4", alpha=0.18)

        # EWA ada random mean
        mada = np.array(r["random_100"]["ewa_ada"]["mean_reg_curve"])
        ax.plot(t_axis, mada, color="#2ca02c", lw=1.8, ls="--", label=r"EWA ($\eta=\sqrt{8\ln N/T}$)")

        # Worst adversarial EWA 0.5
        w_ord = r["worst_adv_05_order"]
        adv05 = np.array(r["adversarial"][w_ord]["ewa_0.5"]["reg_curve"])
        ax.plot(t_axis, adv05, color="#d62728", lw=1.8, ls="-.", label=f"EWA 0.5 ({w_ord})")

        # Uniform pool (clipped if huge so bound stays readable)
        munif = np.array(r["random_100"]["uniform"]["mean_reg_curve"])
        ax.plot(t_axis, munif, color="#7f7f7f", lw=1.4, ls=":", label="Uniform pool")

        # 2 ln N theoretical bound
        ax.axhline(b2, color="black", lw=1.6, ls="--", label=f"$2\\ln N = {b2:.2f}$")

        tag = " [DIAG]" if r["diagnostic_only"] else ""
        ax.set_title(f"{r['panel']}{tag}\n(N={r['N']}, T={T}, 25 tasks)", fontsize=10)
        ax.set_xlabel("Round $t$")
        ax.set_ylabel("Cumulative nRPS Regret $\\mathrm{Reg}_t^J$")
        ax.grid(True, alpha=0.35)
        ax.legend(fontsize=7.5, loc="upper left")

    fig.suptitle("Experiment 07 (E1): Cumulative nRPS Regret vs. Theoretical $2\\ln N$ Bound", fontsize=13, y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(os.path.join(plots_dir, "e1_regret_curves.png"))
    plt.close(fig)

    # --- Plot 2: E1 Per-Item Gap at T<=250 & Held-Out 5-Fold Task-CV nRPS ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5.8), dpi=160)
    names = [r["panel"] + ("*" if r["diagnostic_only"] else "") for r in e1_all]
    x = np.arange(len(names))
    w = 0.28

    theo_gap = [r["theoretical_per_item_gap_2lnN_over_T"] for r in e1_all]
    obs_rand = [r["random_100"]["ewa_0.5"]["per_item_regret_mean"] for r in e1_all]
    obs_adv = [r["worst_obs_per_item_regret_05"] for r in e1_all]

    ax1.bar(x - w, theo_gap, width=w, color="#1f77b4", label=r"Worst-case bound $2\ln N / T$")
    ax1.bar(x, obs_adv, width=w, color="#d62728", label="Observed max EWA(0.5) $\\mathrm{Reg}_T^J/T$")
    ax1.bar(x + w, obs_rand, width=w, color="#2ca02c", label="Observed rand-mean EWA(0.5)")
    ax1.axhline(0.01, color="black", lw=1.4, ls="--", label=r"Threshold $\varepsilon = 10^{-2}$")
    ax1.set_yscale("log")
    ax1.set_xticks(x)
    ax1.set_xticklabels(names, rotation=22, ha="right", fontsize=8.5)
    ax1.set_ylabel("Per-Item nRPS Gap (log scale)")
    ax1.set_title("Per-Item Regret Gap at $T \\leq 250$: Bound vs. Observed")
    ax1.grid(True, alpha=0.35)
    ax1.legend(fontsize=8)

    # Right subplot: Held-out 5-fold task-CV nRPS
    b1 = [r["cv5"]["cv5_best1_nrps"] for r in e1_all]
    e05 = [r["cv5"]["cv5_ewa05_nrps"] for r in e1_all]
    unif = [r["cv5"]["cv5_uniform_nrps"] for r in e1_all]
    hopt = [r["hindsight_opt_mix_nrps"] for r in e1_all]
    w2 = 0.20
    ax2.bar(x - 1.5 * w2, b1, width=w2, color="#1f77b4", label="Best Single (5-fold CV)")
    ax2.bar(x - 0.5 * w2, e05, width=w2, color="#2ca02c", label="EWA 0.5 $\\bar{w}$ (5-fold CV)")
    ax2.bar(x + 0.5 * w2, unif, width=w2, color="#7f7f7f", label="Uniform Pool (5-fold CV)")
    ax2.bar(x + 1.5 * w2, hopt, width=w2, color="#ff7f0e", label="Hindsight Optimal Mix $w^*$")
    ax2.set_xticks(x)
    ax2.set_xticklabels(names, rotation=22, ha="right", fontsize=8.5)
    ax2.set_ylabel("Mean Normalized RPS (lower is better)")
    ax2.set_title("Held-Out 5-Fold Task-CV nRPS (* = Diagnostic $R_{v1}$)")
    ax2.grid(True, alpha=0.35)
    ax2.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(os.path.join(plots_dir, "e1_per_item_gap_and_mixtures.png"))
    plt.close(fig)

    # --- Plot 3: E2 Ambiguity Audit (D - S_hat_25 vs Realized Held-Out Mixing Gain) ---
    fig, axes = plt.subplots(2, 3, figsize=(16, 9.5), dpi=160)
    axes = axes.ravel()
    for ax, r in zip(axes, e2_all):
        sc = r["scatter_m25"]
        pred = np.array(sc["pred_gain"])
        real = np.array(sc["real_gain_ho"])
        correct = (pred > 0) == (real > 0)

        ax.scatter(pred[correct], real[correct], s=6, alpha=0.35, color="#2ca02c", label="Sign-rule correct")
        ax.scatter(pred[~correct], real[~correct], s=8, alpha=0.45, color="#d62728", label="Sign-rule error")
        lims = [min(pred.min(), real.min()), max(pred.max(), real.max())]
        ax.plot(lims, lims, "k--", lw=1.1, alpha=0.7, label="$y=x$")
        ax.axhline(0.0, color="gray", lw=0.9)
        ax.axvline(0.0, color="gray", lw=0.9)

        b25 = r["budgets"]["m_25"]
        tag = " [DIAG]" if r["diagnostic_only"] else ""
        ax.set_title(
            f"{r['panel']}{tag}\n"
            f"$\\rho={b25['heldout_spearman_mean']:.3f}$ [{b25['boot_spearman_ci_lo']:.2f}, {b25['boot_spearman_ci_hi']:.2f}], "
            f"Acc={100*b25['heldout_sign_acc_mean']:.1f}%",
            fontsize=9.5,
        )
        ax.set_xlabel("Predicted Gain $D(w) - \\hat{S}_{25}(w)$")
        ax.set_ylabel("Held-Out Realized Mixing Gain (nRPS)")
        ax.grid(True, alpha=0.35)
        ax.legend(fontsize=7.5, loc="upper left")

    fig.suptitle("Experiment 07 (E2): Ambiguity Audit ($m=25$ Labels for $\\hat{S}$, Label-Free $D$, 3,000 Subsets/Panel)", fontsize=13, y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(os.path.join(plots_dir, "e2_ambiguity_audit.png"))
    plt.close(fig)


def main() -> None:
    t0 = time.time()
    logs_dir = os.path.join(EXP_DIR, "logs")
    plots_dir = os.path.join(EXP_DIR, "plots")
    os.makedirs(logs_dir, exist_ok=True)
    os.makedirs(plots_dir, exist_ok=True)

    panels = load_all_panels()
    write_panels_report(
        panels,
        os.path.join(logs_dir, "panels.txt"),
        os.path.join(logs_dir, "panels_manifest.json"),
    )

    e1_all = []
    e2_all = []
    for p in panels:
        print(f"Running E1 on {p.name} (N={p.N}, T={p.T}, diag={p.diagnostic_only})...", flush=True)
        e1_all.append(run_e1_panel(p))
        print(f"Running E2 on {p.name} (3,000 subsets, 2,000 task-bootstrap draws)...", flush=True)
        e2_all.append(run_e2_panel(p))

    # Apply Holm-Bonferroni correction across panels for each label budget m in {10, 25, 50}
    for m_key in ["m_10", "m_25", "m_50"]:
        pvals = [r["budgets"][m_key]["p_val_spearman_gt_0.3"] for r in e2_all]
        adj = holm_bonferroni(pvals)
        for r, pa in zip(e2_all, adj):
            r["budgets"][m_key]["holm_p_val_spearman_gt_0.3"] = pa

    # Save compact JSONs (drop full curves/scatters for compact summary JSON, keep separate full JSON)
    e1_summary = []
    for r in e1_all:
        rc = dict(r)
        rc["random_100"] = {
            k: {kk: vv for kk, vv in v.items() if not kk.endswith("_curve")}
            for k, v in r["random_100"].items()
        }
        rc["adversarial"] = {
            o: {
                alg: {kk: vv for kk, vv in d.items() if not kk.endswith("_curve")}
                for alg, d in od.items()
            }
            for o, od in r["adversarial"].items()
        }
        e1_summary.append(rc)

    e2_summary = [{k: v for k, v in r.items() if k != "scatter_m25"} for r in e2_all]

    with open(os.path.join(logs_dir, "e1_summary.json"), "w", encoding="utf-8") as f:
        json.dump(e1_summary, f, indent=2)
    with open(os.path.join(logs_dir, "e2_summary.json"), "w", encoding="utf-8") as f:
        json.dump(e2_summary, f, indent=2)

    # Write flat CSVs for easy audit
    with open(os.path.join(logs_dir, "e1_table.csv"), "w", newline="", encoding="utf-8") as f:
        fieldnames = [
            "panel", "diagnostic_only", "target_type", "N", "T", "n_tasks",
            "bound_2lnN", "theo_gap_2lnN_over_T",
            "ewa05_rand_reg_mean", "ewa05_rand_reg_max", "ewa05_adv_reg_max", "ewa05_adv_order",
            "ewa05_ratio_2lnN_max", "ewa05_obs_pi_max",
            "ewa_ada_rand_reg_mean", "ewa_ada_adv_reg_max",
            "unif_rand_reg_mean",
            "best_single_nrps", "hindsight_opt_mix_nrps", "hindsight_gain", "hindsight_gain_ci_lo", "hindsight_gain_ci_hi",
            "cv5_best1_nrps", "cv5_ewa05_nrps", "cv5_uniform_nrps", "cv5_ewa05_minus_best1", "cv5_ewa05_minus_best1_ci_lo", "cv5_ewa05_minus_best1_ci_hi",
        ]
        wcsv = csv.DictWriter(f, fieldnames=fieldnames)
        wcsv.writeheader()
        for r in e1_summary:
            wcsv.writerow({
                "panel": r["panel"],
                "diagnostic_only": r["diagnostic_only"],
                "target_type": r["target_type"],
                "N": r["N"],
                "T": r["T"],
                "n_tasks": r["n_tasks"],
                "bound_2lnN": round(r["bound_2lnN"], 6),
                "theo_gap_2lnN_over_T": round(r["theoretical_per_item_gap_2lnN_over_T"], 6),
                "ewa05_rand_reg_mean": round(r["random_100"]["ewa_0.5"]["cum_regret_mean"], 6),
                "ewa05_rand_reg_max": round(r["random_100"]["ewa_0.5"]["cum_regret_max"], 6),
                "ewa05_adv_reg_max": round(r["worst_adv_05_cum_regret"], 6),
                "ewa05_adv_order": r["worst_adv_05_order"],
                "ewa05_ratio_2lnN_max": round(max(r["random_100"]["ewa_0.5"]["cum_regret_max"], r["worst_adv_05_cum_regret"]) / r["bound_2lnN"], 6),
                "ewa05_obs_pi_max": round(r["worst_obs_per_item_regret_05"], 6),
                "ewa_ada_rand_reg_mean": round(r["random_100"]["ewa_ada"]["cum_regret_mean"], 6),
                "ewa_ada_adv_reg_max": round(r["worst_adv_ada_cum_regret"], 6),
                "unif_rand_reg_mean": round(r["random_100"]["uniform"]["cum_regret_mean"], 6),
                "best_single_nrps": round(r["best_single_nrps"], 6),
                "hindsight_opt_mix_nrps": round(r["hindsight_opt_mix_nrps"], 6),
                "hindsight_gain": round(r["hindsight_mixing_gain"], 6),
                "hindsight_gain_ci_lo": round(r["hindsight_mixing_gain_ci_lo"], 6),
                "hindsight_gain_ci_hi": round(r["hindsight_mixing_gain_ci_hi"], 6),
                "cv5_best1_nrps": round(r["cv5"]["cv5_best1_nrps"], 6),
                "cv5_ewa05_nrps": round(r["cv5"]["cv5_ewa05_nrps"], 6),
                "cv5_uniform_nrps": round(r["cv5"]["cv5_uniform_nrps"], 6),
                "cv5_ewa05_minus_best1": round(r["cv5"]["cv5_ewa05_minus_best1"], 6),
                "cv5_ewa05_minus_best1_ci_lo": round(r["cv5"]["cv5_ewa05_minus_best1_ci_lo"], 6),
                "cv5_ewa05_minus_best1_ci_hi": round(r["cv5"]["cv5_ewa05_minus_best1_ci_hi"], 6),
            })

    with open(os.path.join(logs_dir, "e2_table.csv"), "w", newline="", encoding="utf-8") as f:
        fieldnames = [
            "panel", "diagnostic_only", "N", "T", "m_labels",
            "max_id_err", "frac_pos_gain",
            "heldout_spearman", "boot_spearman_ci_lo", "boot_spearman_ci_hi", "holm_p_gt_0.3",
            "heldout_sign_acc", "boot_sign_acc_ci_lo", "boot_sign_acc_ci_hi",
            "precision", "recall", "false_mix_rate",
            "mae_S", "frac_S_within_0.002",
            "m_needed_0.002_med50", "m_needed_0.002_ci95_med",
            "mean_gain_rule", "mean_gain_always_mix",
        ]
        wcsv = csv.DictWriter(f, fieldnames=fieldnames)
        wcsv.writeheader()
        for r in e2_summary:
            for m_key in ["m_10", "m_25", "m_50"]:
                b = r["budgets"][m_key]
                wcsv.writerow({
                    "panel": r["panel"],
                    "diagnostic_only": r["diagnostic_only"],
                    "N": r["N"],
                    "T": r["T"],
                    "m_labels": b["m"],
                    "max_id_err": f"{r['max_ambiguity_identity_err']:.2e}",
                    "frac_pos_gain": round(r["frac_subsets_beating_best_in_subset"], 4),
                    "heldout_spearman": round(b["heldout_spearman_mean"], 4),
                    "boot_spearman_ci_lo": round(b["boot_spearman_ci_lo"], 4),
                    "boot_spearman_ci_hi": round(b["boot_spearman_ci_hi"], 4),
                    "holm_p_gt_0.3": round(b["holm_p_val_spearman_gt_0.3"], 6),
                    "heldout_sign_acc": round(b["heldout_sign_acc_mean"], 4),
                    "boot_sign_acc_ci_lo": round(b["boot_sign_acc_ci_lo"], 4),
                    "boot_sign_acc_ci_hi": round(b["boot_sign_acc_ci_hi"], 4),
                    "precision": round(b["precision_mean"], 4),
                    "recall": round(b["recall_mean"], 4),
                    "false_mix_rate": round(b["false_mix_rate_mean"], 4),
                    "mae_S": round(b["mae_S_mean"], 5),
                    "frac_S_within_0.002": round(b["frac_S_within_0.002"], 4),
                    "m_needed_0.002_med50": r["m_needed_for_0.002_median_across_subsets_50pct_err"],
                    "m_needed_0.002_ci95_med": r["m_needed_for_0.002_median_across_subsets_95pct_ci"],
                    "mean_gain_rule": round(b["mean_nrps_gain_following_rule"], 5),
                    "mean_gain_always_mix": round(b["mean_nrps_gain_always_mix"], 5),
                })

    make_plots(e1_all, e2_all, plots_dir)
    elapsed = time.time() - t0
    print(f"\nCompleted Experiment 07 in {elapsed:.1f}s (SEED={SEED}, N_PERMS={N_PERMS}, N_BOOT={N_BOOT}, N_SUBSETS={N_SUBSETS}).")

    print("\n=== E1 SUMMARY ===")
    for r in e1_summary:
        tag = "[DIAG]" if r["diagnostic_only"] else "[PRIM]"
        print(
            f"{tag} {r['panel']:24s} N={r['N']:2d} T={r['T']:3d} | "
            f"2lnN={r['bound_2lnN']:.3f} | EWA0.5 rand={r['random_100']['ewa_0.5']['cum_regret_mean']:.3f} "
            f"adv={r['worst_adv_05_cum_regret']:.3f} ({100*max(r['random_100']['ewa_0.5']['cum_regret_max'], r['worst_adv_05_cum_regret'])/r['bound_2lnN']:.1f}% of 2lnN) | "
            f"2lnN/T={r['theoretical_per_item_gap_2lnN_over_T']:.4f} obs_pi_max={r['worst_obs_per_item_regret_05']:.4f} | "
            f"G_T/T={r['hindsight_mixing_gain']:.5f} [{r['hindsight_mixing_gain_ci_lo']:.5f}, {r['hindsight_mixing_gain_ci_hi']:.5f}]"
        )

    print("\n=== E2 SUMMARY (m=25 labels) ===")
    for r in e2_summary:
        tag = "[DIAG]" if r["diagnostic_only"] else "[PRIM]"
        b25 = r["budgets"]["m_25"]
        print(
            f"{tag} {r['panel']:24s} | id_err={r['max_ambiguity_identity_err']:.1e} | "
            f"rho_ho={b25['heldout_spearman_mean']:.3f} CI=[{b25['boot_spearman_ci_lo']:.3f}, {b25['boot_spearman_ci_hi']:.3f}] "
            f"(Holm p={b25['holm_p_val_spearman_gt_0.3']:.4f}) | "
            f"acc_ho={100*b25['heldout_sign_acc_mean']:.1f}% CI=[{100*b25['boot_sign_acc_ci_lo']:.1f}%, {100*b25['boot_sign_acc_ci_hi']:.1f}%] | "
            f"m(+-0.002, 50%/95%)={r['m_needed_for_0.002_median_across_subsets_50pct_err']}/{r['m_needed_for_0.002_median_across_subsets_95pct_ci']}"
        )


if __name__ == "__main__":
    main()
