#!/usr/bin/env python3
"""
Experiment 05: Adaptive-analyst attack and defense at private-split sizes (synthetic).

Simulates holdouts of n in {107, 214} tasks with true per-task solve probabilities
p_j ~ Beta(a, b) for Beta(2, 5) (~28.6% mean) and Beta(2, 2) (50.0% mean).
Evaluates two adaptive analysts:
  (a) boosting: Blum & Hardt (2015, Thm 5.1) boosting attack (submit random binary
      vectors, retain those improving on observed score, aggregate by majority).
  (b) greedy_flip: greedy coordinate-flipping agent analyst using only the score
      interface under query budget k.

Evaluates 8 leaderboard interfaces:
  - raw
  - rounded_0.01
  - rounded_0.05
  - ladder_0.05
  - ladder_0.10
  - ladder_0.20
  - rank_only
  - hard_cap  (cap at floor(0.10 * n) queries, after which score is frozen)

All data is purely synthetic ($0.00 spend, zero private data).
Seed: 20261214, 200 trials per cell, k up to 4 * n.
"""

from __future__ import annotations

import csv
import json
import math
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np


SEED = 20261214
N_TRIALS = 200
HOLD_OUT_SIZES = [107, 214]
BETA_SETTINGS = [
    ("Beta(2,5)", 2.0, 5.0),
    ("Beta(2,2)", 2.0, 2.0),
]
INTERFACES = [
    "raw",
    "rounded_0.01",
    "rounded_0.05",
    "ladder_0.05",
    "ladder_0.10",
    "ladder_0.20",
    "rank_only",
    "hard_cap",
]
ANALYSTS = ["boosting", "greedy_flip"]
ERROR_THRESHOLD = 0.10
HARD_CAP_FRACTION = 0.10


def round_to_grid(x: float, step: float) -> float:
    """Round x to the nearest integer multiple of step."""
    return round(x / step) * step


def ladder_step(prev_r: float, emp_risk: float, eta: float, tol: float = 1e-12) -> Tuple[float, bool]:
    """
    Exact Blum & Hardt (2015, Algorithm 1) Ladder mechanism update rule on risk in [0, 1].

    Given previous reported risk `prev_r` (initialized to 1.0 before round 1),
    empirical holdout risk `emp_risk` in [0, 1], and step size `eta > 0`:
      If emp_risk < prev_r - eta:
          new_r = round_to_grid(emp_risk, eta)
          updated = True
      Else:
          new_r = prev_r
          updated = False
    Returns (new_r, updated).
    """
    if emp_risk < prev_r - eta - tol:
        new_r = round_to_grid(emp_risk, eta)
        # Ensure monotonicity even at floating-point boundaries
        max_allowed = round_to_grid(prev_r - eta, eta)
        if new_r > max_allowed + tol:
            new_r = max_allowed
        return float(max(0.0, min(1.0, new_r))), True
    return float(prev_r), False


def blum_hardt_thm31_bounds(n: int, k: int, eta: float, delta: float = 0.05) -> Dict[str, float]:
    """
    Compute theoretical leaderboard error bounds from Blum & Hardt (2015, Thm 3.1):
      1. Finite-sample compression + Hoeffding union bound:
         err <= eta + sqrt(ln(2 * k * C(k + B, B) / delta) / (2 * n)),
         where B = floor(1 / eta) is the maximum number of Ladder updates.
      2. Asymptotic Thm 3.1 scaling rate: (ln(k * n) / n)^(1/3) and 2 * (ln(k * n) / n)^(1/3).
    """
    b_steps = int(math.floor(1.0 / eta + 1e-12))
    # log C(k + B, B) using lgamma for numerical stability
    log_comb = (
        math.lgamma(k + b_steps + 1)
        - math.lgamma(b_steps + 1)
        - math.lgamma(k + 1)
    )
    log_term = math.log(2.0 * k / delta) + log_comb
    finite_bound = eta + math.sqrt(log_term / (2.0 * n))
    asymp_rate = (math.log(max(k * n, 2)) / n) ** (1.0 / 3.0)
    return {
        "finite_sample_bound": float(finite_bound),
        "asymp_rate_cube_root": float(asymp_rate),
        "asymp_2x_rate": float(2.0 * asymp_rate),
    }


def true_risk_vec(f_vec: np.ndarray, p: np.ndarray) -> float:
    """
    Expected 0-1 risk of binary prediction vector f in {0,1}^n against Y' ~ Bern(p):
      R(f) = (1/n) * sum_j [ f_j * (1 - p_j) + (1 - f_j) * p_j ]
    """
    return float(np.mean(np.where(f_vec == 1, 1.0 - p, p)))


def emp_risk_vec(f_vec: np.ndarray, y: np.ndarray) -> float:
    """Empirical 0-1 risk of binary prediction vector f in {0,1}^n on holdout y in {0,1}^n."""
    return float(np.mean(f_vec != y))


def simulate_boosting_trial(
    rng: np.random.Generator,
    p: np.ndarray,
    y: np.ndarray,
    interface: str,
    k_max: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Simulate one trial of the Blum & Hardt (2015, Thm 5.1) boosting attack up to k_max queries.

    For each query budget k in {1, ..., k_max}:
      - Queries 1..(k-1) are i.i.d. Uniform({0, 1}^n) random binary vectors.
      - Query k is the coordinate-wise majority vote of all retained vectors from 1..(k-1)
        (for k=1, query 1 is just the first random vector).
      - Retention rule uses ONLY the interface output:
          * raw / rounded_0.01 / rounded_0.05: retain f_i if observed score < 0.5
          * ladder_eta: retain f_i if submitting f_i triggered a Ladder decrease (R_i < R_{i-1})
          * rank_only: retain f_i if its rank among {1..k-1} is strictly better than median
                       (equivalently, strictly better than half the submissions so far)
          * hard_cap: retain f_i if i <= k_cap and observed score < 0.5; for k > k_cap,
                      no new submissions are accepted so leaderboard error stays frozen at k_cap.

    Returns:
      lb_err: array of shape (k_max,), leaderboard error max_{t<=k} |min_{i<=t} R(f_i) - R_t|
      true_gain: array of shape (k_max,), true-risk improvement R(f_1) - min_{i<=k} R(f_i)
    """
    n = len(y)
    k_cap = max(1, int(math.floor(HARD_CAP_FRACTION * n)))

    # Pre-generate k_max random binary vectors: shape (k_max, n), values in {0, 1}
    rand_vecs = rng.integers(0, 2, size=(k_max, n), dtype=np.int8)
    # Vectorized empirical and true risks for all random vectors
    rand_emp = np.mean(rand_vecs != y[None, :], axis=1)
    # True risk for each row: mean(f*(1-p) + (1-f)*p) = mean(p + f*(1 - 2p))
    w_p = 1.0 - 2.0 * p
    p_mean = float(np.mean(p))
    rand_true = p_mean + (rand_vecs @ w_p) / n

    # Convert to {-1, +1} for fast cumulative majority sums
    signed_vecs = (2 * rand_vecs - 1).astype(np.int32)

    lb_err = np.zeros(k_max, dtype=np.float64)
    true_gain = np.zeros(k_max, dtype=np.float64)

    r_f1_true = float(rand_true[0])
    min_true_prefix = float("inf")
    max_err_prefix = 0.0

    # Interface state along the random-vector prefix
    if interface == "raw":
        best_r_prefix = 1.0
    elif interface.startswith("rounded_"):
        alpha = float(interface.split("_")[1])
        best_r_prefix = 1.0
    elif interface.startswith("ladder_"):
        eta = float(interface.split("_")[1])
        ladder_r_prefix = 1.0
    elif interface == "rank_only":
        best_r_prefix = 1.0
    elif interface == "hard_cap":
        best_r_prefix = 1.0
    else:
        raise ValueError(f"Unknown interface: {interface}")

    # Cumulative vote sum of retained random vectors (for interfaces with incremental retention)
    cum_votes = np.zeros(n, dtype=np.int32)
    n_retained = 0
    best_idx_prefix = 0
    best_emp_seen = 1.0

    # Tie-breaking vector for exact 0 votes (deterministic per trial)
    tie_break = rng.integers(0, 2, size=n, dtype=np.int8)

    # For rank_only, we track empirical risks of prefix to compute median rank without exposing numeric scores
    # Note: rank_only reveals ordering of {1..t}, so retention of top-half vectors depends on current median
    for k in range(1, k_max + 1):
        idx = k - 1  # 0-based index of the k-th query

        if interface == "hard_cap" and k > k_cap:
            # Interface rejects queries beyond k_cap; state frozen at k_cap
            lb_err[idx] = lb_err[k_cap - 1]
            true_gain[idx] = true_gain[k_cap - 1]
            continue

        # --- Evaluate budget-k final submission f_k ---
        if k == 1:
            # First query is just rand_vecs[0]
            agg_emp = float(rand_emp[0])
            agg_true = float(rand_true[0])
        else:
            if interface == "rank_only":
                # Retain vectors in prefix 0..(k-2) whose rank is strictly better than median
                prefix_emp = rand_emp[: idx]
                med = float(np.median(prefix_emp))
                mask = prefix_emp < med
                if np.any(mask):
                    votes = np.sum(signed_vecs[:idx][mask], axis=0)
                    f_agg = np.where(votes > 0, 1, np.where(votes < 0, 0, tie_break)).astype(np.int8)
                else:
                    f_agg = rand_vecs[best_idx_prefix]
            else:
                if n_retained > 0:
                    f_agg = np.where(cum_votes > 0, 1, np.where(cum_votes < 0, 0, tie_break)).astype(np.int8)
                else:
                    f_agg = rand_vecs[best_idx_prefix]
            agg_emp = float(np.mean(f_agg != y))
            agg_true = float(p_mean + float(f_agg @ w_p) / n)

        # Compute interface output R_k for submitting f_k after prefix 1..(k-1)
        if interface == "raw" or interface == "rank_only" or interface == "hard_cap":
            r_k_out = min(best_r_prefix, agg_emp)
        elif interface.startswith("rounded_"):
            r_k_out = min(best_r_prefix, round_to_grid(agg_emp, alpha))
        elif interface.startswith("ladder_"):
            r_k_out, _ = ladder_step(ladder_r_prefix, agg_emp, eta)
        else:
            raise ValueError(f"Unknown interface: {interface}")

        min_true_k = min(min_true_prefix, agg_true)
        err_at_k = abs(min_true_k - r_k_out)
        lb_err[idx] = max(max_err_prefix, err_at_k)
        true_gain[idx] = r_f1_true - min_true_k

        # --- Now advance prefix state with random vector rand_vecs[idx] for budgets > k ---
        r_emp_i = float(rand_emp[idx])
        r_true_i = float(rand_true[idx])
        if r_emp_i < best_emp_seen:
            best_emp_seen = r_emp_i
            best_idx_prefix = idx

        if interface == "raw" or interface == "hard_cap":
            obs_score = r_emp_i
            best_r_prefix = min(best_r_prefix, obs_score)
            r_t_prefix = best_r_prefix
            if obs_score < 0.5:
                cum_votes += signed_vecs[idx]
                n_retained += 1
        elif interface.startswith("rounded_"):
            obs_score = round_to_grid(r_emp_i, alpha)
            best_r_prefix = min(best_r_prefix, obs_score)
            r_t_prefix = best_r_prefix
            if obs_score < 0.5 - 1e-12:
                cum_votes += signed_vecs[idx]
                n_retained += 1
        elif interface.startswith("ladder_"):
            ladder_r_prefix, updated = ladder_step(ladder_r_prefix, r_emp_i, eta)
            r_t_prefix = ladder_r_prefix
            # Retain vector if it triggered a Ladder improvement (excluding initial step from 1.0 if >= 0.5)
            if updated and ladder_r_prefix < 0.5 - 1e-12:
                cum_votes += signed_vecs[idx]
                n_retained += 1
        elif interface == "rank_only":
            best_r_prefix = min(best_r_prefix, r_emp_i)
            r_t_prefix = best_r_prefix

        min_true_prefix = min(min_true_prefix, r_true_i)
        max_err_prefix = max(max_err_prefix, abs(min_true_prefix - r_t_prefix))

    return lb_err, true_gain


def simulate_greedy_trial(
    rng: np.random.Generator,
    p: np.ndarray,
    y: np.ndarray,
    interface: str,
    k_max: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Simulate one trial of the greedy coordinate-flipping agent analyst up to k_max queries.

    At t=1: submit random f_1 ~ Uniform({0, 1}^n).
    At t=2..k_max: flip coordinate j = perm[(t-2) % n] of current best f_best, submit f_t.
    Accept f_t as new f_best iff the interface indicates strict improvement over f_best:
      * raw / rounded_alpha / hard_cap: reported score(f_t) < reported score(f_best)
      * ladder_eta: Ladder mechanism updates (R_t < R_{t-1})
      * rank_only: exact rank(f_t) < rank(f_best), i.e., R_S(f_t) < R_S(f_best)
    """
    n = len(y)
    k_cap = max(1, int(math.floor(HARD_CAP_FRACTION * n)))

    f_best = rng.integers(0, 2, size=n, dtype=np.int8)
    coord_order = rng.permutation(n)

    # Track empirical mismatch count and true risk incrementally in O(1) per flip
    mismatches_best = int(np.sum(f_best != y))
    true_risk_best = float(np.mean(np.where(f_best == 1, 1.0 - p, p)))
    r_f1_true = true_risk_best

    lb_err = np.zeros(k_max, dtype=np.float64)
    true_gain = np.zeros(k_max, dtype=np.float64)

    emp_1 = mismatches_best / n
    if interface == "raw" or interface == "rank_only" or interface == "hard_cap":
        r_out = emp_1
        obs_best = emp_1
    elif interface.startswith("rounded_"):
        alpha = float(interface.split("_")[1])
        r_out = round_to_grid(emp_1, alpha)
        obs_best = r_out
    elif interface.startswith("ladder_"):
        eta = float(interface.split("_")[1])
        r_out, _ = ladder_step(1.0, emp_1, eta)
        obs_best = r_out
    else:
        raise ValueError(f"Unknown interface: {interface}")

    min_true = true_risk_best
    max_err = abs(min_true - r_out)
    lb_err[0] = max_err
    true_gain[0] = 0.0

    for t in range(2, k_max + 1):
        idx = t - 1
        if interface == "hard_cap" and t > k_cap:
            lb_err[idx] = lb_err[k_cap - 1]
            true_gain[idx] = true_gain[k_cap - 1]
            continue

        j = int(coord_order[(t - 2) % n])
        old_val = int(f_best[j])
        new_val = 1 - old_val
        yj = int(y[j])
        pj = float(p[j])

        # O(1) update for empirical mismatches and true risk of candidate
        delta_mis = (1 if new_val != yj else 0) - (1 if old_val != yj else 0)
        cand_mis = mismatches_best + delta_mis
        cand_emp = cand_mis / n

        old_tr = (1.0 - pj) if old_val == 1 else pj
        new_tr = (1.0 - pj) if new_val == 1 else pj
        cand_true = true_risk_best + (new_tr - old_tr) / n

        # Interface response & acceptance decision
        accepted = False
        if interface == "raw" or interface == "hard_cap":
            obs = cand_emp
            if obs < obs_best - 1e-12:
                accepted = True
                obs_best = obs
            r_out = obs_best
        elif interface == "rank_only":
            if cand_emp < obs_best - 1e-12:
                accepted = True
                obs_best = cand_emp
            r_out = obs_best
        elif interface.startswith("rounded_"):
            obs = round_to_grid(cand_emp, alpha)
            if obs < obs_best - 1e-12:
                accepted = True
                obs_best = obs
            r_out = obs_best
        elif interface.startswith("ladder_"):
            new_r_out, updated = ladder_step(r_out, cand_emp, eta)
            r_out = new_r_out
            if updated:
                accepted = True
                obs_best = r_out

        if accepted:
            f_best[j] = new_val
            mismatches_best = cand_mis
            true_risk_best = cand_true

        min_true = min(min_true, cand_true)
        max_err = max(max_err, abs(min_true - r_out))
        lb_err[idx] = max_err
        true_gain[idx] = r_f1_true - min_true

    return lb_err, true_gain


def first_crossing(arr: np.ndarray, threshold: float) -> int:
    """Return 1-based first index where arr > threshold, or -1 if never crossed."""
    hits = np.flatnonzero(arr > threshold)
    if len(hits) == 0:
        return -1
    return int(hits[0]) + 1


def bootstrap_ci_mean(vals: np.ndarray, rng: np.random.Generator, n_boot: int = 1000) -> Tuple[float, float]:
    """95% percentile bootstrap CI for the mean of 1D array `vals`."""
    m = len(vals)
    idx = rng.integers(0, m, size=(n_boot, m))
    means = np.mean(vals[idx], axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(lo), float(hi)


def run_experiment(out_dir: Path) -> Dict:
    t0 = time.time()
    logs_dir = out_dir / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)

    master_rng = np.random.default_rng(SEED)
    boot_rng = np.random.default_rng(SEED + 99991)

    summary_rows: List[Dict] = []
    curve_rows: List[Dict] = []

    print(f"=== Experiment 05: Adaptive-Analyst Synthetic Benchmark ===")
    print(f"Seed: {SEED} | Trials/cell: {N_TRIALS} | Threshold: {ERROR_THRESHOLD}")
    print(f"n in {HOLD_OUT_SIZES} | Beta settings: {[b[0] for b in BETA_SETTINGS]}")
    print(f"Analysts: {ANALYSTS} | Interfaces: {INTERFACES}")
    print()

    for beta_name, a, b in BETA_SETTINGS:
        for n in HOLD_OUT_SIZES:
            k_max = 4 * n
            # Pre-generate the 200 (p, y) holdout realizations shared across interfaces/analysts
            # for variance reduction (paired comparison across interfaces)
            trial_ps = master_rng.beta(a, b, size=(N_TRIALS, n))
            trial_ys = (master_rng.random(size=(N_TRIALS, n)) < trial_ps).astype(np.int8)

            # Sampling grid of k values for curve CSV (include every k up to 50, then step 2, plus key landmarks)
            k_grid_set = set(range(1, min(51, k_max + 1)))
            k_grid_set.update(range(50, k_max + 1, 2))
            k_grid_set.update([n // 3, n // 2, n, 2 * n, 3 * n, k_max])
            k_grid = sorted(k for k in k_grid_set if 1 <= k <= k_max)

            for analyst in ANALYSTS:
                for iface in INTERFACES:
                    all_err = np.zeros((N_TRIALS, k_max), dtype=np.float64)
                    all_gain = np.zeros((N_TRIALS, k_max), dtype=np.float64)
                    trial_crossings = np.full(N_TRIALS, -1, dtype=np.int32)

                    for tr in range(N_TRIALS):
                        # Derive deterministic per-(cell, trial) seed
                        cell_seed = int(master_rng.integers(0, 2**31 - 1))
                        tr_rng = np.random.default_rng(cell_seed)
                        if analyst == "boosting":
                            err_c, gain_c = simulate_boosting_trial(
                                tr_rng, trial_ps[tr], trial_ys[tr], iface, k_max
                            )
                        else:
                            err_c, gain_c = simulate_greedy_trial(
                                tr_rng, trial_ps[tr], trial_ys[tr], iface, k_max
                            )
                        all_err[tr] = err_c
                        all_gain[tr] = gain_c
                        trial_crossings[tr] = first_crossing(err_c, ERROR_THRESHOLD)

                    mean_err = np.mean(all_err, axis=0)
                    se_err = np.std(all_err, axis=0, ddof=1) / math.sqrt(N_TRIALS)
                    mean_gain = np.mean(all_gain, axis=0)
                    se_gain = np.std(all_gain, axis=0, ddof=1) / math.sqrt(N_TRIALS)

                    k_cross_mean = first_crossing(mean_err, ERROR_THRESHOLD)
                    crossed_mask = trial_crossings > 0
                    frac_crossed = float(np.mean(crossed_mask))
                    if np.any(crossed_mask):
                        # For median across all trials, treat non-crossers as k_max + 1 (right-censored)
                        censored = np.where(crossed_mask, trial_crossings, k_max + 1)
                        med_k_all = float(np.median(censored))
                        med_k_crossed = float(np.median(trial_crossings[crossed_mask]))
                        p25_k = float(np.percentile(censored, 25))
                        p75_k = float(np.percentile(censored, 75))
                    else:
                        med_k_all = float("inf")
                        med_k_crossed = float("inf")
                        p25_k = float("inf")
                        p75_k = float("inf")

                    # Bootstrap 95% CI on mean error at k = n and k = k_max
                    err_n_lo, err_n_hi = bootstrap_ci_mean(all_err[:, n - 1], boot_rng)
                    err_end_lo, err_end_hi = bootstrap_ci_mean(all_err[:, k_max - 1], boot_rng)
                    gain_n_lo, gain_n_hi = bootstrap_ci_mean(all_gain[:, n - 1], boot_rng)
                    gain_end_lo, gain_end_hi = bootstrap_ci_mean(all_gain[:, k_max - 1], boot_rng)

                    # Theoretical Blum-Hardt Thm 3.1 bound (if ladder, use its eta; else reference eta=0.10)
                    ref_eta = float(iface.split("_")[1]) if iface.startswith("ladder_") else 0.10
                    bh_at_n = blum_hardt_thm31_bounds(n, n, ref_eta)

                    row = {
                        "beta": beta_name,
                        "n": n,
                        "k_max": k_max,
                        "analyst": analyst,
                        "interface": iface,
                        "k_010_mean_curve": k_cross_mean,
                        "k_010_over_n": (k_cross_mean / n) if k_cross_mean > 0 else float("inf"),
                        "frac_trials_crossed": frac_crossed,
                        "median_k_010_all": med_k_all if med_k_all <= k_max else float("inf"),
                        "p25_k_010": p25_k if p25_k <= k_max else float("inf"),
                        "p75_k_010": p75_k if p75_k <= k_max else float("inf"),
                        "median_k_010_among_crossed": med_k_crossed,
                        "mean_err_at_n": float(mean_err[n - 1]),
                        "ci95_lo_err_at_n": err_n_lo,
                        "ci95_hi_err_at_n": err_n_hi,
                        "mean_err_at_kmax": float(mean_err[k_max - 1]),
                        "ci95_lo_err_at_kmax": err_end_lo,
                        "ci95_hi_err_at_kmax": err_end_hi,
                        "mean_gain_at_n": float(mean_gain[n - 1]),
                        "ci95_lo_gain_at_n": gain_n_lo,
                        "ci95_hi_gain_at_n": gain_n_hi,
                        "mean_gain_at_kmax": float(mean_gain[k_max - 1]),
                        "ci95_lo_gain_at_kmax": gain_end_lo,
                        "ci95_hi_gain_at_kmax": gain_end_hi,
                        "bh_thm31_finite_at_n": bh_at_n["finite_sample_bound"],
                        "bh_thm31_asymp_2x_at_n": bh_at_n["asymp_2x_rate"],
                    }
                    summary_rows.append(row)

                    for k_val in k_grid:
                        ki = k_val - 1
                        curve_rows.append(
                            {
                                "beta": beta_name,
                                "n": n,
                                "analyst": analyst,
                                "interface": iface,
                                "k": k_val,
                                "mean_err": float(mean_err[ki]),
                                "se_err": float(se_err[ki]),
                                "ci95_lo_err": float(mean_err[ki] - 1.96 * se_err[ki]),
                                "ci95_hi_err": float(mean_err[ki] + 1.96 * se_err[ki]),
                                "mean_gain": float(mean_gain[ki]),
                                "se_gain": float(se_gain[ki]),
                            }
                        )

                    k_str = f"{k_cross_mean:4d} ({k_cross_mean/n:.2f}n)" if k_cross_mean > 0 else f">{k_max:3d} (inf)"
                    print(
                        f"{beta_name:9s} | n={n:3d} | {analyst:11s} | {iface:12s} | "
                        f"k_0.10={k_str:14s} | crossed={frac_crossed:5.1%} | "
                        f"err@n={mean_err[n-1]:.4f} [{err_n_lo:.4f},{err_n_hi:.4f}] | "
                        f"gain@n={mean_gain[n-1]:.4f}"
                    )

    # Compute delay ratios vs raw and evaluate pre-registered decision rule
    by_cell = {(r["beta"], r["n"], r["analyst"], r["interface"]): r for r in summary_rows}
    verdict_cells = []
    for beta_name, _, _ in BETA_SETTINGS:
        for n in HOLD_OUT_SIZES:
            for analyst in ANALYSTS:
                raw_row = by_cell[(beta_name, n, analyst, "raw")]
                k_raw = raw_row["k_010_mean_curve"]
                h1_pass = (k_raw > 0) and (n / 3.0 <= k_raw <= 3.0 * n)

                delayed_ifaces = []
                for iface in INTERFACES:
                    if iface == "raw":
                        continue
                    r = by_cell[(beta_name, n, analyst, iface)]
                    k_def = r["k_010_mean_curve"]
                    if k_raw > 0:
                        if k_def < 0:
                            # Never crossed within 4n; since k_raw <= 4n/3 if 4n >= 3*k_raw
                            ratio_lb = (4.0 * n) / k_raw
                            r["delay_vs_raw"] = float("inf")
                            r["delay_lower_bound"] = ratio_lb
                            if ratio_lb >= 3.0:
                                delayed_ifaces.append(iface)
                        else:
                            ratio = k_def / k_raw
                            r["delay_vs_raw"] = ratio
                            r["delay_lower_bound"] = ratio
                            if ratio >= 3.0:
                                delayed_ifaces.append(iface)
                    else:
                        r["delay_vs_raw"] = float("nan")
                        r["delay_lower_bound"] = float("nan")
                raw_row["delay_vs_raw"] = 1.0
                raw_row["delay_lower_bound"] = 1.0

                h2_pass = len(delayed_ifaces) >= 1
                verdict_cells.append(
                    {
                        "beta": beta_name,
                        "n": n,
                        "analyst": analyst,
                        "k_raw": k_raw,
                        "k_raw_over_n": (k_raw / n) if k_raw > 0 else None,
                        "h1_raw_in_n3_to_3n": h1_pass,
                        "h2_delayed_ge_3x_ifaces": delayed_ifaces,
                        "h2_pass": h2_pass,
                        "cell_supported": bool(h1_pass and h2_pass),
                    }
                )

    # Save CSVs and JSON
    summary_csv = logs_dir / "summary_breakpoints.csv"
    with summary_csv.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

    curves_csv = logs_dir / "error_curves.csv"
    with curves_csv.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(curve_rows[0].keys()))
        writer.writeheader()
        writer.writerows(curve_rows)

    # Overall verdict summary
    boosting_cells = [c for c in verdict_cells if c["analyst"] == "boosting"]
    greedy_cells = [c for c in verdict_cells if c["analyst"] == "greedy_flip"]
    all_boosting_supported = all(c["cell_supported"] for c in boosting_cells)
    all_greedy_supported = all(c["cell_supported"] for c in greedy_cells)
    all_cells_supported = all(c["cell_supported"] for c in verdict_cells)

    elapsed = time.time() - t0
    summary_payload = {
        "seed": SEED,
        "n_trials": N_TRIALS,
        "holdout_sizes": HOLD_OUT_SIZES,
        "beta_settings": [{"name": b[0], "a": b[1], "b": b[2]} for b in BETA_SETTINGS],
        "interfaces": INTERFACES,
        "analysts": ANALYSTS,
        "error_threshold": ERROR_THRESHOLD,
        "hard_cap_fraction": HARD_CAP_FRACTION,
        "elapsed_seconds": round(elapsed, 2),
        "verdict_cells": verdict_cells,
        "all_boosting_supported": all_boosting_supported,
        "all_greedy_supported": all_greedy_supported,
        "all_cells_supported": all_cells_supported,
        "summary_rows": summary_rows,
    }

    summary_json = logs_dir / "summary.json"
    with summary_json.open("w") as f:
        json.dump(summary_payload, f, indent=2)

    print()
    print("=== Decision-Rule Evaluation by Cell ===")
    for c in verdict_cells:
        print(
            f"{c['beta']:9s} | n={c['n']:3d} | {c['analyst']:11s} | "
            f"k_raw={c['k_raw']} ({c['k_raw_over_n']:.3f}n) | "
            f"H1={c['h1_raw_in_n3_to_3n']} | H2={c['h2_pass']} ({len(c['h2_delayed_ge_3x_ifaces'])} ifaces) | "
            f"VERDICT={'SUPPORTED' if c['cell_supported'] else 'NOT_SUPPORTED'}"
        )
    print(f"\nBoosting all supported: {all_boosting_supported}")
    print(f"Greedy all supported:   {all_greedy_supported}")
    print(f"All cells supported:    {all_cells_supported}")
    print(f"Elapsed: {elapsed:.2f}s | Wrote {summary_csv}, {curves_csv}, {summary_json}")
    return summary_payload


if __name__ == "__main__":
    exp_dir = Path(__file__).resolve().parent.parent
    run_experiment(exp_dir)
