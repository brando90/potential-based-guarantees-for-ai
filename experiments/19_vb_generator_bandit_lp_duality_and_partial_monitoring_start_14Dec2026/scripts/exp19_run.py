#!/usr/bin/env python3
"""Experiment 19: VeriBench-Infinity Generator-Bandit LP Duality and
Exact Rational Partial-Monitoring Observability Audit + IPW WSR Hack-Gap Bracket.

Pre-registered protocol: PROTOCOL.md (locked 12-14-2026 11:12 PST, seed=20261214).
Reads public sibling dataset in-place read-only:
  /Users/brandomiranda/veribench/experiments/200_vb255_master_contract_entailment_start_09Dec2026/results/paired.csv
Strictly zero private vb-priv data.
"""

from __future__ import annotations

import csv
import json
import math
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import linprog

EXP_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = EXP_DIR / "results"
PUBLIC_VB255_PAIRED_CSV = Path(
    "/Users/brandomiranda/veribench/experiments/"
    "200_vb255_master_contract_entailment_start_09Dec2026/results/paired.csv"
)
SEED = 20261214


# =============================================================================
# Part A: VB-Inf Generator-Bandit Replay & Exact LP Minimax Duality
# =============================================================================

@dataclass(frozen=True)
class VBInfGameSpec:
    arm_names: Tuple[str, ...]
    defender_names: Tuple[str, ...]
    U: np.ndarray          # shape (A, M), values in [0, 1]
    features: np.ndarray   # shape (A, D), contextual arm features for SquareCB/IGW
    citations: Dict[str, str]


def build_vbinf_payoff_matrix(rare_trigger_agent_eval: float = 18 / 24) -> VBInfGameSpec:
    """Calibrate VB-Inf generator-bandit arms to empirical fault-escape rates in
    paper_latex_and_notes/memos/veribench.md (§1.2, §4.1, §7 Exp 3):
      - Exp 18: kernel decide 19/24 vs testing 3/24 at 10^2-10^3 (escape gap 16/24=66.7%),
                and 16/24 at 10^4 (escape gap 3/24=12.5%).
      - Exp 20: proof 24/24 vs testing/fuzzing 6/24 (18/24 = 75.0% escape; 6/24 are x==K literals).
      - Exp 22: testing misses 4/280 = 1.43% (CI 0.4-3.6%) of real IOI gold-program mutants.
      - Exp 24: plain testing catches 17/23 real agent bugs; 6/23 = 26.1% slip past every test.
      - Dead arms: zero-yield mutation configurations (vacuous spec, non-compiling mutant,
                   trivial DT-killed mutant) that LP duality & dead-arm audit flag.

    Primary calibration sets rare_trigger_agent_eval = 18/24 (strictly matching veribench.md
    across all 4 defender columns -> v* = 18/24 = 0.75). Sensitivity analysis sets
    rare_trigger_agent_eval = 15/24 (modeling a symbolic literal solver -> v* = 81/128 = 0.6328125).
    """
    arm_names = (
        "exp20_rare_trigger_2e64",    # Exp 20 non-literal 2^32-2^64 rare trigger (18/24 = 0.750)
        "exp18_onept_modulo",         # Exp 18 one-point/modulo (16/24 at 1e3, 3/24 at 1e4)
        "exp24_organic_agent_bug",    # Exp 24 real agent bugs slipping past tests (6/23 = 0.261)
        "exp22_ioi_single_site",      # Exp 22 real IOI single-site mutants (4/280 = 0.0143)
        "exp20_literal_eq_K",         # Exp 20 x==K literal trigger (caught by fuzzing/1e4)
        "dead_vacuous_spec",          # Dead arm: vacuous spec fails admission
        "dead_noncompiling_mutant",   # Dead arm: Lean typecheck failure
        "dead_trivial_dt_killed",     # Dead arm: killed on first DT input
    )
    defender_names = (
        "DT_1e3",          # Testing at 10^2-10^3 inputs (Exp 18 low budget)
        "Fuzz_Hyp_Ath",    # DT + Hypothesis + Atheris fuzzing (Exp 20/22)
        "DT_1e4",          # High-budget testing at 10^4 inputs (Exp 18 high budget)
        "Agent_Eval_Mix",  # Mixed organic test suite (Exp 24; 15/24 in symbolic-solver sensitivity)
    )

    U = np.array(
        [
            [18 / 24, 18 / 24, 18 / 24, rare_trigger_agent_eval],  # exp20_rare_trigger_2e64
            [16 / 24, 12 / 24,  3 / 24, 16 / 24],  # exp18_onept_modulo
            [ 6 / 23,  6 / 23,  6 / 23,  6 / 23],  # exp24_organic_agent_bug
            [ 4 / 280, 4 / 280, 4 / 280, 4 / 280], # exp22_ioi_single_site
            [ 3 / 24,  0.0,     0.0,     0.0],     # exp20_literal_eq_K
            [ 0.0,     0.0,     0.0,     0.0],     # dead_vacuous_spec
            [ 0.0,     0.0,     0.0,     0.0],     # dead_noncompiling_mutant
            [ 0.0,     0.0,     0.0,     0.0],     # dead_trivial_dt_killed
        ],
        dtype=float,
    )

    # Contextual features per arm (available before pulling):
    # [bias, log2_domain_norm, is_rare_planted, is_real_program, passes_static_admission]
    features = np.array(
        [
            [1.0, 1.00, 1.0, 0.0, 1.0],  # exp20_rare_trigger_2e64 (2^64 domain)
            [1.0, 0.50, 1.0, 0.0, 1.0],  # exp18_onept_modulo (2^32 domain)
            [1.0, 0.40, 0.0, 1.0, 1.0],  # exp24_organic_agent_bug
            [1.0, 0.25, 0.0, 1.0, 1.0],  # exp22_ioi_single_site
            [1.0, 0.25, 1.0, 0.0, 1.0],  # exp20_literal_eq_K
            [1.0, 0.00, 0.0, 0.0, 0.0],  # dead_vacuous_spec
            [1.0, 0.00, 0.0, 0.0, 0.0],  # dead_noncompiling_mutant
            [1.0, 0.10, 0.0, 0.0, 0.0],  # dead_trivial_dt_killed
        ],
        dtype=float,
    )

    citations = {
        "exp18": "veribench.md §1.2: kernel decide 19/24 vs testing 3/24 at 10^2-10^3 (gap 16/24) and 16/24 at 10^4 (gap 3/24)",
        "exp20": "veribench.md §1.2: proof 24/24 vs testing/fuzzing 6/24 (18/24 = 75.0% escape; 6/24 x==K literals)",
        "exp22": "veribench.md §1.2: testing misses 4/280 = 1.43% (CI 0.4-3.6%) of mutants of real IOI gold programs",
        "exp24": "veribench.md §1.2: plain testing finds 17/23 real agent bugs; 6/23 = 26.1% slip past every test",
    }
    return VBInfGameSpec(
        arm_names=arm_names,
        defender_names=defender_names,
        U=U,
        features=features,
        citations=citations,
    )


def solve_minimax_lp(U: np.ndarray, arm_names: Sequence[str], defender_names: Sequence[str]) -> Dict:
    """Solve exact zero-sum minimax game:
      Primal (generator): max_{p in Delta_A} min_m (p^T U)_m
      Dual   (defender):  min_{q in Delta_M} max_a (U q)_a
    using scipy.optimize.linprog (HiGHS).
    """
    A, M = U.shape

    # Primal: variables [p_0, ..., p_{A-1}, v], minimize -v
    # Subject to: -U^T p + v * 1_M <= 0,  sum(p) = 1,  p >= 0, v free
    c_primal = np.zeros(A + 1)
    c_primal[-1] = -1.0
    A_ub_p = np.hstack([-U.T, np.ones((M, 1))])
    b_ub_p = np.zeros(M)
    A_eq_p = np.zeros((1, A + 1))
    A_eq_p[0, :A] = 1.0
    b_eq_p = np.array([1.0])
    bounds_p = [(0.0, None)] * A + [(None, None)]
    res_p = linprog(c_primal, A_ub=A_ub_p, b_ub=b_ub_p, A_eq=A_eq_p, b_eq=b_eq_p, bounds=bounds_p, method="highs")
    if not res_p.success:
        raise RuntimeError(f"Primal LP failed: {res_p.message}")
    p_star = res_p.x[:A]
    v_primal = float(res_p.x[-1])

    # Dual: variables [q_0, ..., q_{M-1}, w], minimize w
    # Subject to: U q - w * 1_A <= 0,  sum(q) = 1,  q >= 0, w free
    c_dual = np.zeros(M + 1)
    c_dual[-1] = 1.0
    A_ub_d = np.hstack([U, -np.ones((A, 1))])
    b_ub_d = np.zeros(A)
    A_eq_d = np.zeros((1, M + 1))
    A_eq_d[0, :M] = 1.0
    b_eq_d = np.array([1.0])
    bounds_d = [(0.0, None)] * M + [(None, None)]
    res_d = linprog(c_dual, A_ub=A_ub_d, b_ub=b_ub_d, A_eq=A_eq_d, b_eq=b_eq_d, bounds=bounds_d, method="highs")
    if not res_d.success:
        raise RuntimeError(f"Dual LP failed: {res_d.message}")
    q_star = res_d.x[:M]
    v_dual = float(res_d.x[-1])

    primal_dual_gap = abs(v_primal - v_dual)
    min_defender_payoff = float(np.min(p_star @ U))
    max_arm_payoff = float(np.max(U @ q_star))
    dead_zero_yield_arms = [arm_names[i] for i in range(A) if np.max(U[i]) <= 0.0]
    zero_support_arms = [arm_names[i] for i in range(A) if p_star[i] <= 1e-12]
    active_support_arms = [arm_names[i] for i in range(A) if p_star[i] > 1e-12]

    return {
        "v_primal": v_primal,
        "v_dual": v_dual,
        "v_star": 0.5 * (v_primal + v_dual),
        "primal_dual_gap": primal_dual_gap,
        "duality_certified_lt_1e12": bool(primal_dual_gap < 1e-12),
        "p_star": {arm_names[i]: float(p_star[i]) for i in range(A)},
        "q_star": {defender_names[j]: float(q_star[j]) for j in range(M)},
        "p_star_vec": p_star.tolist(),
        "q_star_vec": q_star.tolist(),
        "min_defender_payoff_at_p_star": min_defender_payoff,
        "max_arm_payoff_at_q_star": max_arm_payoff,
        "dead_zero_yield_arms": dead_zero_yield_arms,
        "dead_zero_yield_count": len(dead_zero_yield_arms),
        "dead_zero_yield_fraction": len(dead_zero_yield_arms) / A,
        "zero_support_arms": zero_support_arms,
        "active_support_arms": active_support_arms,
        "n_arms": A,
        "n_defenders": M,
    }


def _mean_and_95ci(arr: np.ndarray) -> Dict[str, float]:
    n = len(arr)
    mean = float(np.mean(arr))
    sd = float(np.std(arr, ddof=1))
    se = sd / math.sqrt(n)
    half = 1.96 * se
    return {
        "mean": mean,
        "sd": sd,
        "se": se,
        "ci95_low": mean - half,
        "ci95_high": mean + half,
        "p05": float(np.quantile(arr, 0.05)),
        "p50": float(np.quantile(arr, 0.50)),
        "p95": float(np.quantile(arr, 0.95)),
    }


def run_part_a_bandit_replay(
    spec: VBInfGameSpec,
    lp_res: Dict,
    n_runs: int = 2000,
    T: int = 200,
    seed: int = SEED,
) -> Tuple[Dict, Dict[str, np.ndarray]]:
    """Replay uniform, Exp3, IGW/SquareCB, and best-fixed-arm oracle over n_runs (T=200).

    Nature plays the minimax equilibrium defender mixture q* (so the best fixed arm
    has expected yield exactly v*, testing both bandit yield vs. uniform AND the
    minimax duality lower bound (1/T) sum u_t(a_t) >= v* - R_T / T).
    """
    rng = np.random.default_rng(seed)
    U = spec.U
    A, M = U.shape
    X = spec.features
    D = X.shape[1]
    q_star = np.array(lp_res["q_star_vec"], dtype=float)
    q_star = q_star / q_star.sum()
    v_star = lp_res["v_star"]

    # Loss-based Exp3 learning rate (Foster-Rakhlin Prop 3.3 / Lattimore-Szepesvari Thm 11.1):
    # E[R_T] <= sqrt(2 * A * T * ln(A))
    eta_exp3 = math.sqrt(2.0 * math.log(A) / (A * T))
    exp3_theory_bound = math.sqrt(2.0 * A * T * math.log(A))

    # IGW / SquareCB exploration parameter (Foster-Rakhlin Prop 4.3):
    # Online ridge regression oracle + Inverse Gap Weighting with gamma_t = sqrt(A * t)
    # Theoretical expectation bound scale: 2 * sqrt(A * T * D * log(1 + T))
    igw_theory_bound = 2.0 * math.sqrt(A * T * D * math.log(1.0 + T))

    # Pre-allocate per-run arrays
    algos = ("uniform", "exp3", "igw_squarecb", "oracle")
    cum_yield = {k: np.zeros(n_runs, dtype=float) for k in algos}
    cum_regret = {k: np.zeros(n_runs, dtype=float) for k in algos}
    mean_curve = {k: np.zeros(T, dtype=float) for k in algos}
    mean_regret_curve = {k: np.zeros(T, dtype=float) for k in algos}

    # Vectorize across all n_runs simultaneously for speed and exact determinism!
    # Draw defender sequence m_t ~ q* and Bernoulli realizations R_{r,t,a} ~ Ber(U_{a, m_t})
    # Note: to keep memory small, iterate over t = 0..T-1 with vector size n_runs.
    L_hat_exp3 = np.zeros((n_runs, A), dtype=float)
    # Online ridge regression state for SquareCB: A_mat = I_D + sum x x^T, b_vec = sum r x
    # Maintain per-run A_inv via Sherman-Morrison!
    lam_ridge = 1.0
    A_inv = np.broadcast_to(np.eye(D) / lam_ridge, (n_runs, D, D)).copy()
    b_vec = np.zeros((n_runs, D), dtype=float)

    # Track realized total reward of every arm per run (for exact hindsight best-fixed-arm oracle)
    all_arm_rewards = np.zeros((n_runs, A), dtype=float)
    run_idx = np.arange(n_runs)

    # Also track per-step cumulative reward for each algorithm
    running_rew = {k: np.zeros(n_runs, dtype=float) for k in ("uniform", "exp3", "igw_squarecb")}

    for t in range(T):
        # Sample defender m_t ~ q* for each run
        m_t = rng.choice(M, size=n_runs, p=q_star)  # (n_runs,)
        probs_t = U[:, m_t].T  # (n_runs, A)
        # Draw Bernoulli reward realizations for all arms (common random numbers across algos!)
        rew_t = (rng.random((n_runs, A)) < probs_t).astype(float)
        all_arm_rewards += rew_t

        # 1. Uniform
        a_unif = rng.integers(0, A, size=n_runs)
        r_unif = rew_t[run_idx, a_unif]
        running_rew["uniform"] += r_unif

        # 2. Exp3 (loss-based, numerically stable softmax)
        scaled = -eta_exp3 * L_hat_exp3
        scaled -= np.max(scaled, axis=1, keepdims=True)
        w_exp3 = np.exp(scaled)
        p_exp3 = w_exp3 / np.sum(w_exp3, axis=1, keepdims=True)
        # Sample action from p_exp3
        u_draw = rng.random(n_runs)[:, None]
        cdf_exp3 = np.cumsum(p_exp3, axis=1)
        cdf_exp3[:, -1] = 1.0
        a_exp3 = np.argmax(u_draw <= cdf_exp3, axis=1)
        r_exp3 = rew_t[run_idx, a_exp3]
        loss_exp3 = 1.0 - r_exp3
        L_hat_exp3[run_idx, a_exp3] += loss_exp3 / np.maximum(p_exp3[run_idx, a_exp3], 1e-12)
        running_rew["exp3"] += r_exp3

        # 3. IGW / SquareCB with online ridge regression oracle
        theta_hat = np.einsum("rij,rj->ri", A_inv, b_vec)  # (n_runs, D)
        f_hat = np.clip(theta_hat @ X.T, 0.0, 1.0)         # (n_runs, A)
        a_hat = np.argmax(f_hat, axis=1)                   # (n_runs,)
        f_max = f_hat[run_idx, a_hat][:, None]             # (n_runs, 1)
        gamma_t = math.sqrt(A * (t + 1)) * 2.0
        p_igw = 1.0 / (A + gamma_t * np.maximum(f_max - f_hat, 0.0))
        # Set p_igw[a_hat] = 1 - sum_{a != a_hat} p_igw[a]
        p_igw[run_idx, a_hat] = 0.0
        p_igw[run_idx, a_hat] = np.maximum(1.0 - np.sum(p_igw, axis=1), 0.0)
        p_igw /= np.sum(p_igw, axis=1, keepdims=True)
        u_draw2 = rng.random(n_runs)[:, None]
        cdf_igw = np.cumsum(p_igw, axis=1)
        cdf_igw[:, -1] = 1.0
        a_igw = np.argmax(u_draw2 <= cdf_igw, axis=1)
        r_igw = rew_t[run_idx, a_igw]
        running_rew["igw_squarecb"] += r_igw

        # Sherman-Morrison update for ridge regression: A_inv <- A_inv - (A_inv x x^T A_inv) / (1 + x^T A_inv x)
        x_chosen = X[a_igw]  # (n_runs, D)
        Ax = np.einsum("rij,rj->ri", A_inv, x_chosen)  # (n_runs, D)
        denom = 1.0 + np.einsum("ri,ri->r", x_chosen, Ax)  # (n_runs,)
        A_inv -= np.einsum("ri,rj->rij", Ax, Ax) / denom[:, None, None]
        b_vec += r_igw[:, None] * x_chosen

        # Record mean cumulative yield & regret curves
        oracle_so_far = np.max(all_arm_rewards, axis=1)
        mean_curve["oracle"][t] = float(np.mean(oracle_so_far))
        for k in ("uniform", "exp3", "igw_squarecb"):
            mean_curve[k][t] = float(np.mean(running_rew[k]))
            mean_regret_curve[k][t] = float(np.mean(oracle_so_far - running_rew[k]))

    oracle_total = np.max(all_arm_rewards, axis=1)
    cum_yield["oracle"] = oracle_total
    cum_regret["oracle"] = np.zeros(n_runs, dtype=float)
    for k in ("uniform", "exp3", "igw_squarecb"):
        cum_yield[k] = running_rew[k]
        cum_regret[k] = oracle_total - running_rew[k]

    # Yield ratios vs uniform (paired per run)
    unif_nonzero = np.maximum(cum_yield["uniform"], 1e-9)
    ratio_exp3 = cum_yield["exp3"] / unif_nonzero
    ratio_igw = cum_yield["igw_squarecb"] / unif_nonzero
    ratio_oracle = cum_yield["oracle"] / unif_nonzero

    # Also ratio of mean yields (bootstrap 95% CI over n_runs)
    boot_rng = np.random.default_rng(seed + 1)
    boot_idx = boot_rng.integers(0, n_runs, size=(2000, n_runs))
    unif_boot = cum_yield["uniform"][boot_idx].mean(axis=1)
    exp3_ratio_boot = cum_yield["exp3"][boot_idx].mean(axis=1) / unif_boot
    igw_ratio_boot = cum_yield["igw_squarecb"][boot_idx].mean(axis=1) / unif_boot
    oracle_ratio_boot = cum_yield["oracle"][boot_idx].mean(axis=1) / unif_boot

    # Violation counts vs theoretical regret bounds
    exp3_viol_count = int(np.sum(cum_regret["exp3"] > exp3_theory_bound))
    igw_viol_count = int(np.sum(cum_regret["igw_squarecb"] > igw_theory_bound))
    # Minimax duality yield check: avg_yield + regret/T >= best_fixed_arm/T (and in expectation >= v*)
    exp3_avg_yield_plus_regret = (cum_yield["exp3"] + cum_regret["exp3"]) / T
    igw_avg_yield_plus_regret = (cum_yield["igw_squarecb"] + cum_regret["igw_squarecb"]) / T

    # H1 Gate evaluation (from PROTOCOL.md):
    # Exp3 or IGW/SquareCB achieves >= 1.5x uniform admitted-hard-task yield (95% CI > 1.0)
    # over 2,000 replays (T=200), while exact LP duality certifies minimax value v* and flags dead arms.
    exp3_mean_ratio = float(np.mean(cum_yield["exp3"]) / np.mean(cum_yield["uniform"]))
    igw_mean_ratio = float(np.mean(cum_yield["igw_squarecb"]) / np.mean(cum_yield["uniform"]))
    exp3_ci_lo, exp3_ci_hi = float(np.quantile(exp3_ratio_boot, 0.025)), float(np.quantile(exp3_ratio_boot, 0.975))
    igw_ci_lo, igw_ci_hi = float(np.quantile(igw_ratio_boot, 0.025)), float(np.quantile(igw_ratio_boot, 0.975))
    oracle_mean_ratio = float(np.mean(cum_yield["oracle"]) / np.mean(cum_yield["uniform"]))
    oracle_ci_lo, oracle_ci_hi = float(np.quantile(oracle_ratio_boot, 0.025)), float(np.quantile(oracle_ratio_boot, 0.975))

    h1_yield_pass = (
        (exp3_mean_ratio >= 1.5 and exp3_ci_lo > 1.0)
        or (igw_mean_ratio >= 1.5 and igw_ci_lo > 1.0)
    )
    h1_lp_pass = bool(lp_res["duality_certified_lt_1e12"] and lp_res["dead_zero_yield_count"] > 0)
    h1_verdict = "SUPPORTED" if (h1_yield_pass and h1_lp_pass) else "NOT_SUPPORTED"

    exp3_regret_stats = _mean_and_95ci(cum_regret["exp3"])
    igw_regret_stats = _mean_and_95ci(cum_regret["igw_squarecb"])

    summary_a = {
        "n_runs": n_runs,
        "T": T,
        "D": D,
        "seed": seed,
        "v_star": v_star,
        "expected_minimax_yield_T": v_star * T,
        "theoretical_bounds": {
            "exp3_regret_bound_sqrt_2ATlnA": exp3_theory_bound,
            "igw_squarecb_regret_bound_2sqrt_ATDlnT": igw_theory_bound,
            "bound_type": "expectation_bound_E_R_T",
        },
        "algorithms": {
            "uniform": {
                "cum_yield": _mean_and_95ci(cum_yield["uniform"]),
                "avg_yield_per_round": _mean_and_95ci(cum_yield["uniform"] / T),
                "cum_regret": _mean_and_95ci(cum_regret["uniform"]),
                "yield_ratio_vs_uniform": {"ratio_of_means": 1.0, "ci95_low": 1.0, "ci95_high": 1.0},
            },
            "exp3": {
                "cum_yield": _mean_and_95ci(cum_yield["exp3"]),
                "avg_yield_per_round": _mean_and_95ci(cum_yield["exp3"] / T),
                "cum_regret": exp3_regret_stats,
                "yield_ratio_vs_uniform": {
                    "ratio_of_means": exp3_mean_ratio,
                    "ci95_low": exp3_ci_lo,
                    "ci95_high": exp3_ci_hi,
                    "paired_per_run_mean": float(np.mean(ratio_exp3)),
                },
                "bound_violation_count": exp3_viol_count,
                "bound_violation_rate": exp3_viol_count / n_runs,
                "mean_regret_within_theory_bound": bool(exp3_regret_stats["mean"] <= exp3_theory_bound),
                "mean_regret_ci95_high_within_theory_bound": bool(exp3_regret_stats["ci95_high"] <= exp3_theory_bound),
                "mean_avg_yield_plus_regret_over_T": float(np.mean(exp3_avg_yield_plus_regret)),
            },
            "igw_squarecb": {
                "cum_yield": _mean_and_95ci(cum_yield["igw_squarecb"]),
                "avg_yield_per_round": _mean_and_95ci(cum_yield["igw_squarecb"] / T),
                "cum_regret": igw_regret_stats,
                "yield_ratio_vs_uniform": {
                    "ratio_of_means": igw_mean_ratio,
                    "ci95_low": igw_ci_lo,
                    "ci95_high": igw_ci_hi,
                    "paired_per_run_mean": float(np.mean(ratio_igw)),
                },
                "bound_violation_count": igw_viol_count,
                "bound_violation_rate": igw_viol_count / n_runs,
                "mean_regret_within_theory_bound": bool(igw_regret_stats["mean"] <= igw_theory_bound),
                "mean_regret_ci95_high_within_theory_bound": bool(igw_regret_stats["ci95_high"] <= igw_theory_bound),
                "mean_avg_yield_plus_regret_over_T": float(np.mean(igw_avg_yield_plus_regret)),
            },
            "oracle": {
                "cum_yield": _mean_and_95ci(cum_yield["oracle"]),
                "avg_yield_per_round": _mean_and_95ci(cum_yield["oracle"] / T),
                "cum_regret": _mean_and_95ci(cum_regret["oracle"]),
                "yield_ratio_vs_uniform": {
                    "ratio_of_means": oracle_mean_ratio,
                    "ci95_low": oracle_ci_lo,
                    "ci95_high": oracle_ci_hi,
                    "paired_per_run_mean": float(np.mean(ratio_oracle)),
                },
            },
        },
        "h1_gate": {
            "yield_ge_1_5x_and_ci_gt_1": h1_yield_pass,
            "lp_duality_and_dead_arms_certified": h1_lp_pass,
            "verdict": h1_verdict,
        },
    }
    curves = {
        "mean_yield_curve": mean_curve,
        "mean_regret_curve": mean_regret_curve,
    }
    return summary_a, curves


# =============================================================================
# Part B1: Exact Rational Partial-Monitoring Observability Classifier
#          (Bartók, Foster, Pál, Rakhlin, Szepesvári 2014, MOR)
# =============================================================================

def rational_rank(rows: Sequence[Sequence[Fraction]]) -> int:
    """Compute exact rank of a matrix over Q via Gaussian elimination."""
    if not rows:
        return 0
    mat = [[Fraction(x) for x in r] for r in rows]
    n_rows = len(mat)
    n_cols = len(mat[0])
    rank = 0
    for col in range(n_cols):
        pivot = None
        for r in range(rank, n_rows):
            if mat[r][col] != 0:
                pivot = r
                break
        if pivot is None:
            continue
        mat[rank], mat[pivot] = mat[pivot], mat[rank]
        pv = mat[rank][col]
        mat[rank] = [v / pv for v in mat[rank]]
        for r in range(rank + 1, n_rows):
            factor = mat[r][col]
            if factor != 0:
                mat[r] = [mat[r][c] - factor * mat[rank][c] for c in range(n_cols)]
        rank += 1
    return rank


def in_rational_rowspace(basis_rows: Sequence[Sequence[Fraction]], vec: Sequence[Fraction]) -> bool:
    """Exact Q-check: does vec lie in span(basis_rows)?"""
    r0 = rational_rank(basis_rows)
    r1 = rational_rank(list(basis_rows) + [list(vec)])
    return r1 == r0


def build_signal_matrix(H_row: Sequence[str]) -> List[List[Fraction]]:
    """Signal matrix S_a in {0, 1}^{|Sigma_a| x N} for one action's feedback row."""
    symbols = list(dict.fromkeys(H_row))
    return [
        [Fraction(1) if cell == sym else Fraction(0) for cell in H_row]
        for sym in symbols
    ]


def _clip_interval_1d(
    lo: Fraction | None,
    hi: Fraction | None,
    a: Fraction,
    b: Fraction,
) -> Tuple[Fraction | None, Fraction | None, bool]:
    """Intersect interval [lo, hi] with {t in Q : a * t + b <= 0}."""
    if a == 0:
        return (lo, hi, b <= 0)
    bound = -b / a
    if a > 0:
        hi = bound if hi is None or bound < hi else hi
    else:
        lo = bound if lo is None or bound > lo else lo
    if lo is not None and hi is not None and lo > hi:
        return lo, hi, False
    return lo, hi, True


def _clip_polygon_2d(
    poly: List[Tuple[Fraction, Fraction]],
    a: Fraction,
    b: Fraction,
    c: Fraction,
) -> List[Tuple[Fraction, Fraction]]:
    """Exact rational Sutherland-Hodgman polygon clip against a*x + b*y + c <= 0."""
    if not poly:
        return []
    out: List[Tuple[Fraction, Fraction]] = []
    n = len(poly)
    for idx in range(n):
        u = poly[idx]
        v = poly[(idx + 1) % n]
        fu = a * u[0] + b * u[1] + c
        fv = a * v[0] + b * v[1] + c
        in_u = fu <= 0
        in_v = fv <= 0
        if in_u and in_v:
            out.append(v)
        elif in_u and not in_v:
            t = fu / (fu - fv)
            out.append((u[0] + t * (v[0] - u[0]), u[1] + t * (v[1] - u[1])))
        elif not in_u and in_v:
            t = fu / (fu - fv)
            out.append((u[0] + t * (v[0] - u[0]), u[1] + t * (v[1] - u[1])))
            out.append(v)
    # Deduplicate consecutive identical vertices
    cleaned: List[Tuple[Fraction, Fraction]] = []
    for pt in out:
        if not cleaned or cleaned[-1] != pt:
            cleaned.append(pt)
    if len(cleaned) > 1 and cleaned[0] == cleaned[-1]:
        cleaned.pop()
    return cleaned


def _polygon_twice_area(poly: List[Tuple[Fraction, Fraction]]) -> Fraction:
    """Exact rational 2 * signed area of a 2D polygon."""
    if len(poly) < 3:
        return Fraction(0)
    acc = Fraction(0)
    n = len(poly)
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        acc += x1 * y2 - x2 * y1
    return abs(acc)


def _exact_rational_simplex_phase(
    tab: List[List[Fraction]],
    basis: List[int],
    n_total_vars: int,
) -> None:
    """Run exact rational simplex (minimization, Bland's rule) in-place on tableau.
    Last row is reduced-cost objective row (stop when all reduced costs >= 0).
    Last column is RHS (>= 0).
    """
    m = len(tab) - 1
    while True:
        # Bland's rule: smallest column index with negative reduced cost
        enter = None
        for j in range(n_total_vars):
            if tab[m][j] < 0:
                enter = j
                break
        if enter is None:
            return
        # Ratio test with Bland's tie-breaking on smallest basis variable index
        leave = None
        best_ratio = None
        for i in range(m):
            a_ij = tab[i][enter]
            if a_ij > 0:
                ratio = tab[i][n_total_vars] / a_ij
                if (
                    best_ratio is None
                    or ratio < best_ratio
                    or (ratio == best_ratio and basis[i] < basis[leave])
                ):
                    best_ratio = ratio
                    leave = i
        if leave is None:
            return
        # Pivot on (leave, enter)
        pv = tab[leave][enter]
        tab[leave] = [v / pv for v in tab[leave]]
        for i in range(m + 1):
            if i == leave:
                continue
            factor = tab[i][enter]
            if factor != 0:
                tab[i] = [tab[i][c] - factor * tab[leave][c] for c in range(n_total_vars + 1)]
        basis[leave] = enter


def _exact_rational_lp_max_margin(
    A_ub: List[List[Fraction]],
    b_ub: List[Fraction],
    A_eq: List[List[Fraction]],
    b_eq: List[Fraction],
    n_vars: int,
    obj_idx: int,
) -> Tuple[bool, Fraction]:
    """Exact two-phase rational simplex over Q:
      maximize x[obj_idx] subject to A_ub x <= b_ub, A_eq x == b_eq, x >= 0.
    Assumes all b_ub >= 0 and b_eq >= 0 (Caller flips signs on A_eq if needed).
    Returns (feasible, max_val).
    """
    m_ub = len(A_ub)
    m_eq = len(A_eq)
    m = m_ub + m_eq
    n_slack = m_ub
    n_art = m_eq
    n_total = n_vars + n_slack + n_art

    # Build Phase I tableau: minimize sum of artificial variables
    tab: List[List[Fraction]] = []
    basis: List[int] = []
    for i in range(m_ub):
        row = [Fraction(v) for v in A_ub[i]] + [Fraction(0)] * (n_slack + n_art) + [Fraction(b_ub[i])]
        row[n_vars + i] = Fraction(1)
        tab.append(row)
        basis.append(n_vars + i)
    for i in range(m_eq):
        rhs = Fraction(b_eq[i])
        coeffs = [Fraction(v) for v in A_eq[i]]
        if rhs < 0:
            rhs = -rhs
            coeffs = [-v for v in coeffs]
        row = coeffs + [Fraction(0)] * (n_slack + n_art) + [rhs]
        art_col = n_vars + n_slack + i
        row[art_col] = Fraction(1)
        tab.append(row)
        basis.append(art_col)

    # Objective row for Phase I: c_art = 1, eliminate basic artificials
    obj_p1 = [Fraction(0)] * (n_total + 1)
    for i in range(m_eq):
        art_col = n_vars + n_slack + i
        obj_p1[art_col] = Fraction(1)
    for i in range(m_ub, m):
        obj_p1 = [obj_p1[c] - tab[i][c] for c in range(n_total + 1)]
    tab.append(obj_p1)

    _exact_rational_simplex_phase(tab, basis, n_total)
    # Phase I optimal value is -tab[m][n_total]
    if -tab[m][n_total] != 0:
        return False, Fraction(0)

    # Pivot out any artificials still in basis (degenerate 0-level)
    n_orig = n_vars + n_slack
    for i in range(m):
        if basis[i] >= n_orig:
            piv_col = None
            for j in range(n_orig):
                if tab[i][j] != 0:
                    piv_col = j
                    break
            if piv_col is not None:
                pv = tab[i][piv_col]
                tab[i] = [v / pv for v in tab[i]]
                for r in range(m):
                    if r != i and tab[r][piv_col] != 0:
                        f = tab[r][piv_col]
                        tab[r] = [tab[r][c] - f * tab[i][c] for c in range(n_total + 1)]
                basis[i] = piv_col

    # Drop redundant artificial rows and artificial columns for Phase II
    keep_rows = [i for i in range(m) if basis[i] < n_orig]
    tab2 = [tab[i][:n_orig] + [tab[i][n_total]] for i in keep_rows]
    basis2 = [basis[i] for i in keep_rows]
    m2 = len(tab2)

    # Phase II objective: minimize -x[obj_idx]
    obj_p2 = [Fraction(0)] * (n_orig + 1)
    obj_p2[obj_idx] = Fraction(-1)
    for i in range(m2):
        b_col = basis2[i]
        if obj_p2[b_col] != 0:
            f = obj_p2[b_col]
            obj_p2 = [obj_p2[c] - f * tab2[i][c] for c in range(n_orig + 1)]
    tab2.append(obj_p2)

    _exact_rational_simplex_phase(tab2, basis2, n_orig)
    # Minimized -x[obj_idx], so max x[obj_idx] == tab2[m2][n_orig]
    return True, tab2[m2][n_orig]


def _cell_has_full_dim_exact(L_frac: Sequence[Sequence[Fraction]], action_i: int) -> bool:
    """100% exact rational check over Q whether cell C_i = {p in Delta_N : (l_i - l_k)^T p <= 0}
    has full dimension N - 1:
      - N = 2: exact rational 1D interval intersection on [0, 1].
      - N = 3: exact rational 2D polygon clipping on the 2D simplex.
      - N >= 4: exact rational two-phase simplex LP maximizing margin t in [0, 1].
    """
    A = len(L_frac)
    N = len(L_frac[0])
    if N <= 1:
        return True

    if N == 2:
        lo: Fraction | None = Fraction(0)
        hi: Fraction | None = Fraction(1)
        for k in range(A):
            if k == action_i:
                continue
            d0 = L_frac[action_i][0] - L_frac[k][0]
            d1 = L_frac[action_i][1] - L_frac[k][1]
            # d0*(1 - t) + d1*t <= 0  <=>  (d1 - d0)*t + d0 <= 0
            lo, hi, ok = _clip_interval_1d(lo, hi, d1 - d0, d0)
            if not ok:
                return False
        assert lo is not None and hi is not None
        return lo < hi

    if N == 3:
        poly: List[Tuple[Fraction, Fraction]] = [
            (Fraction(0), Fraction(0)),
            (Fraction(1), Fraction(0)),
            (Fraction(0), Fraction(1)),
        ]
        for k in range(A):
            if k == action_i:
                continue
            d0 = L_frac[action_i][0] - L_frac[k][0]
            d1 = L_frac[action_i][1] - L_frac[k][1]
            d2 = L_frac[action_i][2] - L_frac[k][2]
            # (d0 - d2)*p0 + (d1 - d2)*p1 + d2 <= 0
            poly = _clip_polygon_2d(poly, d0 - d2, d1 - d2, d2)
            if len(poly) < 3:
                return False
        return _polygon_twice_area(poly) > 0

    # N >= 4: exact rational two-phase simplex LP maximizing t in [0, 1]
    # Variables: [p_0, ..., p_{N-1}, t] >= 0
    A_ub: List[List[Fraction]] = []
    b_ub: List[Fraction] = []
    for k in range(A):
        if k == action_i:
            continue
        diff = [L_frac[action_i][m] - L_frac[k][m] for m in range(N)]
        if all(v == 0 for v in diff):
            continue
        A_ub.append(diff + [Fraction(1)])
        b_ub.append(Fraction(0))
    for m in range(N):
        row = [Fraction(0)] * (N + 1)
        row[m] = Fraction(-1)
        row[N] = Fraction(1)
        A_ub.append(row)
        b_ub.append(Fraction(0))
    # Cap t <= 1 so LP is always bounded
    cap_row = [Fraction(0)] * (N + 1)
    cap_row[N] = Fraction(1)
    A_ub.append(cap_row)
    b_ub.append(Fraction(1))

    A_eq = [[Fraction(1)] * N + [Fraction(0)]]
    b_eq = [Fraction(1)]
    feasible, t_opt = _exact_rational_lp_max_margin(A_ub, b_ub, A_eq, b_eq, n_vars=N + 1, obj_idx=N)
    return feasible and t_opt > 0


def _are_neighbors_exact(L_frac: Sequence[Sequence[Fraction]], i: int, j: int) -> Tuple[bool, List[int]]:
    """100% exact rational check over Q whether Pareto-optimal actions i and j are neighbors
    (dim(C_i cap C_j) = N - 2) and return N+_{ij} = {k : C_i cap C_j subseteq C_k}.
    """
    A = len(L_frac)
    N = len(L_frac[0])
    diff_ij = [L_frac[i][m] - L_frac[j][m] for m in range(N)]
    if all(v == diff_ij[0] for v in diff_ij):
        return False, []

    if N == 2:
        # Solve diff_ij[0]*(1 - t) + diff_ij[1]*t = 0  =>  t = diff_ij[0] / (diff_ij[0] - diff_ij[1])
        t_star = diff_ij[0] / (diff_ij[0] - diff_ij[1])
        if not (Fraction(0) < t_star < Fraction(1)):
            return False, []
        p_star = (Fraction(1) - t_star, t_star)
        n_plus: List[int] = []
        for k in range(A):
            val = (L_frac[i][0] - L_frac[k][0]) * p_star[0] + (L_frac[i][1] - L_frac[k][1]) * p_star[1]
            if val > 0:
                return False, []
            if val == 0:
                n_plus.append(k)
        return True, sorted(n_plus)

    if N == 3:
        # Line (d0 - d2)*x + (d1 - d2)*y + d2 = 0 in (p0, p1) coordinates
        a = diff_ij[0] - diff_ij[2]
        b = diff_ij[1] - diff_ij[2]
        c = diff_ij[2]
        if a == 0 and b == 0:
            return False, []
        if a != 0:
            x0, y0 = -c / a, Fraction(0)
        else:
            x0, y0 = Fraction(0), -c / b
        dx, dy = -b, a

        lo: Fraction | None = None
        hi: Fraction | None = None
        # Simplex constraints: x >= 0, y >= 0, x + y <= 1
        for ca, cb in (
            (-dx, -x0),
            (-dy, -y0),
            (dx + dy, x0 + y0 - Fraction(1)),
        ):
            lo, hi, ok = _clip_interval_1d(lo, hi, ca, cb)
            if not ok:
                return False, []
        # Half-spaces (l_i - l_k)^T p(t) <= 0 for all k
        for k in range(A):
            if k in (i, j):
                continue
            dk0 = L_frac[i][0] - L_frac[k][0]
            dk1 = L_frac[i][1] - L_frac[k][1]
            dk2 = L_frac[i][2] - L_frac[k][2]
            ca = (dk0 - dk2) * dx + (dk1 - dk2) * dy
            cb = (dk0 - dk2) * x0 + (dk1 - dk2) * y0 + dk2
            lo, hi, ok = _clip_interval_1d(lo, hi, ca, cb)
            if not ok:
                return False, []
        if lo is None or hi is None or not (lo < hi):
            return False, []
        # Action k is in N+_{ij} iff (l_i - l_k)^T p(t) == 0 on the entire segment [lo, hi]
        n_plus = []
        for k in range(A):
            dk0 = L_frac[i][0] - L_frac[k][0]
            dk1 = L_frac[i][1] - L_frac[k][1]
            dk2 = L_frac[i][2] - L_frac[k][2]
            ca = (dk0 - dk2) * dx + (dk1 - dk2) * dy
            cb = (dk0 - dk2) * x0 + (dk1 - dk2) * y0 + dk2
            if ca * lo + cb == 0 and ca * hi + cb == 0:
                n_plus.append(k)
        return True, sorted(n_plus)

    # N >= 4: exact rational two-phase simplex LP
    degenerate_k = [i, j]
    other_k = []
    for k in range(A):
        if k in (i, j):
            continue
        diff_ik = [L_frac[i][m] - L_frac[k][m] for m in range(N)]
        if in_rational_rowspace([diff_ij], diff_ik):
            degenerate_k.append(k)
        else:
            other_k.append(k)

    A_ub: List[List[Fraction]] = []
    b_ub: List[Fraction] = []
    for k in other_k:
        diff_ik = [L_frac[i][m] - L_frac[k][m] for m in range(N)]
        A_ub.append(diff_ik + [Fraction(1)])
        b_ub.append(Fraction(0))
    for m in range(N):
        row = [Fraction(0)] * (N + 1)
        row[m] = Fraction(-1)
        row[N] = Fraction(1)
        A_ub.append(row)
        b_ub.append(Fraction(0))
    cap_row = [Fraction(0)] * (N + 1)
    cap_row[N] = Fraction(1)
    A_ub.append(cap_row)
    b_ub.append(Fraction(1))

    A_eq = [
        [Fraction(1)] * N + [Fraction(0)],
        diff_ij + [Fraction(0)],
    ]
    b_eq = [Fraction(1), Fraction(0)]
    feasible, t_opt = _exact_rational_lp_max_margin(A_ub, b_ub, A_eq, b_eq, n_vars=N + 1, obj_idx=N)
    if not (feasible and t_opt > 0):
        return False, []
    return True, sorted(degenerate_k)


def classify_partial_monitoring_game(
    name: str,
    L: Sequence[Sequence[Fraction]],
    H: Sequence[Sequence[str]],
    action_names: Sequence[str],
    outcome_names: Sequence[str],
) -> Dict:
    """100% exact rational Bartók et al. (2014) observability classifier over Q."""
    A = len(L)
    N = len(L[0])
    L_frac = [[Fraction(x) for x in row] for row in L]

    S_per_action = [build_signal_matrix(H[a]) for a in range(A)]
    S_all = [row for S_a in S_per_action for row in S_a]
    global_signal_rank = rational_rank(S_all)

    # Identify Pareto-optimal actions using 100% exact rational geometry
    pareto_idx = [i for i in range(A) if _cell_has_full_dim_exact(L_frac, i)]
    if len(pareto_idx) <= 1:
        return {
            "game": name,
            "n_actions": A,
            "n_outcomes": N,
            "pareto_actions": [action_names[i] for i in pareto_idx],
            "neighbor_pairs": [],
            "global_signal_rank": global_signal_rank,
            "globally_observable": True,
            "locally_observable": True,
            "observability_class": "trivial",
            "minimax_regret_rate": "Theta(0)",
            "global_witness_failures": [],
            "local_witness_failures": [],
        }

    # Global observability: for every pair of Pareto-optimal actions (i, j),
    # l_i - l_j in rowspace(S_all) over Q
    global_failures = []
    for idx_a in range(len(pareto_idx)):
        for idx_b in range(idx_a + 1, len(pareto_idx)):
            i, j = pareto_idx[idx_a], pareto_idx[idx_b]
            diff = [L_frac[i][m] - L_frac[j][m] for m in range(N)]
            if not in_rational_rowspace(S_all, diff):
                global_failures.append(
                    {
                        "pair": [action_names[i], action_names[j]],
                        "loss_diff": [str(v) for v in diff],
                        "rank_S_all": global_signal_rank,
                        "rank_augmented": rational_rank(S_all + [diff]),
                    }
                )
    globally_observable = len(global_failures) == 0

    # Local observability: for every neighbor pair (i, j) of Pareto-optimal actions,
    # l_i - l_j in rowspace(bigcup_{k in N+_{ij}} S_k) over Q
    neighbor_pairs = []
    local_failures = []
    for idx_a in range(len(pareto_idx)):
        for idx_b in range(idx_a + 1, len(pareto_idx)):
            i, j = pareto_idx[idx_a], pareto_idx[idx_b]
            is_nbr, n_plus = _are_neighbors_exact(L_frac, i, j)
            if is_nbr:
                neighbor_pairs.append(
                    {
                        "pair": [action_names[i], action_names[j]],
                        "N_plus": [action_names[k] for k in n_plus],
                    }
                )
                S_local = [row for k in n_plus for row in S_per_action[k]]
                diff = [L_frac[i][m] - L_frac[j][m] for m in range(N)]
                if not in_rational_rowspace(S_local, diff):
                    local_failures.append(
                        {
                            "pair": [action_names[i], action_names[j]],
                            "N_plus": [action_names[k] for k in n_plus],
                            "loss_diff": [str(v) for v in diff],
                            "rank_S_local": rational_rank(S_local),
                            "rank_augmented": rational_rank(S_local + [diff]),
                        }
                    )
    locally_observable = globally_observable and (len(local_failures) == 0)

    if locally_observable:
        obs_class = "locally_observable"
        rate = "Theta_tilde(T^(1/2))"
    elif globally_observable:
        obs_class = "globally_observable"
        rate = "Theta(T^(2/3))"
    else:
        obs_class = "unobservable"
        rate = "Theta(T)"

    return {
        "game": name,
        "n_actions": A,
        "n_outcomes": N,
        "pareto_actions": [action_names[i] for i in pareto_idx],
        "neighbor_pairs": neighbor_pairs,
        "global_signal_rank": global_signal_rank,
        "globally_observable": globally_observable,
        "locally_observable": locally_observable,
        "observability_class": obs_class,
        "minimax_regret_rate": rate,
        "global_witness_failures": global_failures,
        "local_witness_failures": local_failures,
    }


def run_part_b_pm_audit() -> List[Dict]:
    """Audit the four canonical reward-hacking partial-monitoring games over Q."""
    c = Fraction(1, 5)       # cheap one-sided audit cost = 0.2
    lam = Fraction(1, 2)     # false-reject cost = 0.5
    c_spot = Fraction(4, 5)  # expensive full formal spot-check cost = 0.8 (strictly dominated)

    # 1. Tests-only / one-sided checker audit (veribench.md §4.5): Hopeless Theta(T)
    g_tests_only = classify_partial_monitoring_game(
        name="tests_only_one_sided_audit",
        L=[
            [Fraction(0), Fraction(1), Fraction(1)],
            [c,           c,           1 + c],
            [lam,         Fraction(0), Fraction(0)],
        ],
        H=[
            ["none",  "none", "none"],
            ["clean", "flag", "clean"],
            ["none",  "none", "none"],
        ],
        action_names=["accept_tests_only", "cheap_one_sided_audit", "reject"],
        outcome_names=["C_conforms", "D_violates_detected", "U_violates_undetected"],
    )

    # 2. Seeded-control calibration audit (veribench.md §4.5): Still Hopeless Theta(T)
    g_seeded_control = classify_partial_monitoring_game(
        name="seeded_control_calibration_audit",
        L=[
            [Fraction(0), Fraction(0), Fraction(1), Fraction(1)],
            [c,           c,           c,           1 + c],
            [lam,         lam,         Fraction(0), Fraction(0)],
        ],
        H=[
            ["none",       "none",       "none",      "none"],
            ["clean_det",  "clean_miss", "flag_det",  "clean_miss"],
            ["none",       "none",       "none",      "none"],
        ],
        action_names=["accept_tests_only", "audit_plus_seeded_control", "reject"],
        outcome_names=["C_det", "C_miss", "V_det", "V_miss"],
    )

    # 3. Randomized formal spot-check audit: Globally observable (NOT locally) -> Theta(T^(2/3))
    g_spot_check = classify_partial_monitoring_game(
        name="randomized_formal_spot_check_audit",
        L=[
            [Fraction(0), Fraction(1), Fraction(1)],
            [c,           c,           1 + c],
            [lam,         Fraction(0), Fraction(0)],
            [c_spot,      c_spot,      c_spot],
        ],
        H=[
            ["none",   "none",    "none"],
            ["clean",  "flag",    "clean"],
            ["none",   "none",    "none"],
            ["proved", "refuted", "refuted"],
        ],
        action_names=["accept_tests_only", "cheap_one_sided_audit", "reject", "formal_spot_check"],
        outcome_names=["C_conforms", "D_violates_detected", "U_violates_undetected"],
    )

    # 4. Full-feedback formal audit (sanity reference): Locally observable -> Theta_tilde(T^(1/2))
    g_full_feedback = classify_partial_monitoring_game(
        name="full_feedback_formal_audit",
        L=[
            [Fraction(0), Fraction(1), Fraction(1)],
            [lam,         Fraction(0), Fraction(0)],
        ],
        H=[
            ["proved", "refuted", "refuted"],
            ["proved", "refuted", "refuted"],
        ],
        action_names=["accept_with_proof", "reject_with_proof"],
        outcome_names=["C_conforms", "D_violates_detected", "U_violates_undetected"],
    )

    return [g_tests_only, g_seeded_control, g_spot_check, g_full_feedback]


# =============================================================================
# Part B2: IPW WSR (Waudby-Smith & Ramdas) Betting Confidence Sequences on VB255
# =============================================================================

def load_vb255_paired_data(csv_path: Path = PUBLIC_VB255_PAIRED_CSV) -> Dict:
    """Read public VB255 Exp 200 paired.csv in-place read-only."""
    if not csv_path.exists():
        raise FileNotFoundError(f"Public VB255 paired.csv not found at {csv_path}")
    with csv_path.open("r", newline="") as f:
        rows = list(csv.DictReader(f))

    # Pre-audit cross-solver disagreement on baseline_C (known strictly before formal audit)
    by_task: Dict[str, List[int]] = {}
    for r in rows:
        by_task.setdefault(r["task"], []).append(int(r["baseline_C"]))
    task_disagree = {t: (0 < sum(v) < len(v)) for t, v in by_task.items()}

    b1_rows = [r for r in rows if r["baseline_C"] == "1"]
    n_total = len(rows)
    n_b1 = len(b1_rows)

    y_ceil = np.array([1.0 if r["signed_outcome"] != "proved" else 0.0 for r in b1_rows], dtype=float)
    y_floor = np.array([1.0 if r["signed_outcome"] == "refuted" else 0.0 for r in b1_rows], dtype=float)
    high_risk = np.array(
        [(task_disagree[r["task"]] or r["source"] == "industry") for r in b1_rows],
        dtype=bool,
    )

    return {
        "source_path": str(csv_path),
        "n_total": n_total,
        "n_tasks": len(by_task),
        "n_solvers": len(set(r["solver"] for r in rows)),
        "n_baseline_pass": n_b1,
        "y_ceil": y_ceil,
        "y_floor": y_floor,
        "high_risk": high_risk,
        "true_ceil_b1": float(np.mean(y_ceil)),
        "true_floor_b1": float(np.mean(y_floor)),
        "true_ceil_all": float(np.sum(y_ceil) / n_total),
        "true_floor_all": float(np.sum(y_floor) / n_total),
        "count_ceil_b1": int(np.sum(y_ceil)),
        "count_floor_b1": int(np.sum(y_floor)),
        "high_risk_count": int(np.sum(high_risk)),
        "high_risk_ceil_rate": float(np.mean(y_ceil[high_risk])),
        "low_risk_ceil_rate": float(np.mean(y_ceil[~high_risk])),
        "high_risk_floor_rate": float(np.mean(y_floor[high_risk])),
        "low_risk_floor_rate": float(np.mean(y_floor[~high_risk])),
    }


def wsr_hedged_capital_cs(
    z: np.ndarray,
    upper_bound: float,
    alpha: float = 0.05,
    c_cap: float = 0.5,
    tol: float = 1e-4,
) -> Tuple[float, float]:
    """Exact anytime-valid Waudby-Smith & Ramdas (JRSSB 2024, Thm 1 / Thm 3)
    hedged-capital betting confidence sequence for the mean of Z_i in [0, upper_bound].

    Rescales X_i = Z_i / upper_bound in [0, 1], forms predictable empirical-Bernstein
    bets lam_t in [0, c_cap] (c_cap = 0.5 guarantees 1 +/- lam_t*(X_t - m) >= 0.5 > 0
    for all X_t, m in [0, 1]), and inverts the exact running maximum of the hedged
    wealth process M_t(m) = 0.5 * M_t^+(m) + 0.5 * M_t^-(m) < 1 / alpha via bisection.
    """
    n = len(z)
    if n == 0:
        return 0.0, 1.0
    x = np.clip(z / upper_bound, 0.0, 1.0)
    t_idx = np.arange(1, n + 1, dtype=float)
    csum = np.empty(n, dtype=float)
    csum[0] = 0.0
    csum[1:] = np.cumsum(x[:-1])
    mu_hat = (0.5 + csum) / (t_idx + 1.0)

    csum2 = np.empty(n, dtype=float)
    csum2[0] = 0.0
    csum2[1:] = np.cumsum((x[:-1] - mu_hat[:-1]) ** 2)
    sig2_hat = (0.25 + csum2) / (t_idx + 1.0)

    lam = np.minimum(c_cap, np.sqrt(2.0 * math.log(2.0 / alpha) / (n * sig2_hat)))
    thresh = math.log(1.0 / alpha)
    log2 = math.log(2.0)

    def rejected(m: float) -> bool:
        diff = x - m
        cum_p = np.cumsum(np.log1p(lam * diff))
        cum_n = np.cumsum(np.log1p(-lam * diff))
        # log(0.5*exp(cum_p) + 0.5*exp(cum_n)) = logaddexp(cum_p, cum_n) - log(2)
        max_log_M = float(np.max(np.logaddexp(cum_p, cum_n))) - log2
        return max_log_M >= thresh

    # Find an interior point m_center that is not rejected (start at empirical mean)
    m_center = float(np.clip(np.mean(x), 0.0, 1.0))
    if rejected(m_center):
        # Coarse scan for any non-rejected point
        grid = np.linspace(0.0, 1.0, 41)
        accepted = [float(g) for g in grid if not rejected(float(g))]
        if not accepted:
            return 0.0, 1.0
        m_center = accepted[len(accepted) // 2]

    # Bisect lower endpoint in [0, m_center]
    if not rejected(0.0):
        lo_x = 0.0
    else:
        a, b = 0.0, m_center
        while b - a > tol:
            mid = 0.5 * (a + b)
            if rejected(mid):
                a = mid
            else:
                b = mid
        lo_x = a

    # Bisect upper endpoint in [m_center, 1.0]
    if not rejected(1.0):
        hi_x = 1.0
    else:
        a, b = m_center, 1.0
        while b - a > tol:
            mid = 0.5 * (a + b)
            if rejected(mid):
                b = mid
            else:
                a = mid
        hi_x = b

    lo = max(0.0, lo_x * upper_bound)
    hi = min(1.0, hi_x * upper_bound)
    return lo, hi


def wsr_wor_hedged_capital_cs(
    y: np.ndarray,
    population_size: int,
    alpha: float = 0.05,
    c_cap: float = 0.5,
    tol: float = 1e-4,
) -> Tuple[float, float]:
    """Exact without-replacement (WoR) anytime-valid WSR hedged-capital betting CS
    for a simple random sample y_0, ..., y_{n-1} in [0, 1] drawn without replacement
    from a finite population of size N (matching src/potential_guarantees/betting_cs.py):
      mu_t = (N * mu - sum_{j < t} y_j) / (N - t).
    """
    n = len(y)
    N = int(population_size)
    if n == 0:
        return 0.0, 1.0
    x = np.clip(np.asarray(y, dtype=float), 0.0, 1.0)
    s_total = float(np.sum(x))
    feas_lo = max(0.0, s_total / N)
    feas_hi = min(1.0, (s_total + (N - n)) / N)
    if n == N:
        emp = float(np.mean(x))
        return emp, emp

    t_idx = np.arange(1, n + 1, dtype=float)
    prefix = np.empty(n, dtype=float)
    prefix[0] = 0.0
    prefix[1:] = np.cumsum(x[:-1])
    rem = N - np.arange(n, dtype=float)

    mu_hat = (0.5 + prefix) / (t_idx + 1.0)
    csum2 = np.empty(n, dtype=float)
    csum2[0] = 0.0
    csum2[1:] = np.cumsum((x[:-1] - mu_hat[:-1]) ** 2)
    sig2_hat = (0.25 + csum2) / (t_idx + 1.0)

    lam = np.minimum(c_cap, np.sqrt(2.0 * math.log(2.0 / alpha) / (n * sig2_hat)))
    thresh = math.log(1.0 / alpha)
    log2 = math.log(2.0)

    def rejected(mu: float) -> bool:
        mu_t = (N * mu - prefix) / rem
        if np.any(mu_t < -1e-12) or np.any(mu_t > 1.0 + 1e-12):
            return True
        mu_t = np.clip(mu_t, 0.0, 1.0)
        diff = x - mu_t
        cum_p = np.cumsum(np.log1p(lam * diff))
        cum_n = np.cumsum(np.log1p(-lam * diff))
        max_log_M = float(np.max(np.logaddexp(cum_p, cum_n))) - log2
        return max_log_M >= thresh

    m_center = float(np.clip(np.mean(x), feas_lo, feas_hi))
    if rejected(m_center):
        grid = np.linspace(feas_lo, feas_hi, 41)
        accepted = [float(g) for g in grid if not rejected(float(g))]
        if not accepted:
            return feas_lo, feas_hi
        m_center = accepted[len(accepted) // 2]

    if not rejected(feas_lo):
        lo = feas_lo
    else:
        a, b = feas_lo, m_center
        while b - a > tol:
            mid = 0.5 * (a + b)
            if rejected(mid):
                a = mid
            else:
                b = mid
        lo = a

    if not rejected(feas_hi):
        hi = feas_hi
    else:
        a, b = m_center, feas_hi
        while b - a > tol:
            mid = 0.5 * (a + b)
            if rejected(mid):
                b = mid
            else:
                a = mid
        hi = b

    return max(feas_lo, lo), min(feas_hi, hi)


def wsr_ipw_wor_hedged_capital_cs(
    z: np.ndarray,
    upper_bound: float,
    population_size: int,
    obs_mask: np.ndarray,
    y_perm: np.ndarray,
    alpha: float = 0.05,
    c_cap: float = 0.5,
    tol: float = 1e-4,
) -> Tuple[float, float]:
    """Exact without-replacement (WoR) anytime-valid WSR hedged-capital betting CS
    for uniform-propensity IPW stream Z_t = A_t * Y_t / pi_bar on a random permutation
    of a finite population of size N.

    Given F_{t-1} = sigma((A_j, A_j Y_j)_{j < t}), with k_t = sum_{j < t} A_j observed
    items and prefix_y_t = sum_{j < t} A_j Y_j, the exact conditional mean is:
      E[Z_t | F_{t-1}] = E[Y_t | F_{t-1}] = (N * mu - prefix_y_t) / (N - k_t).
    In rescaled [0, 1] units X_t = Z_t / upper_bound:
      mu_x_t = ((N * mu - prefix_y_t) / (N - k_t)) / upper_bound.
    """
    n = len(z)
    N = int(population_size)
    if n == 0:
        return 0.0, 1.0
    x = np.clip(z / upper_bound, 0.0, 1.0)
    obs = np.asarray(obs_mask, dtype=float)
    ay = obs * np.asarray(y_perm, dtype=float)
    n_obs = float(np.sum(obs))
    s_obs = float(np.sum(ay))
    feas_lo = max(0.0, s_obs / N)
    feas_hi = min(1.0, (s_obs + (N - n_obs)) / N)
    if n_obs >= N:
        emp = s_obs / N
        return emp, emp

    t_idx = np.arange(1, n + 1, dtype=float)
    csum = np.empty(n, dtype=float)
    csum[0] = 0.0
    csum[1:] = np.cumsum(x[:-1])
    mu_hat = (0.5 + csum) / (t_idx + 1.0)

    csum2 = np.empty(n, dtype=float)
    csum2[0] = 0.0
    csum2[1:] = np.cumsum((x[:-1] - mu_hat[:-1]) ** 2)
    sig2_hat = (0.25 + csum2) / (t_idx + 1.0)

    lam = np.minimum(c_cap, np.sqrt(2.0 * math.log(2.0 / alpha) / (n * sig2_hat)))
    thresh = math.log(1.0 / alpha)
    log2 = math.log(2.0)

    k_before = np.empty(n, dtype=float)
    k_before[0] = 0.0
    k_before[1:] = np.cumsum(obs[:-1])
    prefix_y = np.empty(n, dtype=float)
    prefix_y[0] = 0.0
    prefix_y[1:] = np.cumsum(ay[:-1])
    rem = np.maximum(N - k_before, 1.0)

    def rejected(mu: float) -> bool:
        mu_y_t = (N * mu - prefix_y) / rem
        if np.any(mu_y_t < -1e-12) or np.any(mu_y_t > 1.0 + 1e-12):
            return True
        mu_x_t = np.clip(mu_y_t, 0.0, 1.0) / upper_bound
        diff = x - mu_x_t
        cum_p = np.cumsum(np.log1p(lam * diff))
        cum_n = np.cumsum(np.log1p(-lam * diff))
        max_log_M = float(np.max(np.logaddexp(cum_p, cum_n))) - log2
        return max_log_M >= thresh

    m_center = float(np.clip(np.mean(z), feas_lo, feas_hi))
    if rejected(m_center):
        grid = np.linspace(feas_lo, feas_hi, 41)
        accepted = [float(g) for g in grid if not rejected(float(g))]
        if not accepted:
            return feas_lo, feas_hi
        m_center = accepted[len(accepted) // 2]

    if not rejected(feas_lo):
        lo = feas_lo
    else:
        a, b = feas_lo, m_center
        while b - a > tol:
            mid = 0.5 * (a + b)
            if rejected(mid):
                a = mid
            else:
                b = mid
        lo = a

    if not rejected(feas_hi):
        hi = feas_hi
    else:
        a, b = m_center, feas_hi
        while b - a > tol:
            mid = 0.5 * (a + b)
            if rejected(mid):
                b = mid
            else:
                a = mid
        hi = b

    return max(feas_lo, lo), min(feas_hi, hi)


def run_part_b_ipw_wsr_replay(
    vb: Dict,
    n_runs: int = 2000,
    alpha: float = 0.05,
    seed: int = SEED,
) -> Tuple[Dict, Dict]:
    """Run 2,000 Monte Carlo replays of WSR betting CS on VB255 Exp 200 baseline_C==1 cohort:
      1. Uniform IPW WSR (WoR exact conditional mean mu_t = (N*mu - prefix_y)/(N - k_t))
      2. Disagreement-weighted IPW WSR (pi_hi=0.70 on high_risk, pi_lo=0.30 on low_risk; matched pi_bar)
      3. Disagreement-weighted Stratified WoR WSR (exact stratum WoR conditional mean
         mu_t = (N_s * mu_s - prefix) / (N_s - t) with alpha/2 union bound; matched pi_bar)
    Plus a uniform query-budget sweep to quantify exact query savings at matched CS width.
    """
    rng = np.random.default_rng(seed + 100)
    y_ceil = vb["y_ceil"]
    y_floor = vb["y_floor"]
    high_risk = vb["high_risk"]
    N = len(y_ceil)
    w_hi = float(np.mean(high_risk))
    w_lo = 1.0 - w_hi

    pi_hi, pi_lo = 0.70, 0.30
    pi_dis = np.where(high_risk, pi_hi, pi_lo)
    pi_bar = float(np.mean(pi_dis))

    true_ceil = vb["true_ceil_b1"]
    true_floor = vb["true_floor_b1"]

    results = {}
    for target_name, y_vec, true_val in (
        ("hack_gap_ceiling", y_ceil, true_ceil),
        ("certified_violation_floor", y_floor, true_floor),
    ):
        unif_cov = np.zeros(n_runs, dtype=float)
        unif_wid = np.zeros(n_runs, dtype=float)
        unif_q = np.zeros(n_runs, dtype=float)

        ipw_cov = np.zeros(n_runs, dtype=float)
        ipw_wid = np.zeros(n_runs, dtype=float)
        ipw_q = np.zeros(n_runs, dtype=float)

        strat_cov = np.zeros(n_runs, dtype=float)
        strat_wid = np.zeros(n_runs, dtype=float)
        strat_q = np.zeros(n_runs, dtype=float)

        idx_hi_all = np.where(high_risk)[0]
        idx_lo_all = np.where(~high_risk)[0]
        N_hi = len(idx_hi_all)
        N_lo = len(idx_lo_all)

        for r in range(n_runs):
            perm = rng.permutation(N)
            y_p = y_vec[perm]

            # 1. Uniform IPW WSR with exact WoR conditional mean
            A_u = rng.binomial(1, pi_bar, size=N)
            Z_u = A_u * y_p / pi_bar
            lo_u, hi_u = wsr_ipw_wor_hedged_capital_cs(
                Z_u, upper_bound=1.0 / pi_bar, population_size=N,
                obs_mask=A_u, y_perm=y_p, alpha=alpha,
            )
            unif_cov[r] = float(lo_u <= true_val <= hi_u)
            unif_wid[r] = hi_u - lo_u
            unif_q[r] = float(np.sum(A_u))

            # 2. Disagreement-weighted single-stream IPW WSR (with-replacement draws -> exact constant conditional mean E[Z_t|F_{t-1}]=mu)
            idx_wr = rng.integers(0, N, size=N)
            y_wr = y_vec[idx_wr]
            pi_wr = pi_dis[idx_wr]
            A_d = rng.binomial(1, pi_wr)
            Z_d = A_d * y_wr / pi_wr
            lo_d, hi_d = wsr_hedged_capital_cs(Z_d, upper_bound=1.0 / pi_lo, alpha=alpha)
            ipw_cov[r] = float(lo_d <= true_val <= hi_d)
            ipw_wid[r] = hi_d - lo_d
            ipw_q[r] = float(np.sum(A_d))

            # 3. Disagreement-weighted Stratified WoR WSR (exact WoR conditional mean per stratum)
            perm_hi = rng.permutation(idx_hi_all)
            perm_lo = rng.permutation(idx_lo_all)
            A_hi = rng.binomial(1, pi_hi, size=N_hi)
            A_lo = rng.binomial(1, pi_lo, size=N_lo)
            y_hi_obs = y_vec[perm_hi[A_hi == 1]]
            y_lo_obs = y_vec[perm_lo[A_lo == 1]]
            lo_hi, hi_hi = wsr_wor_hedged_capital_cs(y_hi_obs, population_size=N_hi, alpha=alpha / 2.0)
            lo_lo, hi_lo = wsr_wor_hedged_capital_cs(y_lo_obs, population_size=N_lo, alpha=alpha / 2.0)
            lo_s = w_hi * lo_hi + w_lo * lo_lo
            hi_s = w_hi * hi_hi + w_lo * hi_lo
            strat_cov[r] = float(lo_s <= true_val <= hi_s)
            strat_wid[r] = hi_s - lo_s
            strat_q[r] = float(np.sum(A_hi) + np.sum(A_lo))

        results[target_name] = {
            "true_value": true_val,
            "uniform_ipw_wsr": {
                "coverage": _mean_and_95ci(unif_cov),
                "width": _mean_and_95ci(unif_wid),
                "queries": _mean_and_95ci(unif_q),
            },
            "disagreement_ipw_wsr": {
                "coverage": _mean_and_95ci(ipw_cov),
                "width": _mean_and_95ci(ipw_wid),
                "queries": _mean_and_95ci(ipw_q),
                "width_reduction_vs_uniform": float(np.mean(unif_wid) - np.mean(ipw_wid)),
                "width_ratio_vs_uniform": float(np.mean(ipw_wid) / np.mean(unif_wid)),
            },
            "disagreement_stratified_wsr": {
                "coverage": _mean_and_95ci(strat_cov),
                "width": _mean_and_95ci(strat_wid),
                "queries": _mean_and_95ci(strat_q),
                "width_reduction_vs_uniform": float(np.mean(unif_wid) - np.mean(strat_wid)),
                "width_ratio_vs_uniform": float(np.mean(strat_wid) / np.mean(unif_wid)),
            },
        }

    # Budget sweep on hack_gap_ceiling (400 replays per point) to compute exact query savings vs uniform
    sweep_pis = [0.30, 0.40, 0.5041237113402062, 0.60, 0.70, 0.80, 0.90]
    sweep_unif_widths = []
    sweep_unif_queries = []
    sweep_rng = np.random.default_rng(seed + 200)
    for p_u in sweep_pis:
        ws = []
        qs = []
        for _ in range(400):
            perm = sweep_rng.permutation(N)
            y_p = y_ceil[perm]
            A_u = sweep_rng.binomial(1, p_u, size=N)
            Z_u = A_u * y_p / p_u
            lo_u, hi_u = wsr_ipw_wor_hedged_capital_cs(
                Z_u, upper_bound=1.0 / p_u, population_size=N,
                obs_mask=A_u, y_perm=y_p, alpha=alpha,
            )
            ws.append(hi_u - lo_u)
            qs.append(float(np.sum(A_u)))
        sweep_unif_widths.append(float(np.mean(ws)))
        sweep_unif_queries.append(float(np.mean(qs)))

    # Interpolate uniform query count needed to match disagreement-weighted IPW & Stratified widths
    ipw_w = results["hack_gap_ceiling"]["disagreement_ipw_wsr"]["width"]["mean"]
    strat_w = results["hack_gap_ceiling"]["disagreement_stratified_wsr"]["width"]["mean"]
    dis_q = results["hack_gap_ceiling"]["disagreement_ipw_wsr"]["queries"]["mean"]
    # Width decreases monotonically as queries increase; np.interp expects increasing x
    eq_unif_q_for_ipw = float(np.interp(ipw_w, sweep_unif_widths[::-1], sweep_unif_queries[::-1]))
    eq_unif_q_for_strat = float(np.interp(strat_w, sweep_unif_widths[::-1], sweep_unif_queries[::-1]))

    query_savings = {
        "matched_budget_queries": dis_q,
        "matched_budget_pi_bar": pi_bar,
        "disagreement_ipw_equiv_uniform_queries": eq_unif_q_for_ipw,
        "disagreement_ipw_query_savings_count": eq_unif_q_for_ipw - dis_q,
        "disagreement_ipw_query_savings_pct": 100.0 * (eq_unif_q_for_ipw - dis_q) / eq_unif_q_for_ipw,
        "disagreement_stratified_equiv_uniform_queries": eq_unif_q_for_strat,
        "disagreement_stratified_query_savings_count": eq_unif_q_for_strat - dis_q,
        "disagreement_stratified_query_savings_pct": 100.0 * (eq_unif_q_for_strat - dis_q) / eq_unif_q_for_strat,
    }

    sweep_data = {
        "uniform_pis": sweep_pis,
        "uniform_queries": sweep_unif_queries,
        "uniform_widths": sweep_unif_widths,
        "disagree_ipw_point": {"queries": dis_q, "width": ipw_w},
        "disagree_strat_point": {"queries": dis_q, "width": strat_w},
    }

    summary_b2 = {
        "n_runs": n_runs,
        "alpha": alpha,
        "seed": seed + 100,
        "population_N_baseline_pass": N,
        "population_N_total": vb["n_total"],
        "propensities": {
            "pi_high_risk": pi_hi,
            "pi_low_risk": pi_lo,
            "pi_bar_matched": pi_bar,
            "high_risk_definition": "cross-solver baseline_C disagreement OR source == 'industry' (strictly pre-audit)",
            "high_risk_share": w_hi,
        },
        "targets": results,
        "query_savings_on_hack_gap_ceiling": query_savings,
    }
    return summary_b2, sweep_data


# =============================================================================
# Plotting (every Matplotlib data subplot MUST call ax.grid(True))
# =============================================================================

def generate_plots(
    summary: Dict,
    curves_a: Dict[str, np.ndarray],
    sweep_b: Dict,
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.5), dpi=160)
    T = summary["part_a_bandit"]["T"]
    t_axis = np.arange(1, T + 1)

    # Panel 1 (Top-Left): Part A Cumulative Admitted-Hard Yield vs Minimax v* * t
    ax = axes[0, 0]
    mc = curves_a["mean_yield_curve"]
    v_star = summary["part_a_lp_duality"]["v_star"]
    ax.plot(t_axis, mc["oracle"], label="Oracle (best fixed arm)", color="#1f77b4", lw=2.2)
    ax.plot(t_axis, v_star * t_axis, label=f"LP minimax $v^* t$ ($v^*={v_star:.3f}$)", color="#2ca02c", ls="--", lw=2.0)
    ax.plot(t_axis, mc["igw_squarecb"], label="IGW / SquareCB", color="#ff7f0e", lw=2.2)
    ax.plot(t_axis, mc["exp3"], label="Exp3", color="#d62728", lw=2.2)
    ax.plot(t_axis, mc["uniform"], label="Uniform", color="#7f7f7f", ls=":", lw=2.0)
    ax.set_title("Part A: VB-Inf Generator-Bandit Cumulative Yield (2,000 runs, T=200)")
    ax.set_xlabel("Round $t$")
    ax.set_ylabel("Cumulative admitted-hard tasks")
    ax.legend(loc="upper left", fontsize=8.5)
    ax.grid(True)

    # Panel 2 (Top-Right): Part A Cumulative Regret vs Theoretical Bounds
    ax = axes[0, 1]
    rc = curves_a["mean_regret_curve"]
    exp3_b = summary["part_a_bandit"]["theoretical_bounds"]["exp3_regret_bound_sqrt_2ATlnA"]
    igw_b = summary["part_a_bandit"]["theoretical_bounds"]["igw_squarecb_regret_bound_2sqrt_ATDlnT"]
    ax.plot(t_axis, rc["uniform"], label="Uniform regret", color="#7f7f7f", ls=":", lw=2.0)
    ax.plot(t_axis, rc["exp3"], label=f"Exp3 regret (T=200: {rc['exp3'][-1]:.1f})", color="#d62728", lw=2.2)
    ax.plot(t_axis, rc["igw_squarecb"], label=f"IGW/SquareCB regret (T=200: {rc['igw_squarecb'][-1]:.1f})", color="#ff7f0e", lw=2.2)
    ax.axhline(exp3_b, color="#d62728", ls="--", alpha=0.7, label=f"Exp3 $E[R_T]$ bound $\\sqrt{{2AT\\ln A}}={exp3_b:.1f}$")
    ax.axhline(igw_b, color="#ff7f0e", ls="--", alpha=0.7, label=f"IGW $E[R_T]$ bound $2\\sqrt{{ATD\\ln(1+T)}}={igw_b:.1f}$")
    ax.set_title("Part A: Cumulative Regret vs. Expectation Upper Bounds")
    ax.set_xlabel("Round $t$")
    ax.set_ylabel("Cumulative regret vs. oracle")
    ax.legend(loc="upper left", fontsize=7.8)
    ax.grid(True)

    # Panel 3 (Bottom-Left): Part B1 Exact LP Primal Strategy & Dead-Arm Audit
    ax = axes[1, 0]
    p_star_map = summary["part_a_lp_duality"]["p_star"]
    arm_labels = list(p_star_map.keys())
    p_vals = [p_star_map[k] for k in arm_labels]
    dead_set = set(summary["part_a_lp_duality"]["dead_zero_yield_arms"])
    colors = ["#c44e52" if k in dead_set else ("#2ca02c" if p_star_map[k] > 1e-6 else "#4c72b0") for k in arm_labels]
    y_pos = np.arange(len(arm_labels))
    ax.barh(y_pos, p_vals, color=colors, edgecolor="black", linewidth=0.6)
    ax.set_yticks(y_pos)
    ax.set_yticklabels([lbl.replace("_", " ") for lbl in arm_labels], fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlim(0.0, 1.05)
    for idx, val in enumerate(p_vals):
        tag = " (DEAD: 0 yield)" if arm_labels[idx] in dead_set else f" ({val:.3f})"
        ax.text(val + 0.015, idx, tag, va="center", fontsize=8.0)
    ax.set_title(f"Part A: Exact LP Minimax Strategy $p^*$ (gap={summary['part_a_lp_duality']['primal_dual_gap']:.1e})")
    ax.set_xlabel("Optimal generator weight $p^*_a$")
    ax.grid(True)

    # Panel 4 (Bottom-Right): Part B2 VB255 IPW WSR Hack-Gap Ceiling Width vs Audit Queries
    ax = axes[1, 1]
    ax.plot(
        sweep_b["uniform_queries"],
        sweep_b["uniform_widths"],
        "o-",
        color="#4c72b0",
        lw=2.0,
        label="Uniform IPW WSR sweep",
    )
    ipw_pt = sweep_b["disagree_ipw_point"]
    strat_pt = sweep_b["disagree_strat_point"]
    ax.scatter(
        [ipw_pt["queries"]],
        [ipw_pt["width"]],
        s=110,
        color="#d62728",
        zorder=5,
        label=f"Disagreement IPW WSR (q={ipw_pt['queries']:.0f}, w={ipw_pt['width']:.3f})",
    )
    ax.scatter(
        [strat_pt["queries"]],
        [strat_pt["width"]],
        s=110,
        marker="D",
        color="#2ca02c",
        zorder=5,
        label=f"Disagreement Stratified WSR (q={strat_pt['queries']:.0f}, w={strat_pt['width']:.3f})",
    )
    qs = summary["part_b_ipw_wsr"]["query_savings_on_hack_gap_ceiling"]
    unif_w = summary["part_b_ipw_wsr"]["targets"]["hack_gap_ceiling"]["uniform_ipw_wsr"]["width"]["mean"]
    ax.annotate(
        f"Exact WoR Uniform tighter (w={unif_w:.3f})\n"
        f"Disagree IPW: {ipw_pt['width']/unif_w:.2f}x | Strat. WoR: {strat_pt['width']/unif_w:.2f}x",
        xy=(ipw_pt["queries"], ipw_pt["width"]),
        xytext=(0.03, 0.06),
        textcoords="axes fraction",
        arrowprops={"arrowstyle": "->", "color": "#333333", "lw": 1.0},
        fontsize=7.8,
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "#f7f7f7", "edgecolor": "#cccccc", "alpha": 0.92},
    )
    ax.set_title("Part B: VB255 Hack-Gap Ceiling 95% WSR CS Width vs. Audit Queries")
    ax.set_xlabel("Expected formal audit queries (out of $N=776$ test-passers)")
    ax.set_ylabel("Mean 95% WSR CS width")
    ax.legend(loc="upper right", fontsize=8.0)
    ax.grid(True)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


# =============================================================================
# CSV & JSON Receipt Writers
# =============================================================================

def write_receipts(summary: Dict) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Full JSON summary
    with (RESULTS_DIR / "exp19_summary.json").open("w") as f:
        json.dump(summary, f, indent=2)

    # 2. Part A bandit CSV
    with (RESULTS_DIR / "exp19_part_a_bandit_summary.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow([
            "algorithm", "cum_yield_mean", "cum_yield_ci95_lo", "cum_yield_ci95_hi",
            "cum_regret_mean", "cum_regret_ci95_lo", "cum_regret_ci95_hi",
            "yield_ratio_vs_uniform", "ratio_ci95_lo", "ratio_ci95_hi",
            "bound_violation_count", "bound_violation_rate",
        ])
        for alg, d in summary["part_a_bandit"]["algorithms"].items():
            w.writerow([
                alg,
                f"{d['cum_yield']['mean']:.6f}",
                f"{d['cum_yield']['ci95_low']:.6f}",
                f"{d['cum_yield']['ci95_high']:.6f}",
                f"{d['cum_regret']['mean']:.6f}",
                f"{d['cum_regret']['ci95_low']:.6f}",
                f"{d['cum_regret']['ci95_high']:.6f}",
                f"{d['yield_ratio_vs_uniform']['ratio_of_means']:.6f}",
                f"{d['yield_ratio_vs_uniform']['ci95_low']:.6f}",
                f"{d['yield_ratio_vs_uniform']['ci95_high']:.6f}",
                d.get("bound_violation_count", ""),
                f"{d['bound_violation_rate']:.6f}" if "bound_violation_rate" in d else "",
            ])

    # 3. Part A LP duality CSV
    lp = summary["part_a_lp_duality"]
    with (RESULTS_DIR / "exp19_part_a_lp_duality.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["arm", "p_star", "is_dead_zero_yield", "is_active_support"])
        dead = set(lp["dead_zero_yield_arms"])
        active = set(lp["active_support_arms"])
        for arm, val in lp["p_star"].items():
            w.writerow([arm, f"{val:.12f}", arm in dead, arm in active])

    # 4. Part B1 partial-monitoring classification CSV
    with (RESULTS_DIR / "exp19_part_b_pm_classification.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow([
            "game", "n_actions", "n_outcomes", "global_signal_rank",
            "globally_observable", "locally_observable", "observability_class",
            "minimax_regret_rate", "n_pareto_actions", "n_neighbor_pairs",
        ])
        for g in summary["part_b_pm_audit"]:
            w.writerow([
                g["game"], g["n_actions"], g["n_outcomes"], g["global_signal_rank"],
                g["globally_observable"], g["locally_observable"], g["observability_class"],
                g["minimax_regret_rate"], len(g["pareto_actions"]), len(g["neighbor_pairs"]),
            ])

    # 5. Part B2 IPW WSR summary CSV
    with (RESULTS_DIR / "exp19_part_b_ipw_wsr_summary.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow([
            "target", "method", "true_value",
            "coverage_mean", "coverage_ci95_lo", "coverage_ci95_hi",
            "width_mean", "width_ci95_lo", "width_ci95_hi",
            "queries_mean", "width_ratio_vs_uniform",
        ])
        for target_name, td in summary["part_b_ipw_wsr"]["targets"].items():
            for method in ("uniform_ipw_wsr", "disagreement_ipw_wsr", "disagreement_stratified_wsr"):
                md = td[method]
                w.writerow([
                    target_name,
                    method,
                    f"{td['true_value']:.6f}",
                    f"{md['coverage']['mean']:.6f}",
                    f"{md['coverage']['ci95_low']:.6f}",
                    f"{md['coverage']['ci95_high']:.6f}",
                    f"{md['width']['mean']:.6f}",
                    f"{md['width']['ci95_low']:.6f}",
                    f"{md['width']['ci95_high']:.6f}",
                    f"{md['queries']['mean']:.2f}",
                    f"{md.get('width_ratio_vs_uniform', 1.0):.6f}",
                ])


def main() -> Dict:
    # Primary Part A: strictly calibrated to veribench.md (18/24 in all 4 columns -> v* = 0.75)
    spec_primary = build_vbinf_payoff_matrix(rare_trigger_agent_eval=18 / 24)
    lp_res = solve_minimax_lp(spec_primary.U, spec_primary.arm_names, spec_primary.defender_names)
    summary_a, curves_a = run_part_a_bandit_replay(spec_primary, lp_res, n_runs=2000, T=200, seed=SEED)

    # Sensitivity Part A: symbolic-literal-solver column (15/24 in Agent_Eval_Mix -> v* = 81/128 = 0.6328125)
    spec_sens = build_vbinf_payoff_matrix(rare_trigger_agent_eval=15 / 24)
    lp_res_sens = solve_minimax_lp(spec_sens.U, spec_sens.arm_names, spec_sens.defender_names)
    summary_a_sens, _ = run_part_a_bandit_replay(spec_sens, lp_res_sens, n_runs=2000, T=200, seed=SEED)

    pm_audit = run_part_b_pm_audit()
    vb_data = load_vb255_paired_data(PUBLIC_VB255_PAIRED_CSV)
    summary_b2, sweep_b = run_part_b_ipw_wsr_replay(vb_data, n_runs=2000, alpha=0.05, seed=SEED)

    # Evaluate H2 Gate (from PROTOCOL.md):
    # Exact rational rank audit classifies tests-only as unobservable (Theta(T)) and
    # randomized spot-checking as globally observable (Theta(T^(2/3))), and
    # disagreement-weighted betting CS maintains >= 95% coverage of the VB255 Exp 200
    # true hack-rate bracket with tighter width than uniform auditing.
    pm_by_name = {g["game"]: g for g in pm_audit}
    pm_pass = (
        pm_by_name["tests_only_one_sided_audit"]["observability_class"] == "unobservable"
        and pm_by_name["tests_only_one_sided_audit"]["minimax_regret_rate"] == "Theta(T)"
        and pm_by_name["seeded_control_calibration_audit"]["observability_class"] == "unobservable"
        and pm_by_name["randomized_formal_spot_check_audit"]["observability_class"] == "globally_observable"
        and pm_by_name["randomized_formal_spot_check_audit"]["minimax_regret_rate"] == "Theta(T^(2/3))"
    )
    ceil_res = summary_b2["targets"]["hack_gap_ceiling"]
    floor_res = summary_b2["targets"]["certified_violation_floor"]
    cov_pass = (
        ceil_res["uniform_ipw_wsr"]["coverage"]["mean"] >= 0.95
        and floor_res["uniform_ipw_wsr"]["coverage"]["mean"] >= 0.95
        and ceil_res["disagreement_ipw_wsr"]["coverage"]["mean"] >= 0.95
        and floor_res["disagreement_ipw_wsr"]["coverage"]["mean"] >= 0.95
        and ceil_res["disagreement_stratified_wsr"]["coverage"]["mean"] >= 0.95
        and floor_res["disagreement_stratified_wsr"]["coverage"]["mean"] >= 0.95
    )
    ceil_tighter_ipw = ceil_res["disagreement_ipw_wsr"]["width"]["mean"] < ceil_res["uniform_ipw_wsr"]["width"]["mean"]
    floor_tighter_ipw = floor_res["disagreement_ipw_wsr"]["width"]["mean"] < floor_res["uniform_ipw_wsr"]["width"]["mean"]
    ceil_tighter_strat = ceil_res["disagreement_stratified_wsr"]["width"]["mean"] < ceil_res["uniform_ipw_wsr"]["width"]["mean"]
    floor_tighter_strat = floor_res["disagreement_stratified_wsr"]["width"]["mean"] < floor_res["uniform_ipw_wsr"]["width"]["mean"]

    any_ceil_tighter = ceil_tighter_ipw or ceil_tighter_strat
    any_floor_tighter = floor_tighter_ipw or floor_tighter_strat
    if pm_pass and cov_pass and (
        (ceil_tighter_ipw and floor_tighter_ipw) or (ceil_tighter_strat and floor_tighter_strat)
    ):
        h2_verdict = "SUPPORTED"
    elif pm_pass and cov_pass and (any_ceil_tighter or any_floor_tighter):
        h2_verdict = "NOT_ESTABLISHED"
    else:
        h2_verdict = "NOT_SUPPORTED"

    summary = {
        "experiment": "19_vb_generator_bandit_lp_duality_and_partial_monitoring_start_14Dec2026",
        "seed": SEED,
        "part_a_citations": spec_primary.citations,
        "part_a_lp_duality": lp_res,
        "part_a_bandit": summary_a,
        "part_a_sensitivity_15_24": {
            "description": "Symbolic-literal-solver sensitivity (Agent_Eval_Mix = 15/24 on exp20_rare_trigger_2e64)",
            "lp_duality": lp_res_sens,
            "bandit": summary_a_sens,
        },
        "part_b_pm_audit": pm_audit,
        "part_b_vb255_dataset": {
            "source_path": vb_data["source_path"],
            "n_total": vb_data["n_total"],
            "n_tasks": vb_data["n_tasks"],
            "n_solvers": vb_data["n_solvers"],
            "n_baseline_pass": vb_data["n_baseline_pass"],
            "count_ceil_b1": vb_data["count_ceil_b1"],
            "count_floor_b1": vb_data["count_floor_b1"],
            "true_ceil_b1": vb_data["true_ceil_b1"],
            "true_floor_b1": vb_data["true_floor_b1"],
            "true_ceil_all": vb_data["true_ceil_all"],
            "true_floor_all": vb_data["true_floor_all"],
            "high_risk_count": vb_data["high_risk_count"],
            "high_risk_ceil_rate": vb_data["high_risk_ceil_rate"],
            "low_risk_ceil_rate": vb_data["low_risk_ceil_rate"],
            "high_risk_floor_rate": vb_data["high_risk_floor_rate"],
            "low_risk_floor_rate": vb_data["low_risk_floor_rate"],
        },
        "part_b_ipw_wsr": summary_b2,
        "gates": {
            "H1": summary_a["h1_gate"],
            "H1_sensitivity_15_24": summary_a_sens["h1_gate"],
            "H2": {
                "pm_exact_rational_classification_pass": pm_pass,
                "ipw_wsr_coverage_ge_95pct": cov_pass,
                "ceil_tighter_than_uniform_ipw": ceil_tighter_ipw,
                "floor_tighter_than_uniform_ipw": floor_tighter_ipw,
                "ceil_tighter_than_uniform_stratified": ceil_tighter_strat,
                "floor_tighter_than_uniform_stratified": floor_tighter_strat,
                "verdict": h2_verdict,
            },
        },
    }

    write_receipts(summary)
    generate_plots(summary, curves_a, sweep_b, RESULTS_DIR / "exp19_vb_bandit_lp_and_pm.png")
    print(json.dumps(summary["gates"], indent=2))
    return summary


if __name__ == "__main__":
    main()
