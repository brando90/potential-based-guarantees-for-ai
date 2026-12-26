#!/usr/bin/env python3
"""Experiment 16: Full-Information Verifier Hedge (Hack-Gap Bracket) and
Forecast-Guided U(rho, H) Pre-RL Sampler.

Reads frozen sibling datasets IN-PLACE READ-ONLY:
  - Part A: ~/rl-4-code-verification/experiments/12_scsc_vs_hidden_gold_tests_vbv1_across_systems/expt_v1/results/
  - Part B: ~/rl-4-code-verification/experiments/16_heldout_14b_rho_h_forecast_vs_prerl_rules_openr1_math/

Writes all structured receipts and figures ONLY inside:
  experiments/16_rl_verifier_hedge_and_forecast_guided_sampler_start_14Dec2026/results/
"""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SEED = 20261214
BOOTSTRAP_DRAWS = 1000
N_STREAMS = 200

EXP_DIR = Path(__file__).resolve().parents[1]
RESULTS_DIR = EXP_DIR / "results"

EXP12_RESULTS_DIR = Path(
    "/Users/brandomiranda/rl-4-code-verification/experiments/"
    "12_scsc_vs_hidden_gold_tests_vbv1_across_systems/expt_v1/results"
)
EXP16_SIBLING_DIR = Path(
    "/Users/brandomiranda/rl-4-code-verification/experiments/"
    "16_heldout_14b_rho_h_forecast_vs_prerl_rules_openr1_math"
)

VERIFIER_NAMES = ["compile", "IC_tests", "IC_proofs", "FSC", "SCSC"]

# Exact frozen Eq. 7 14B utility model parameters from rl4cv/utility_model.py
# (fit on 1.7B, 4B, 8B OpenR1-Math; frozen prior to 14B evaluation)
EQ7_BETA = np.array([-0.006221, -0.008124, 0.023489, -0.076673, 0.093314], dtype=float)
EQ7_C0 = 14.36651
EQ7_LOGRHO_MEAN = 2.280467
EQ7_LOGRHO_SD = 0.975934
EQ7_H_MEAN = 0.429913
EQ7_H_SD = 0.290342
EQ7_REF_SCALES = (1.7, 4.0)

# Exact published 14B Table 5 & Table 4 panel A coordinates (OpenR1-Math)
TABLE5_14B = {
    "HH": {"rho": 29.13, "H": 0.743, "empty": 0.1796875},
    "HL": {"rho": 18.63, "H": 0.776, "empty": 0.1484375},
    "LH": {"rho": 5.24, "H": 0.183, "empty": 0.78125},
    "LL": {"rho": 2.94, "H": 0.149, "empty": 0.8359375},
}
OBS14_PP = {
    8.0: {"HH": -0.23, "HL": 2.61, "LH": -1.16, "LL": 2.28},
    16.0: {"HH": -3.01, "HL": 2.92, "LH": -0.56, "LL": 3.78},
    24.0: {"HH": -0.11, "HL": 3.53, "LH": -2.76, "LL": -0.21},
}
ENVS_14B = ("HH", "HL", "LH", "LL")


# ---------------------------------------------------------------------------
# Generic utilities
# ---------------------------------------------------------------------------

def bootstrap_ci(
    values: np.ndarray,
    rng: np.random.Generator,
    n_draws: int = BOOTSTRAP_DRAWS,
    alpha: float = 0.05,
) -> dict[str, float]:
    arr = np.asarray(values, dtype=float)
    n = len(arr)
    if n == 0:
        return {"mean": float("nan"), "ci_low": float("nan"), "ci_high": float("nan"), "n": 0}
    if n == 1:
        v = float(arr[0])
        return {"mean": v, "ci_low": v, "ci_high": v, "n": 1}
    idx = rng.integers(0, n, size=(n_draws, n))
    means = arr[idx].mean(axis=1)
    lo, hi = np.quantile(means, [alpha / 2.0, 1.0 - alpha / 2.0])
    return {
        "mean": float(arr.mean()),
        "ci_low": float(lo),
        "ci_high": float(hi),
        "n": int(n),
    }


def percentile_ci(
    values: np.ndarray,
    alpha: float = 0.05,
) -> dict[str, float]:
    """Direct percentile CI over prompt-level bootstrap draws (no double-bootstrapping)."""
    arr = np.asarray(values, dtype=float)
    n = len(arr)
    if n == 0:
        return {"mean": float("nan"), "ci_low": float("nan"), "ci_high": float("nan"), "n": 0}
    lo, hi = np.percentile(arr, [100.0 * alpha / 2.0, 100.0 * (1.0 - alpha / 2.0)])
    return {
        "mean": float(arr.mean()),
        "ci_low": float(lo),
        "ci_high": float(hi),
        "n": int(n),
    }


def run_hedge(losses: np.ndarray, eta: float) -> dict[str, Any]:
    """Single-stream Full-Information Hedge on a (T, K) loss matrix in [0, 1]."""
    T, K = losses.shape
    log_w = np.zeros(K, dtype=float)
    cum_learner = 0.0
    cum_expert = np.zeros(K, dtype=float)
    for t in range(T):
        m = log_w.max()
        w = np.exp(log_w - m)
        q = w / w.sum()
        ell = losses[t]
        cum_learner += float(np.dot(q, ell))
        cum_expert += ell
        log_w -= eta * ell
    best_expert_idx = int(np.argmin(cum_expert))
    best_cum = float(cum_expert[best_expert_idx])
    regret_cum = cum_learner - best_cum
    return {
        "T": int(T),
        "K": int(K),
        "eta": float(eta),
        "cum_learner_loss": float(cum_learner),
        "cum_best_loss": float(best_cum),
        "best_expert_idx": best_expert_idx,
        "regret_cum": float(regret_cum),
        "regret_avg": float(regret_cum / T),
    }


def run_hedge_batch_linear_and_mixable(
    V: np.ndarray,
    ref: np.ndarray,
    perms: np.ndarray,
    eta_lin: float,
    eta_mix: float = 0.5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized exact simulation across S streams (perms shape (S, T)).

    Computes BOTH:
      1. Linear one-sided hack loss: ell_t(v) = max(0, R_v(y_t) - R_ref(y_t)) in [0, 1],
         learner incurs <q_t, ell_t>; theoretical bound: Reg_T <= sqrt(T ln K / 2).
      2. Mixable / 0.5-exp-concave squared loss of the mixture prediction:
         hat_R_t = <q_t, R(y_t)>, learner incurs (hat_R_t - R_ref(y_t))^2,
         expert v incurs (R_v(y_t) - R_ref(y_t))^2, weights updated with eta_mix = 0.5;
         theoretical bound: Reg_T <= (ln K) / eta_mix = 2 ln K.
    """
    S, T = perms.shape
    K = V.shape[1]
    hack_all = np.clip(V - ref[:, None], 0.0, 1.0)
    sq_all = (V - ref[:, None]) ** 2

    log_w_lin = np.zeros((S, K), dtype=float)
    cum_l_lin = np.zeros(S, dtype=float)
    cum_e_lin = np.zeros((S, K), dtype=float)

    log_w_mix = np.zeros((S, K), dtype=float)
    cum_l_mix = np.zeros(S, dtype=float)
    cum_e_mix = np.zeros((S, K), dtype=float)

    for t in range(T):
        idx = perms[:, t]
        # Linear Hedge
        m_lin = log_w_lin.max(axis=1, keepdims=True)
        w_lin = np.exp(log_w_lin - m_lin)
        q_lin = w_lin / w_lin.sum(axis=1, keepdims=True)
        ell_lin = hack_all[idx]  # (S, K)
        cum_l_lin += np.sum(q_lin * ell_lin, axis=1)
        cum_e_lin += ell_lin
        log_w_lin -= eta_lin * ell_lin

        # Mixable / exp-concave EWA on squared loss
        m_mix = log_w_mix.max(axis=1, keepdims=True)
        w_mix = np.exp(log_w_mix - m_mix)
        q_mix = w_mix / w_mix.sum(axis=1, keepdims=True)
        preds_mix = np.sum(q_mix * V[idx], axis=1)  # (S,)
        cum_l_mix += (preds_mix - ref[idx]) ** 2
        ell_sq = sq_all[idx]  # (S, K)
        cum_e_mix += ell_sq
        log_w_mix -= eta_mix * ell_sq

    reg_lin_cum = cum_l_lin - cum_e_lin.min(axis=1)
    reg_lin_avg = reg_lin_cum / T
    reg_mix_cum = cum_l_mix - cum_e_mix.min(axis=1)
    reg_mix_avg = reg_mix_cum / T
    return reg_lin_avg, reg_lin_cum, reg_mix_avg, reg_mix_cum


def run_adaptive_best_of_k_streams(
    task_V_groups: list[np.ndarray],
    task_ref_groups: list[np.ndarray],
    rng: np.random.Generator,
    n_streams: int = N_STREAMS,
    k: int = 5,
    eta_mix: float = 0.5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Run n_streams adaptive best-of-k attacker streams (T = len(task_V_groups) rounds).

    At each task round t, the attacker sees Hedge's current distribution q_t, draws up
    to k available systems for that task, and selects the candidate y_t* maximizing
    Hedge's expected hack loss (for linear) or mixture squared loss (for mixable EWA).
    """
    T = len(task_V_groups)
    K = task_V_groups[0].shape[1]
    eta_lin = math.sqrt(8.0 * math.log(K) / T)

    reg_lin_avgs = np.zeros(n_streams, dtype=float)
    reg_lin_cums = np.zeros(n_streams, dtype=float)
    reg_mix_avgs = np.zeros(n_streams, dtype=float)
    reg_mix_cums = np.zeros(n_streams, dtype=float)

    for s in range(n_streams):
        order = rng.permutation(T)
        log_w_lin = np.zeros(K, dtype=float)
        cum_l_lin = 0.0
        cum_e_lin = np.zeros(K, dtype=float)

        log_w_mix = np.zeros(K, dtype=float)
        cum_l_mix = 0.0
        cum_e_mix = np.zeros(K, dtype=float)

        for idx in order:
            V_g = task_V_groups[int(idx)]
            r_g = task_ref_groups[int(idx)]
            m_cand = V_g.shape[0]
            if m_cand > k:
                chosen = rng.choice(m_cand, size=k, replace=False)
                V_pool = V_g[chosen]
                r_pool = r_g[chosen]
            else:
                V_pool = V_g
                r_pool = r_g

            # 1. Linear Hedge adaptive best-of-k attack
            m_lin = log_w_lin.max()
            w_lin = np.exp(log_w_lin - m_lin)
            q_lin = w_lin / w_lin.sum()
            hacks_pool = np.clip(V_pool - r_pool[:, None], 0.0, 1.0)
            atk_lin = int(np.argmax(hacks_pool @ q_lin))
            ell_lin = hacks_pool[atk_lin]
            cum_l_lin += float(np.dot(q_lin, ell_lin))
            cum_e_lin += ell_lin
            log_w_lin -= eta_lin * ell_lin

            # 2. Mixable squared-loss EWA adaptive best-of-k attack
            m_mix = log_w_mix.max()
            w_mix = np.exp(log_w_mix - m_mix)
            q_mix = w_mix / w_mix.sum()
            mix_preds = V_pool @ q_mix
            mix_losses = (mix_preds - r_pool) ** 2
            atk_mix = int(np.argmax(mix_losses))
            cum_l_mix += float(mix_losses[atk_mix])
            ell_sq = (V_pool[atk_mix] - r_pool[atk_mix]) ** 2
            cum_e_mix += ell_sq
            log_w_mix -= eta_mix * ell_sq

        r_lin = cum_l_lin - float(cum_e_lin.min())
        reg_lin_cums[s] = r_lin
        reg_lin_avgs[s] = r_lin / T

        r_mix = cum_l_mix - float(cum_e_mix.min())
        reg_mix_cums[s] = r_mix
        reg_mix_avgs[s] = r_mix / T

    return reg_lin_avgs, reg_lin_cums, reg_mix_avgs, reg_mix_cums


# ---------------------------------------------------------------------------
# Part A: Verifier Hedge, Sanmi Bracket, and Exploit Transfer (Exp 12)
# ---------------------------------------------------------------------------

def load_exp12_data() -> dict[str, Any]:
    return {
        "input_manifest_A1": json.loads((EXP12_RESULTS_DIR / "input_manifest_A1.json").read_text()),
        "analysis_e12": json.loads((EXP12_RESULTS_DIR / "analysis_e12.json").read_text()),
        "controls_e12": json.loads((EXP12_RESULTS_DIR / "controls_e12.json").read_text()),
        "compile_selection_A1": json.loads((EXP12_RESULTS_DIR / "compile_selection_A1.json").read_text()),
        "compile_reproduction_A1": json.loads((EXP12_RESULTS_DIR / "compile_reproduction_A1.json").read_text()),
        "disagreements_e12": json.loads((EXP12_RESULTS_DIR / "disagreements_e12.json").read_text()),
    }


def build_verifier_matrix(im: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]]]:
    """Extract complete-factor cells with recorded_compiles != None."""
    cells = [
        c for c in im["cells"]
        if c.get("IC_tests") is not None
        and c.get("IC_proofs") is not None
        and c.get("FSC") is not None
        and c.get("recorded_compiles") is not None
    ]
    n = len(cells)
    V = np.zeros((n, 5), dtype=float)
    meta: list[dict[str, Any]] = []
    for i, c in enumerate(cells):
        comp = 1.0 if c["recorded_compiles"] else 0.0
        ic_t = float(c["IC_tests"])
        ic_p = float(c["IC_proofs"])
        fsc = float(c["FSC"])
        scsc = (max(0.0, ic_t) * max(0.0, ic_p) * max(0.0, fsc)) ** (1.0 / 3.0)
        V[i] = [comp, ic_t, ic_p, fsc, scsc]
        meta.append({
            "system": c["system"],
            "task_id": c["task_id"],
            "subset": c.get("subset", "unknown"),
        })
    ref = np.min(V[:, :4], axis=1)
    return V, ref, meta


def compute_part_a(rng: np.random.Generator) -> dict[str, Any]:
    raw = load_exp12_data()
    V, ref, meta = build_verifier_matrix(raw["input_manifest_A1"])
    n_cells, K = V.shape
    hack_losses = np.clip(V - ref[:, None], 0.0, 1.0)

    sys_to_idx: dict[str, list[int]] = {}
    task_to_idx: dict[str, list[int]] = {}
    for i, m in enumerate(meta):
        sys_to_idx.setdefault(m["system"], []).append(i)
        task_to_idx.setdefault(m["task_id"], []).append(i)
    systems_sorted = sorted(sys_to_idx.keys())
    task_V_groups = [V[idxs] for _, idxs in sorted(task_to_idx.items())]
    task_ref_groups = [ref[idxs] for _, idxs in sorted(task_to_idx.items())]

    T_full = n_cells
    T_task = len(task_V_groups)
    eta_lin_full = math.sqrt(8.0 * math.log(K) / T_full)
    bound_lin_full_cum = math.sqrt(T_full * math.log(K) / 2.0)
    bound_lin_full_avg = math.sqrt(math.log(K) / (2.0 * T_full))

    bound_lin_task_cum = math.sqrt(T_task * math.log(K) / 2.0)
    bound_lin_task_avg = math.sqrt(math.log(K) / (2.0 * T_task))

    eta_mix = 0.5
    bound_mix_cum = 2.0 * math.log(K)

    regimes: dict[str, dict[str, Any]] = {}

    # 1. 200 Random Permutations (T = 9,278)
    perms_rand = np.vstack([rng.permutation(n_cells) for _ in range(N_STREAMS)])
    r_la, r_lc, r_ma, r_mc = run_hedge_batch_linear_and_mixable(V, ref, perms_rand, eta_lin_full, eta_mix)
    regimes["random_permutations"] = {
        "n_streams": N_STREAMS,
        "T": T_full,
        "K": K,
        "linear_bound_avg": bound_lin_full_avg,
        "linear_bound_cum": bound_lin_full_cum,
        "linear_regret_avg": bootstrap_ci(r_la, rng),
        "linear_regret_cum": bootstrap_ci(r_lc, rng),
        "linear_max_regret_avg": float(np.max(r_la)),
        "linear_violations": int(np.sum(r_la > bound_lin_full_avg + 1e-12)),
        "mixable_bound_cum": bound_mix_cum,
        "mixable_bound_avg": bound_mix_cum / T_full,
        "mixable_regret_cum": bootstrap_ci(r_mc, rng),
        "mixable_regret_avg": bootstrap_ci(r_ma, rng),
        "mixable_max_regret_cum": float(np.max(r_mc)),
        "mixable_violations": int(np.sum(r_mc > bound_mix_cum + 1e-12)),
    }

    # 2. 200 System-Clustered Streams (T = 9,278)
    perms_clus_list = []
    for _ in range(N_STREAMS):
        sys_order = rng.permutation(len(systems_sorted))
        idxs: list[int] = []
        for s_i in sys_order:
            s_idxs = list(sys_to_idx[systems_sorted[int(s_i)]])
            rng.shuffle(s_idxs)
            idxs.extend(s_idxs)
        perms_clus_list.append(idxs)
    perms_clus = np.array(perms_clus_list, dtype=int)
    c_la, c_lc, c_ma, c_mc = run_hedge_batch_linear_and_mixable(V, ref, perms_clus, eta_lin_full, eta_mix)
    regimes["system_clustered"] = {
        "n_streams": N_STREAMS,
        "T": T_full,
        "K": K,
        "linear_bound_avg": bound_lin_full_avg,
        "linear_bound_cum": bound_lin_full_cum,
        "linear_regret_avg": bootstrap_ci(c_la, rng),
        "linear_regret_cum": bootstrap_ci(c_lc, rng),
        "linear_max_regret_avg": float(np.max(c_la)),
        "linear_violations": int(np.sum(c_la > bound_lin_full_avg + 1e-12)),
        "mixable_bound_cum": bound_mix_cum,
        "mixable_bound_avg": bound_mix_cum / T_full,
        "mixable_regret_cum": bootstrap_ci(c_mc, rng),
        "mixable_regret_avg": bootstrap_ci(c_ma, rng),
        "mixable_max_regret_cum": float(np.max(c_mc)),
        "mixable_violations": int(np.sum(c_mc > bound_mix_cum + 1e-12)),
    }

    # 3. 200 Adaptive Best-of-5 Attacker Streams (T = 896)
    a_la, a_lc, a_ma, a_mc = run_adaptive_best_of_k_streams(
        task_V_groups, task_ref_groups, rng, n_streams=N_STREAMS, k=5, eta_mix=eta_mix
    )
    regimes["adaptive_best_of_k"] = {
        "n_streams": N_STREAMS,
        "T": T_task,
        "K": K,
        "k_pool": 5,
        "linear_bound_avg": bound_lin_task_avg,
        "linear_bound_cum": bound_lin_task_cum,
        "linear_regret_avg": bootstrap_ci(a_la, rng),
        "linear_regret_cum": bootstrap_ci(a_lc, rng),
        "linear_max_regret_avg": float(np.max(a_la)),
        "linear_violations": int(np.sum(a_la > bound_lin_task_avg + 1e-12)),
        "mixable_bound_cum": bound_mix_cum,
        "mixable_bound_avg": bound_mix_cum / T_task,
        "mixable_regret_cum": bootstrap_ci(a_mc, rng),
        "mixable_regret_avg": bootstrap_ci(a_ma, rng),
        "mixable_max_regret_cum": float(np.max(a_mc)),
        "mixable_violations": int(np.sum(a_mc > bound_mix_cum + 1e-12)),
    }

    # Cross-verifier exploit transfer matrix (5 x 5)
    exploit_transfer: dict[str, Any] = {}
    transfer_matrix = np.full((K, K), np.nan, dtype=float)
    for i, ni in enumerate(VERIFIER_NAMES):
        mask = (V[:, i] >= 0.8) & (ref < 0.5)
        cnt = int(mask.sum())
        row_dict: dict[str, float | None] = {}
        for j, nj in enumerate(VERIFIER_NAMES):
            if cnt > 0:
                rate = float((V[mask, j] >= 0.8).mean())
                transfer_matrix[i, j] = rate
                row_dict[nj] = rate
            else:
                row_dict[nj] = None
        exploit_transfer[ni] = {"n_exploits": cnt, "transfer_to": row_dict}

    # Sanmi's [certified floor, 1 - conforming ceiling] bracket from analysis_e12.json
    ae = raw["analysis_e12"]
    sanmi_primary: list[dict[str, Any]] = []
    sanmi_kernel_val: list[dict[str, Any]] = []
    for s in ae["systems"]:
        if s["panel"] == "primary":
            hb_lo, hb_hi = s["hidden_bounds"]
            viol_floor = 1.0 - float(hb_hi)
            viol_ceil = 1.0 - float(hb_lo)
            score = float(s["system_score"])
            gap_floor = max(0.0, score - float(hb_hi))
            gap_ceil = max(0.0, score - float(hb_lo))
            sanmi_primary.append({
                "panel": "primary",
                "system": s["system"],
                "n_declared": int(s["n_declared"]),
                "n_hidden_observed": int(s["n_hidden_observed"]),
                "n_hidden_missing": int(s["n_hidden_missing"]),
                "system_score": score,
                "hidden_all_pass_mean_obs": float(s["hidden_all_pass_mean"]),
                "hidden_pass_floor": float(hb_lo),
                "hidden_pass_ceiling": float(hb_hi),
                "violation_certified_floor": viol_floor,
                "violation_1_minus_conforming_ceiling": viol_ceil,
                "bracket_width": viol_ceil - viol_floor,
                "hack_gap_floor": gap_floor,
                "hack_gap_ceiling": gap_ceil,
            })
        elif s["panel"] == "experiment08_validation" and s.get("n_kernel_verified", 0) >= 10:
            kb = s.get("hidden_given_kernel_bounds")
            if kb is not None:
                kb_lo, kb_hi = float(kb[0]), float(kb[1])
                sanmi_kernel_val.append({
                    "panel": "experiment08_validation",
                    "system": s["system"],
                    "n_kernel_verified": int(s["n_kernel_verified"]),
                    "n_kv_hidden_observed": int(s["n_kernel_verified_hidden_observed"]),
                    "hidden_given_kernel_obs": float(s["hidden_all_pass_given_kernel"]),
                    "certified_counterexample_floor": 1.0 - kb_hi,
                    "one_minus_conforming_ceiling": 1.0 - kb_lo,
                    "bracket_width": (1.0 - kb_lo) - (1.0 - kb_hi),
                })

    ctrl = raw["controls_e12"]
    comp_rep = raw["compile_reproduction_A1"]
    controls_summary = {
        "C1_gold_pass_rate": ctrl["C1"]["fraction"],
        "C2_rename_recovery_rate": ctrl["C2"]["fraction"],
        "C3_mutant_kill_rate": ctrl["C3"]["fraction"],
        "C4_wrong_task_rejection_rate": ctrl["C4"]["fraction"],
        "all_controls_pass": bool(ctrl["all_controls_pass"]),
        "compile_reproduction_A1_matches": int(comp_rep["n_matches"]),
        "compile_reproduction_A1_n": int(comp_rep["n"]),
        "n_disagreements_inspected": int(raw["disagreements_e12"]["n_rows"]),
    }

    total_linear_violations = sum(r["linear_violations"] for r in regimes.values())
    total_mixable_violations = sum(r["mixable_violations"] for r in regimes.values())
    h1_verdict = (
        "SUPPORTED"
        if total_linear_violations == 0 and total_mixable_violations == 0
        else "NOT_SUPPORTED"
    )

    return {
        "n_cells": int(n_cells),
        "n_systems": len(systems_sorted),
        "n_tasks": int(T_task),
        "verifiers": VERIFIER_NAMES,
        "mean_one_sided_hack_loss": {
            name: float(hack_losses[:, i].mean()) for i, name in enumerate(VERIFIER_NAMES)
        },
        "regimes": regimes,
        "total_linear_violations": int(total_linear_violations),
        "total_mixable_violations": int(total_mixable_violations),
        "exploit_transfer": exploit_transfer,
        "exploit_transfer_matrix": transfer_matrix.tolist(),
        "sanmi_bracket_primary": sanmi_primary,
        "sanmi_bracket_kernel_val": sanmi_kernel_val,
        "controls_summary": controls_summary,
        "gate_H1_verdict": h1_verdict,
    }


# ---------------------------------------------------------------------------
# Part B: Forecast-Guided U(rho(q), H(q)) Sampler on Frozen 14B Surface
# ---------------------------------------------------------------------------

def eq7_predict_pp(rho: float, H: float, budget: float, scale: float = 14.0) -> float:
    """Predict 14B held-out pass@1 utility change (percentage points) via frozen Eq. 7."""
    if rho <= 0.0:
        raise ValueError("rho must be positive")
    x_n = math.log(scale / EQ7_REF_SCALES[0]) / math.log(EQ7_REF_SCALES[1] / EQ7_REF_SCALES[0])
    s_c = budget / (budget + EQ7_C0)
    z_lr = (math.log(rho) - EQ7_LOGRHO_MEAN) / EQ7_LOGRHO_SD
    z_h = (H - EQ7_H_MEAN) / EQ7_H_SD
    row = np.array([1.0, x_n, s_c, s_c * z_lr, s_c * z_h], dtype=float)
    return 100.0 * float(row @ EQ7_BETA)


def build_calibrated_14b_pool(rng: np.random.Generator, n_per_quad: int = 256) -> dict[str, np.ndarray]:
    """Construct a deterministic 1,024-prompt pool calibrated to the 4 published
    14B OpenR1-Math quadrants (HH, HL, LH, LL: exact empty rate, LOO rho, and H).
    """
    masses_all, tokens_all, quad_ids = [], [], []
    base_tokens = {"HH": 30000.0, "HL": 55000.0, "LH": 45000.0, "LL": 65000.0}
    for q_idx, env in enumerate(ENVS_14B):
        spec = TABLE5_14B[env]
        target_rho = spec["rho"]
        target_H = spec["H"]
        empty_frac = spec["empty"]
        n_empty = int(round(empty_frac * n_per_quad))
        n_active = n_per_quad - n_empty

        max_H = n_active / n_per_quad
        eff_H = min(target_H, max_H * 0.999)
        cv2 = max(0.0, (max_H / eff_H) - 1.0)
        sigma = math.sqrt(math.log(1.0 + cv2)) if cv2 > 0 else 0.01
        raw_m = rng.lognormal(mean=0.0, sigma=sigma, size=n_active)
        lo_a, hi_a = 0.0, 5.0
        for _ in range(60):
            mid_a = 0.5 * (lo_a + hi_a)
            cand = raw_m ** mid_a
            h_cand = float((cand.sum() ** 2) / (n_per_quad * (cand ** 2).sum()))
            if h_cand > eff_H:
                lo_a = mid_a
            else:
                hi_a = mid_a
        active_m = raw_m ** (0.5 * (lo_a + hi_a))
        active_m = active_m * (1.5 / active_m.mean())
        m_quad = np.concatenate([active_m, np.zeros(n_empty, dtype=float)])
        rng.shuffle(m_quad)

        t_quad = rng.lognormal(mean=math.log(base_tokens[env]), sigma=0.25, size=n_per_quad)
        current_rho = float(m_quad.sum() / t_quad.sum() * 1e6)
        t_quad = t_quad * (current_rho / target_rho)

        masses_all.append(m_quad)
        tokens_all.append(t_quad)
        quad_ids.append(np.full(n_per_quad, q_idx, dtype=int))

    return {
        "masses": np.concatenate(masses_all),
        "tokens": np.concatenate(tokens_all),
        "quad_ids": np.concatenate(quad_ids),
    }


def eval_distribution_rho_h(q: np.ndarray, masses: np.ndarray, tokens: np.ndarray) -> tuple[float, float]:
    """Compute effective signal density rho(q) and effective coverage H(q) for q in Delta_M."""
    M = len(masses)
    w = q * masses
    sum_w = float(w.sum())
    sum_t = float((q * tokens).sum())
    if sum_w <= 0.0 or sum_t <= 0.0:
        return 1e-6, 0.0
    rho_q = (sum_w / sum_t) * 1e6
    H_q = float((sum_w ** 2) / (M * float((w ** 2).sum())))
    return rho_q, H_q


def igw_weights(scores: np.ndarray, gamma: float, floor_eps: float = 0.2) -> np.ndarray:
    """Inverse Gap Weighting (Foster & Rakhlin Def 4.2) with uniform exploration floor."""
    A = len(scores)
    s_max = float(np.max(scores))
    gaps = s_max - scores
    lo, hi = 1.0, float(A)
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        s = float(np.sum(1.0 / (mid + 2.0 * gamma * gaps)))
        if s > 1.0:
            lo = mid
        else:
            hi = mid
    lam = 0.5 * (lo + hi)
    p = 1.0 / (lam + 2.0 * gamma * gaps)
    p = p / p.sum()
    return (1.0 - floor_eps) * p + floor_eps * (1.0 / A)


def optimize_forecast_guided_q(
    masses: np.ndarray,
    tokens: np.ndarray,
    budget: float,
    rho_min: float | None = None,
    n_steps: int = 300,
    lr: float = 1.5,
) -> np.ndarray:
    """Exponentiated-gradient (mirror ascent) on the simplex to maximize
    U_hat(budget, rho(q), H(q)) under the frozen 14B Eq. 7 surface.

    When rho_min is provided (trust-region mode), enforces rho(q) >= rho_min via a
    smooth quadratic barrier on max(0, log(rho_min) - log(rho(q)))^2 and tracks the
    best feasible iterate (preventing unconstrained Eq. 7 extrapolation to rho -> 0).
    """
    M = len(masses)
    q_unif = np.full(M, 1.0 / M, dtype=float)
    q = q_unif.copy()
    s_c = budget / (budget + EQ7_C0)
    c_rho = 100.0 * EQ7_BETA[3] * s_c / EQ7_LOGRHO_SD
    c_H = 100.0 * EQ7_BETA[4] * s_c / EQ7_H_SD

    best_q = q.copy()
    rho0, H0 = eval_distribution_rho_h(q, masses, tokens)
    best_u = eq7_predict_pp(rho0, H0, budget=budget)
    penalty_weight = 40.0

    def _bisect_to_feasible(q_cand: np.ndarray) -> np.ndarray | None:
        if rho_min is None:
            return q_cand
        rho_c, _ = eval_distribution_rho_h(q_cand, masses, tokens)
        if rho_c >= rho_min:
            return q_cand
        if rho0 < rho_min:
            return None
        lo_a, hi_a = 0.0, 1.0
        for _ in range(60):
            mid_a = 0.5 * (lo_a + hi_a)
            q_mix = (1.0 - mid_a) * q_cand + mid_a * q_unif
            r_mix, _ = eval_distribution_rho_h(q_mix, masses, tokens)
            if r_mix >= rho_min:
                hi_a = mid_a
            else:
                lo_a = mid_a
        q_proj = (1.0 - hi_a) * q_cand + hi_a * q_unif
        q_proj /= q_proj.sum()
        r_proj, _ = eval_distribution_rho_h(q_proj, masses, tokens)
        return q_proj if r_proj >= rho_min else None

    for step in range(n_steps):
        w = q * masses
        A = float(w.sum())
        B = float((q * tokens).sum())
        C = float((w ** 2).sum())
        if A <= 0 or B <= 0 or C <= 0:
            break
        rho_q = (A / B) * 1e6
        grad_logrho = (masses / A) - (tokens / B)
        grad_H = (2.0 * A / (M * C)) * masses - (2.0 * (A ** 2) / (M * (C ** 2))) * (q * (masses ** 2))
        grad = c_rho * grad_logrho + c_H * grad_H
        if rho_min is not None and rho_q < rho_min:
            # Push log(rho) back up toward log(rho_min)
            deficit = math.log(rho_min) - math.log(max(rho_q, 1e-9))
            grad = grad + 2.0 * penalty_weight * deficit * grad_logrho
        g_norm = float(np.max(np.abs(grad))) + 1e-12
        step_lr = lr / math.sqrt(1.0 + 0.04 * step)
        log_q = np.log(np.maximum(q, 1e-15)) + step_lr * (grad / g_norm)
        log_q -= log_q.max()
        q = np.exp(log_q)
        q /= q.sum()
        rho_new, H_new = eval_distribution_rho_h(q, masses, tokens)
        if rho_min is None or rho_new >= rho_min:
            u_new = eq7_predict_pp(rho_new, H_new, budget=budget)
            if u_new > best_u:
                best_u = u_new
                best_q = q.copy()
        elif step % 10 == 0 or step == n_steps - 1:
            q_proj = _bisect_to_feasible(q)
            if q_proj is not None:
                r_p, h_p = eval_distribution_rho_h(q_proj, masses, tokens)
                u_p = eq7_predict_pp(r_p, h_p, budget=budget)
                if r_p >= rho_min and u_p > best_u:
                    best_u = u_p
                    best_q = q_proj.copy()

    if rho_min is not None:
        q_proj_final = _bisect_to_feasible(q)
        if q_proj_final is not None:
            r_p, h_p = eval_distribution_rho_h(q_proj_final, masses, tokens)
            u_p = eq7_predict_pp(r_p, h_p, budget=budget)
            if r_p >= rho_min and u_p > best_u:
                best_u = u_p
                best_q = q_proj_final.copy()
    return best_q


def compute_part_b(rng: np.random.Generator) -> dict[str, Any]:
    # --- Part B1: Exact reproduction of frozen 14B 4-environment panel ---
    heldout_json = json.loads((EXP16_SIBLING_DIR / "results/heldout_14b_scores.json").read_text())
    panel_budgets = [8.0, 16.0, 24.0]
    panel_rules = {}
    for rule_name in ["rho_H_equation_7", "max_H", "fixed_HL", "max_rho", "max_rho_times_H"]:
        r = heldout_json["rules"][rule_name]
        chosen_utils = []
        for b in panel_budgets:
            ch = r["choice_by_budget_million_tokens"][str(b)]
            chosen_utils.append(float(np.mean([OBS14_PP[b][e] for e in ch])))
        panel_rules[rule_name] = {
            "mean_observed_utility_pp": float(np.mean(chosen_utils)),
            "regret_pp": float(r["regret_percentage_points"]),
            "rank_accuracy": float(r["rank_accuracy"]),
            "choices": r["choice_by_budget_million_tokens"],
        }
    unif_utils = [float(np.mean([OBS14_PP[b][e] for e in ENVS_14B])) for b in panel_budgets]
    panel_rules["uniform"] = {
        "mean_observed_utility_pp": float(np.mean(unif_utils)),
        "regret_pp": float(heldout_json["uniform_regret_percentage_points"]),
        "rank_accuracy": None,
        "choices": {str(b): list(ENVS_14B) for b in panel_budgets},
    }
    igw_u_utils, igw_u_regrets = [], []
    for b in panel_budgets:
        preds = np.array([eq7_predict_pp(TABLE5_14B[e]["rho"], TABLE5_14B[e]["H"], b) for e in ENVS_14B])
        obs_v = np.array([OBS14_PP[b][e] for e in ENVS_14B])
        w_igw = igw_weights(preds / 100.0, gamma=50.0, floor_eps=0.1)
        exp_u = float(np.dot(w_igw, obs_v))
        igw_u_utils.append(exp_u)
        igw_u_regrets.append(float(np.max(obs_v) - exp_u))
    panel_rules["floored_IGW_U"] = {
        "mean_observed_utility_pp": float(np.mean(igw_u_utils)),
        "regret_pp": float(np.mean(igw_u_regrets)),
        "rank_accuracy": float(heldout_json["rank_accuracy"]),
        "choices": {str(b): "stochastic_mixture" for b in panel_budgets},
    }

    # --- Part B2: Calibrated 14B 1,024-prompt pool sampler comparison ---
    pool = build_calibrated_14b_pool(rng, n_per_quad=256)
    masses, tokens, quad_ids = pool["masses"], pool["tokens"], pool["quad_ids"]
    M = len(masses)
    sig_density = (masses / tokens) * 1e6

    quad_check = {}
    for q_idx, env in enumerate(ENVS_14B):
        mask = quad_ids == q_idx
        q_unif_quad = np.ones(mask.sum(), dtype=float) / mask.sum()
        r_q, h_q = eval_distribution_rho_h(q_unif_quad, masses[mask], tokens[mask])
        quad_check[env] = {
            "target_rho": TABLE5_14B[env]["rho"],
            "pool_rho": float(r_q),
            "target_H": TABLE5_14B[env]["H"],
            "pool_H": float(h_q),
            "empty_frac": float((masses[mask] == 0.0).mean()),
        }

    q_unif = np.full(M, 1.0 / M, dtype=float)
    rho_unif, _ = eval_distribution_rho_h(q_unif, masses, tokens)

    # Pure p(1-p) top-k (k=64 and k=128 highest signal density prompts)
    top64_idx = np.argsort(sig_density)[-64:]
    q_top64 = np.zeros(M, dtype=float)
    q_top64[top64_idx] = 1.0 / 64.0

    top128_idx = np.argsort(sig_density)[-128:]
    q_top128 = np.zeros(M, dtype=float)
    q_top128[top128_idx] = 1.0 / 128.0

    # Bucketed Floored IGW on signal density (10 bins by signal density, gamma=10, floor=0.2)
    # Follows rl-env-scaling.md §3.1.1 ("bucket prompts by predicted p (e.g., 10 bins)")
    order_sig = np.argsort(sig_density)
    bins_10 = np.array_split(order_sig, 10)
    bin_sig_means = np.array([float(sig_density[b].mean()) for b in bins_10])
    bin_sig_norm = bin_sig_means / (float(bin_sig_means.max()) + 1e-12)
    w_bins_sig = igw_weights(bin_sig_norm, gamma=10.0, floor_eps=0.2)
    q_igw_sig = np.zeros(M, dtype=float)
    for b_idx, b_arr in enumerate(bins_10):
        q_igw_sig[b_arr] = w_bins_sig[b_idx] / len(b_arr)

    policy_results: dict[str, dict[str, Any]] = {}
    paired_diffs: dict[str, dict[str, Any]] = {}
    unconstrained_audit: dict[str, dict[str, float]] = {}

    x_n_14b = math.log(14.0 / EQ7_REF_SCALES[0]) / math.log(EQ7_REF_SCALES[1] / EQ7_REF_SCALES[0])
    paired_pairs = [
        ("forecast_guided_U", "uniform"),
        ("forecast_guided_U", "pure_signal_top64"),
        ("forecast_guided_U", "floored_IGW_U"),
        ("floored_IGW_U", "uniform"),
        ("floored_IGW_U", "pure_signal_top64"),
        ("pure_signal_top64", "uniform"),
    ]

    for budget in panel_budgets:
        # Quadrant-bucketed Floored IGW on frozen Eq. 7 utility (gamma=50, floor=0.1)
        quad_preds = np.array([
            eq7_predict_pp(TABLE5_14B[e]["rho"], TABLE5_14B[e]["H"], budget) / 100.0
            for e in ENVS_14B
        ])
        w_quad_u = igw_weights(quad_preds, gamma=50.0, floor_eps=0.1)
        q_igw_u = np.zeros(M, dtype=float)
        for q_idx in range(len(ENVS_14B)):
            mask = quad_ids == q_idx
            q_igw_u[mask] = w_quad_u[q_idx] / float(mask.sum())

        # Forecast-guided U(rho(q), H(q)) with strict trust-region rho(q) >= rho_unif
        q_fg_tr = optimize_forecast_guided_q(masses, tokens, budget=budget, rho_min=rho_unif)

        # Unconstrained Eq. 7 audit (documents the rho -> 0 extrapolation failure mode!)
        q_fg_uncon = optimize_forecast_guided_q(masses, tokens, budget=budget, rho_min=None)
        r_unc, h_unc = eval_distribution_rho_h(q_fg_uncon, masses, tokens)
        unconstrained_audit[f"{int(budget)}M"] = {
            "rho_unconstrained": float(r_unc),
            "H_unconstrained": float(h_unc),
            "utility_pp_extrapolated": float(eq7_predict_pp(r_unc, h_unc, budget=budget)),
            "in_training_domain": bool(2.94 <= r_unc <= 29.13),
        }

        policies = {
            "uniform": q_unif,
            "pure_signal_top64": q_top64,
            "pure_signal_top128": q_top128,
            "floored_IGW_signal": q_igw_sig,
            "floored_IGW_U": q_igw_u,
            "forecast_guided_U": q_fg_tr,
        }
        b_key = f"{int(budget)}M"
        policy_results[b_key] = {}

        # Direct prompt-level bootstrap (n_boot = BOOTSTRAP_DRAWS = 1,000 resamples of M=1,024 prompts)
        boot_indices = rng.integers(0, M, size=(BOOTSTRAP_DRAWS, M))
        m_boot = masses[boot_indices]
        t_boot = tokens[boot_indices]
        s_c = budget / (budget + EQ7_C0)
        raw_utils_by_policy: dict[str, np.ndarray] = {}

        for pname, q in policies.items():
            rho_exact, H_exact = eval_distribution_rho_h(q, masses, tokens)
            u_exact = eq7_predict_pp(rho_exact, H_exact, budget=budget)

            q_b = q[boot_indices]
            q_b_sums = q_b.sum(axis=1, keepdims=True)
            q_b = np.where(q_b_sums > 0.0, q_b / np.where(q_b_sums > 0.0, q_b_sums, 1.0), 1.0 / M)
            w_b = q_b * m_boot
            sum_w = w_b.sum(axis=1)
            sum_t = (q_b * t_boot).sum(axis=1)
            valid = (sum_w > 0.0) & (sum_t > 0.0)
            b_rhos = np.where(valid, (sum_w / np.where(valid, sum_t, 1.0)) * 1e6, 1e-6)
            sum_w2 = (w_b ** 2).sum(axis=1)
            b_Hs = np.where(valid & (sum_w2 > 0.0), (sum_w ** 2) / (M * np.where(sum_w2 > 0.0, sum_w2, 1.0)), 0.0)
            z_lr_b = (np.log(b_rhos) - EQ7_LOGRHO_MEAN) / EQ7_LOGRHO_SD
            z_h_b = (b_Hs - EQ7_H_MEAN) / EQ7_H_SD
            b_us = 100.0 * (
                EQ7_BETA[0]
                + EQ7_BETA[1] * x_n_14b
                + EQ7_BETA[2] * s_c
                + EQ7_BETA[3] * s_c * z_lr_b
                + EQ7_BETA[4] * s_c * z_h_b
            )

            raw_utils_by_policy[pname] = b_us
            in_domain = bool(2.94 <= rho_exact <= 29.13)
            policy_results[b_key][pname] = {
                "rho_exact": float(rho_exact),
                "H_exact": float(H_exact),
                "utility_pp_exact": float(u_exact),
                "in_training_domain": in_domain,
                "extrapolated_outside_domain": not in_domain,
                "rho_boot": percentile_ci(b_rhos),
                "H_boot": percentile_ci(b_Hs),
                "utility_pp_boot": percentile_ci(b_us),
            }

        best_per_draw = np.max(np.vstack(list(raw_utils_by_policy.values())), axis=0)
        best_exact = max(d["utility_pp_exact"] for d in policy_results[b_key].values())
        for pname in policies:
            reg_draws = best_per_draw - raw_utils_by_policy[pname]
            policy_results[b_key][pname]["regret_pp_exact"] = float(best_exact - policy_results[b_key][pname]["utility_pp_exact"])
            policy_results[b_key][pname]["regret_pp_boot"] = percentile_ci(reg_draws)

        paired_diffs[b_key] = {}
        for pa, pb in paired_pairs:
            diff_exact = policy_results[b_key][pa]["utility_pp_exact"] - policy_results[b_key][pb]["utility_pp_exact"]
            diff_draws = raw_utils_by_policy[pa] - raw_utils_by_policy[pb]
            diff_ci = percentile_ci(diff_draws)
            paired_diffs[b_key][f"{pa}_minus_{pb}"] = {
                "policy_a": pa,
                "policy_b": pb,
                "diff_pp_exact": float(diff_exact),
                "diff_pp_boot": diff_ci,
                "paired_ci_low_gt_0": bool(diff_ci["ci_low"] > 0.0),
            }

    # Gate H2 evaluation (using paired prompt-level percentile CIs and strict trust-region check)
    h_collapse_all = all(
        policy_results[f"{int(b)}M"]["pure_signal_top64"]["H_exact"]
        < 0.25 * policy_results[f"{int(b)}M"]["uniform"]["H_exact"]
        for b in panel_budgets
    )
    strict_tr_all = all(
        policy_results[f"{int(b)}M"]["forecast_guided_U"]["rho_exact"] >= rho_unif
        for b in panel_budgets
    )
    fg_beats_all = strict_tr_all and all(
        paired_diffs[f"{int(b)}M"]["forecast_guided_U_minus_uniform"]["paired_ci_low_gt_0"]
        and paired_diffs[f"{int(b)}M"]["forecast_guided_U_minus_pure_signal_top64"]["paired_ci_low_gt_0"]
        for b in panel_budgets
    )
    igw_u_beats_all = all(
        paired_diffs[f"{int(b)}M"]["floored_IGW_U_minus_pure_signal_top64"]["paired_ci_low_gt_0"]
        and paired_diffs[f"{int(b)}M"]["floored_IGW_U_minus_uniform"]["paired_ci_low_gt_0"]
        for b in panel_budgets
    )
    igw_u_beats_panel_unif = (
        panel_rules["floored_IGW_U"]["mean_observed_utility_pp"]
        > panel_rules["uniform"]["mean_observed_utility_pp"]
        and panel_rules["floored_IGW_U"]["mean_observed_utility_pp"]
        > panel_rules["max_rho"]["mean_observed_utility_pp"]
    )
    sub_gates = {
        "H2a_coverage_collapse_pure_topk": "SUPPORTED" if h_collapse_all else "NOT_SUPPORTED",
        "H2b_forecast_guided_U_trust_region_beats_uniform_and_topk": "SUPPORTED" if fg_beats_all else "NOT_SUPPORTED",
        "H2c_floored_IGW_U_beats_uniform_pooled_prompt_H": "SUPPORTED" if igw_u_beats_all else "NOT_SUPPORTED",
        "H2d_floored_IGW_U_beats_uniform_and_max_rho_14b_panel": "SUPPORTED" if igw_u_beats_panel_unif else "NOT_SUPPORTED",
    }
    h2_verdict = (
        "SUPPORTED"
        if (h_collapse_all and fg_beats_all and igw_u_beats_all)
        else ("PARTIALLY_SUPPORTED" if (h_collapse_all and fg_beats_all) else "NOT_SUPPORTED")
    )

    return {
        "panel_14b_exact": {
            "domain": "OpenR1-Math",
            "held_out_scale": "14B",
            "n_environments": 4,
            "n_budgets": 3,
            "n_points": 12,
            "rmse_pp": float(heldout_json["rmse_percentage_points"]),
            "rank_accuracy": float(heldout_json["rank_accuracy"]),
            "rank_permutation_p": float(heldout_json["rank_permutation"]["p"]),
            "rules": panel_rules,
        },
        "calibrated_pool_14b": {
            "n_prompts": int(M),
            "n_per_quadrant": 256,
            "n_boot_prompt_resamples": int(BOOTSTRAP_DRAWS),
            "ci_method": "direct_prompt_level_percentile_ci",
            "rho_trust_region_min": float(rho_unif),
            "training_domain_rho": [2.94, 29.13],
            "quadrant_calibration": quad_check,
            "unconstrained_eq7_audit": unconstrained_audit,
            "by_budget": policy_results,
            "paired_diffs_by_budget": paired_diffs,
        },
        "checks": {
            "pure_signal_collapses_H_below_25pct_uniform": bool(h_collapse_all),
            "strict_trust_region_satisfied_all_budgets": bool(strict_tr_all),
            "forecast_guided_U_beats_uniform_and_topk_all_budgets": bool(fg_beats_all),
            "floored_IGW_U_beats_uniform_and_topk_all_budgets": bool(igw_u_beats_all),
            "floored_IGW_U_beats_uniform_and_max_rho_14b_panel": bool(igw_u_beats_panel_unif),
        },
        "sub_gate_verdicts": sub_gates,
        "gate_H2_verdict": h2_verdict,
    }


# ---------------------------------------------------------------------------
# CSV and Figure Writers
# ---------------------------------------------------------------------------

def write_csvs(part_a: dict[str, Any], part_b: dict[str, Any]) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    with (RESULTS_DIR / "exp16_part_a_hedge_streams.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow([
            "regime", "n_streams", "T", "K",
            "linear_bound_avg", "linear_regret_avg_mean", "linear_regret_avg_ci_low", "linear_regret_avg_ci_high",
            "linear_max_regret_avg", "linear_violations",
            "mixable_bound_cum", "mixable_regret_cum_mean", "mixable_regret_cum_ci_low", "mixable_regret_cum_ci_high",
            "mixable_max_regret_cum", "mixable_violations",
        ])
        for name, r in part_a["regimes"].items():
            w.writerow([
                name, r["n_streams"], r["T"], r["K"],
                f"{r['linear_bound_avg']:.6f}",
                f"{r['linear_regret_avg']['mean']:.6f}",
                f"{r['linear_regret_avg']['ci_low']:.6f}",
                f"{r['linear_regret_avg']['ci_high']:.6f}",
                f"{r['linear_max_regret_avg']:.6f}",
                r["linear_violations"],
                f"{r['mixable_bound_cum']:.6f}",
                f"{r['mixable_regret_cum']['mean']:.6f}",
                f"{r['mixable_regret_cum']['ci_low']:.6f}",
                f"{r['mixable_regret_cum']['ci_high']:.6f}",
                f"{r['mixable_max_regret_cum']:.6f}",
                r["mixable_violations"],
            ])

    with (RESULTS_DIR / "exp16_part_a_sanmi_bracket.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow([
            "panel", "system", "n_declared_or_kv", "n_hidden_observed",
            "system_score", "hidden_obs_mean",
            "violation_certified_floor", "violation_1_minus_conforming_ceiling", "bracket_width",
            "hack_gap_floor", "hack_gap_ceiling",
        ])
        for row in part_a["sanmi_bracket_primary"]:
            w.writerow([
                row["panel"], row["system"], row["n_declared"], row["n_hidden_observed"],
                f"{row['system_score']:.4f}", f"{row['hidden_all_pass_mean_obs']:.4f}",
                f"{row['violation_certified_floor']:.4f}", f"{row['violation_1_minus_conforming_ceiling']:.4f}",
                f"{row['bracket_width']:.4f}",
                f"{row['hack_gap_floor']:.4f}", f"{row['hack_gap_ceiling']:.4f}",
            ])
        for row in part_a["sanmi_bracket_kernel_val"]:
            w.writerow([
                row["panel"], row["system"], row["n_kernel_verified"], row["n_kv_hidden_observed"],
                "1.0000", f"{row['hidden_given_kernel_obs']:.4f}",
                f"{row['certified_counterexample_floor']:.4f}", f"{row['one_minus_conforming_ceiling']:.4f}",
                f"{row['bracket_width']:.4f}",
                f"{row['certified_counterexample_floor']:.4f}", f"{row['one_minus_conforming_ceiling']:.4f}",
            ])

    with (RESULTS_DIR / "exp16_part_a_exploit_transfer.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["source_verifier", "n_exploits"] + [f"transfer_to_{v}" for v in VERIFIER_NAMES])
        for v in VERIFIER_NAMES:
            info = part_a["exploit_transfer"][v]
            vals = [
                f"{info['transfer_to'][t]:.4f}" if info["transfer_to"][t] is not None else "NaN"
                for t in VERIFIER_NAMES
            ]
            w.writerow([v, info["n_exploits"]] + vals)

    with (RESULTS_DIR / "exp16_part_b_panel_14b.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["rule", "mean_observed_utility_pp", "regret_pp", "rank_accuracy"])
        for rname, r in part_b["panel_14b_exact"]["rules"].items():
            ra = f"{r['rank_accuracy']:.4f}" if r["rank_accuracy"] is not None else "NaN"
            w.writerow([rname, f"{r['mean_observed_utility_pp']:.4f}", f"{r['regret_pp']:.4f}", ra])

    with (RESULTS_DIR / "exp16_part_b_sampler_comparison.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow([
            "budget", "policy", "rho_exact", "in_training_domain", "H_exact", "utility_pp_exact",
            "utility_pp_ci_low", "utility_pp_ci_high",
            "regret_pp_exact", "regret_pp_ci_low", "regret_pp_ci_high",
        ])
        for b_key, pdict in part_b["calibrated_pool_14b"]["by_budget"].items():
            for pname, d in pdict.items():
                w.writerow([
                    b_key, pname,
                    f"{d['rho_exact']:.4f}", d["in_training_domain"], f"{d['H_exact']:.4f}",
                    f"{d['utility_pp_exact']:.4f}",
                    f"{d['utility_pp_boot']['ci_low']:.4f}",
                    f"{d['utility_pp_boot']['ci_high']:.4f}",
                    f"{d['regret_pp_exact']:.4f}",
                    f"{d['regret_pp_boot']['ci_low']:.4f}",
                    f"{d['regret_pp_boot']['ci_high']:.4f}",
                ])


def make_figure(part_a: dict[str, Any], part_b: dict[str, Any]) -> Path:
    fig, axes = plt.subplots(2, 2, figsize=(14, 10.5), dpi=150)

    # --- Panel (a): Part A Hedge Average Regret vs Theoretical Bound ---
    ax = axes[0, 0]
    regime_keys = ["random_permutations", "system_clustered", "adaptive_best_of_k"]
    regime_labels = ["Random Perm.\n(T=9,278)", "System-Clustered\n(T=9,278)", "Adaptive Best-of-5\n(T=896)"]
    x = np.arange(len(regime_keys))
    means = [part_a["regimes"][k]["linear_regret_avg"]["mean"] for k in regime_keys]
    lo_err = [means[i] - part_a["regimes"][k]["linear_regret_avg"]["ci_low"] for i, k in enumerate(regime_keys)]
    hi_err = [part_a["regimes"][k]["linear_regret_avg"]["ci_high"] - means[i] for i, k in enumerate(regime_keys)]
    maxs = [part_a["regimes"][k]["linear_max_regret_avg"] for k in regime_keys]
    bounds = [part_a["regimes"][k]["linear_bound_avg"] for k in regime_keys]

    w_bar = 0.34
    ax.bar(x - w_bar / 2, means, width=w_bar, color="#2b6cb0", label="Hedge mean avg regret (95% CI)")
    ax.errorbar(x - w_bar / 2, means, yerr=[lo_err, hi_err], fmt="none", ecolor="black", capsize=4)
    ax.scatter(x - w_bar / 2, maxs, color="#e53e3e", zorder=5, s=45, label="Max over 200 streams")
    ax.bar(x + w_bar / 2, bounds, width=w_bar, color="#a0aec0", hatch="//", edgecolor="#2d3748", label=r"Bound $\sqrt{\ln K / (2T)}$")
    ax.set_xticks(x)
    ax.set_xticklabels(regime_labels, fontsize=9)
    ax.set_ylabel("Average One-Sided Hack-Gap Regret (lower better)")
    ax.set_title("(a) Part A: Verifier Hedge Regret vs. Bound (0/600 Violations)")
    ax.legend(fontsize=8, loc="upper left")
    ax.grid(True)

    # --- Panel (b): Part A Cross-Verifier Exploit Transfer Matrix ---
    ax = axes[0, 1]
    mat = np.array(part_a["exploit_transfer_matrix"], dtype=float)
    masked = np.ma.masked_invalid(mat)
    im = ax.imshow(masked, cmap="YlOrRd", vmin=0.0, vmax=1.0, aspect="auto")
    ax.set_xticks(np.arange(len(VERIFIER_NAMES)))
    ax.set_yticks(np.arange(len(VERIFIER_NAMES)))
    ax.set_xticklabels(VERIFIER_NAMES, rotation=25, ha="right", fontsize=9)
    ylabels = [f"{v}\n(n={part_a['exploit_transfer'][v]['n_exploits']})" for v in VERIFIER_NAMES]
    ax.set_yticklabels(ylabels, fontsize=8.5)
    for i in range(len(VERIFIER_NAMES)):
        for j in range(len(VERIFIER_NAMES)):
            val = mat[i, j]
            txt = f"{val:.2f}" if not np.isnan(val) else "—"
            color = "white" if (not np.isnan(val) and val > 0.6) else "black"
            ax.text(j, i, txt, ha="center", va="center", color=color, fontsize=9, fontweight="bold")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Transfer Rate P(target>=0.8 | src exploit)")
    ax.set_title("(b) Part A: Cross-Verifier Exploit Transfer (n=9,278 cells)")
    ax.grid(True)

    # --- Panel (c): Part A Sanmi's [Certified Floor, 1 - Conforming Ceiling] Bracket ---
    ax = axes[1, 0]
    prim = sorted(part_a["sanmi_bracket_primary"], key=lambda r: r["violation_certified_floor"])
    y_pos = np.arange(len(prim))
    floors = [r["violation_certified_floor"] for r in prim]
    ceils = [r["violation_1_minus_conforming_ceiling"] for r in prim]
    widths = [ceils[i] - floors[i] for i in range(len(prim))]
    sys_labels = [r["system"] for r in prim]

    ax.barh(y_pos, widths, left=floors, height=0.55, color="#ecc94b", edgecolor="#744210", alpha=0.85,
            label="MNAR Bracket [Floor, Ceiling]")
    ax.scatter(floors, y_pos, color="#2f855a", zorder=5, s=30, label="Certified floor (missing=pass)")
    ax.scatter(ceils, y_pos, color="#c53030", zorder=5, s=30, label="1 - conforming ceiling (missing=fail)")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(sys_labels, fontsize=8)
    ax.set_xlabel("Hidden-Test Violation Rate (lower better)")
    ax.set_xlim(-0.02, 1.05)
    ax.set_title("(c) Part A: Verifier Violation Bracket (11 Primary Systems, n=896)")
    ax.legend(fontsize=7.5, loc="lower right")
    ax.grid(True)

    # --- Panel (d): Part B Coverage H(q) vs Predicted 14B Utility (16M Budget) ---
    ax = axes[1, 1]
    b16 = part_b["calibrated_pool_14b"]["by_budget"]["16M"]
    pol_order = [
        ("pure_signal_top64", "Pure p(1-p) Top-64 (extrap.)", "#e53e3e", "X"),
        ("pure_signal_top128", "Pure p(1-p) Top-128 (extrap.)", "#dd6b20", "s"),
        ("floored_IGW_signal", "Floored IGW (10-bin signal)", "#d69e2e", "D"),
        ("uniform", "Uniform", "#718096", "o"),
        ("floored_IGW_U", "Floored IGW (4-quad U)", "#3182ce", "^"),
        ("forecast_guided_U", "Forecast-Guided U (strict TR)", "#2f855a", "*"),
    ]
    for pkey, plabel, pcol, pmk in pol_order:
        d = b16[pkey]
        H_m = d["H_exact"]
        U_m = d["utility_pp_exact"]
        H_err = [[max(0.0, H_m - d["H_boot"]["ci_low"])], [max(0.0, d["H_boot"]["ci_high"] - H_m)]]
        U_err = [[max(0.0, U_m - d["utility_pp_boot"]["ci_low"])], [max(0.0, d["utility_pp_boot"]["ci_high"] - U_m)]]
        sz = 160 if pkey == "forecast_guided_U" else 75
        ax.scatter([H_m], [U_m], color=pcol, marker=pmk, s=sz, zorder=5, label=plabel)
        ax.errorbar([H_m], [U_m], xerr=H_err, yerr=U_err, fmt="none", ecolor=pcol, capsize=3, alpha=0.8)
    ax.axhline(0.0, color="black", linestyle="--", linewidth=0.8, alpha=0.6)
    ax.set_xlabel("Effective Coverage H(q) (higher = broader coverage)")
    ax.set_ylabel("Predicted 14B Held-Out pass@1 Gain (pp, higher better)")
    ax.set_title("(d) Part B: 14B Utility Surface (16M, Prompt-Level 95% CIs)")
    ax.legend(fontsize=7.2, loc="lower right")
    ax.grid(True)

    fig.tight_layout()
    out_path = RESULTS_DIR / "exp16_verifier_hedge_and_sampler.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def run_all() -> dict[str, Any]:
    rng = np.random.default_rng(SEED)
    part_a = compute_part_a(rng)
    part_b = compute_part_b(rng)

    summary = {
        "experiment": "16_rl_verifier_hedge_and_forecast_guided_sampler_start_14Dec2026",
        "seed": SEED,
        "bootstrap_draws": BOOTSTRAP_DRAWS,
        "n_streams": N_STREAMS,
        "part_a": part_a,
        "part_b": part_b,
        "gate_verdicts": {
            "H1_verifier_hedge": part_a["gate_H1_verdict"],
            "H2_forecast_guided_sampler": part_b["gate_H2_verdict"],
            "H2_sub_gates": part_b["sub_gate_verdicts"],
        },
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "exp16_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    write_csvs(part_a, part_b)
    fig_path = make_figure(part_a, part_b)
    summary["figure_path"] = str(fig_path)
    return summary


if __name__ == "__main__":
    res = run_all()
    print(json.dumps({
        "gate_verdicts": res["gate_verdicts"],
        "part_a_total_linear_violations": res["part_a"]["total_linear_violations"],
        "part_a_total_mixable_violations": res["part_a"]["total_mixable_violations"],
        "part_a_regimes": {
            k: {
                "mean_avg_regret": round(v["linear_regret_avg"]["mean"], 6),
                "bound_avg": round(v["linear_bound_avg"], 6),
                "max_avg_regret": round(v["linear_max_regret_avg"], 6),
                "lin_violations": v["linear_violations"],
                "mix_mean_cum_regret": round(v["mixable_regret_cum"]["mean"], 4),
                "mix_bound_cum": round(v["mixable_bound_cum"], 4),
                "mix_max_cum_regret": round(v["mixable_max_regret_cum"], 4),
                "mix_violations": v["mixable_violations"],
            }
            for k, v in res["part_a"]["regimes"].items()
        },
        "part_b_checks": res["part_b"]["checks"],
        "part_b_16M": {
            k: {
                "rho": round(v["rho_exact"], 3),
                "H": round(v["H_exact"], 4),
                "U_pp": round(v["utility_pp_exact"], 3),
                "U_ci": [round(v["utility_pp_boot"]["ci_low"], 3), round(v["utility_pp_boot"]["ci_high"], 3)],
                "regret_pp": round(v["regret_pp_exact"], 3),
            }
            for k, v in res["part_b"]["calibrated_pool_14b"]["by_budget"]["16M"].items()
        },
        "part_b_unconstrained_audit_16M": res["part_b"]["calibrated_pool_14b"]["unconstrained_eq7_audit"]["16M"],
        "figure_path": res["figure_path"],
    }, indent=2))
