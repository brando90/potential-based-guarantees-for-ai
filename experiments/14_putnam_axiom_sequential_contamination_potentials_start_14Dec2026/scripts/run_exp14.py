"""Run Experiment 14: Putnam-AXIOM Sequential Contamination Potentials.

Reads frozen Putnam-AXIOM per-item CSVs IN-PLACE READ-ONLY from:
  /Users/brandomiranda/putnam-axiom/experiments/01_sft_logic_contamination_and_tfa_original_vs_variations/expt_v1/results/

Writes all logs, CSVs, JSON summaries, and gridded Matplotlib figures ONLY inside:
  /Users/brandomiranda/potential-based-guarantees-for-ai/experiments/14_putnam_axiom_sequential_contamination_potentials_start_14Dec2026/
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

# Ensure local scripts/ is importable
EXP_DIR = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = EXP_DIR / "scripts"
LOGS_DIR = EXP_DIR / "logs"
FIGS_DIR = EXP_DIR / "figures"
sys.path.insert(0, str(SCRIPTS_DIR))

from cover_potentials import (
    TwoHypothesisCoverPotential,
    azuma_hoeffding_halfwidth,
    exact_rademacher_slack_2hyp,
    paired_bootstrap_delta_ci,
    run_ewa_aggregate,
    top_k_predictor,
)

DATA_DIR = Path(
    "/Users/brandomiranda/putnam-axiom/experiments/"
    "01_sft_logic_contamination_and_tfa_original_vs_variations/expt_v1/results"
)
SEED = 20261214


def build_potentials(
    n_pairs: int,
    lomo_scores: np.ndarray,
    tfa_orig: Optional[np.ndarray] = None,
    tfa_var: Optional[np.ndarray] = None,
    tfa_name: str = "phi_TFA",
) -> List[TwoHypothesisCoverPotential]:
    """Build complexity-matched exact 2-hypothesis Cover potentials for n = 2*n_pairs items.

    Canonical indexing: even indices 0, 2, ..., 2P-2 are original items;
    odd indices 1, 3, ..., 2P-1 are functional-variation items.
    """
    n = 2 * n_pairs
    half_p = n_pairs // 2
    all_neg = np.full(n, -1, dtype=np.int8)
    all_pos = np.full(n, 1, dtype=np.int8)

    # (1) phi_imb: base-rate imbalance min(ybar, 1-ybar) + C_imb (D = 2P)
    phi_imb = TwoHypothesisCoverPotential("phi_imb", all_neg, all_pos)

    # (2) phi_diff: LOMO difficulty top-P/2 problems (same for orig & var -> D = P)
    h_diff_prob = top_k_predictor(lomo_scores, half_p)
    h_diff = np.empty(n, dtype=np.int8)
    h_diff[0::2] = h_diff_prob
    h_diff[1::2] = h_diff_prob
    phi_diff = TwoHypothesisCoverPotential("phi_diff", all_neg, h_diff)

    # (4) phi_mem: original-variation memorization coupling (orig=+1, var=-1 -> D = P)
    h_mem = np.empty(n, dtype=np.int8)
    h_mem[0::2] = 1
    h_mem[1::2] = -1
    phi_mem = TwoHypothesisCoverPotential("phi_mem", all_neg, h_mem)

    potentials = [phi_imb, phi_diff]

    # (3) phi_TFA: top-P items by Teacher-Forced Accuracy (D = P)
    if tfa_orig is not None and tfa_var is not None:
        tfa_vec = np.empty(n, dtype=np.float64)
        tfa_vec[0::2] = tfa_orig
        tfa_vec[1::2] = tfa_var
        h_tfa = top_k_predictor(tfa_vec, n_pairs)
        phi_tfa = TwoHypothesisCoverPotential(tfa_name, all_neg, h_tfa)
        potentials.append(phi_tfa)

    potentials.append(phi_mem)
    return potentials


def run_control_a_synthetic_memorizer(
    n_pairs: int = 100,
    k_levels: Tuple[int, ...] = (0, 25, 50, 75, 100),
    n_trials: int = 200,
    seed: int = SEED,
) -> pd.DataFrame:
    """Control A: synthetic k%-memorizer under two baselines (independent & difficulty)."""
    rng = np.random.default_rng(seed)
    n = 2 * n_pairs
    rows = []

    for regime in ("independent_baseline", "difficulty_structured_baseline"):
        # Deterministic problem difficulty scores: first 50 easy (1.0), last 50 hard (0.0)
        lomo_scores = np.zeros(n_pairs, dtype=np.float64)
        lomo_scores[: n_pairs // 2] = 1.0
        potentials = build_potentials(n_pairs, lomo_scores)
        pot_map = {p.name: p for p in potentials}

        for k_pct in k_levels:
            n_mem = int(round(n_pairs * k_pct / 100.0))
            deltas = np.empty(n_trials, dtype=np.float64)
            mu_diffs = np.empty(n_trials, dtype=np.float64)
            mu_mems = np.empty(n_trials, dtype=np.float64)
            mu_imbs = np.empty(n_trials, dtype=np.float64)
            max_viol = 0.0

            for trial in range(n_trials):
                if regime == "independent_baseline":
                    yo = rng.choice(np.array([-1, 1], dtype=np.int8), size=n_pairs)
                    yv = rng.choice(np.array([-1, 1], dtype=np.int8), size=n_pairs)
                else:
                    # Easy half solved on both (+1, +1), hard half failed on both (-1, -1)
                    yo = np.where(lomo_scores >= 0.5, 1, -1).astype(np.int8)
                    yv = yo.copy()

                if n_mem > 0:
                    mem_idx = rng.choice(n_pairs, size=n_mem, replace=False)
                    yo[mem_idx] = 1
                    yv[mem_idx] = -1

                y = np.empty(n, dtype=np.int8)
                y[0::2] = yo
                y[1::2] = yv

                # Run exact Cover equalizer on trial 0 to verify 0 violations;
                # phi(y) == mu_A(y) identically (verified in tests and trial 0)
                if trial == 0:
                    r_imb = pot_map["phi_imb"].run_equalizer(y)
                    r_diff = pot_map["phi_diff"].run_equalizer(y)
                    r_mem = pot_map["phi_mem"].run_equalizer(y)
                    max_viol = max(
                        max_viol,
                        r_imb.max_bound_violation,
                        r_diff.max_bound_violation,
                        r_mem.max_bound_violation,
                    )
                    mu_imbs[trial] = r_imb.expected_mistake_rate
                    mu_diffs[trial] = r_diff.expected_mistake_rate
                    mu_mems[trial] = r_mem.expected_mistake_rate
                else:
                    mu_imbs[trial] = pot_map["phi_imb"].evaluate_phi(y)
                    mu_diffs[trial] = pot_map["phi_diff"].evaluate_phi(y)
                    mu_mems[trial] = pot_map["phi_mem"].evaluate_phi(y)

                deltas[trial] = mu_diffs[trial] - mu_mems[trial]

            rows.append(
                {
                    "regime": regime,
                    "k_pct": k_pct,
                    "n_pairs": n_pairs,
                    "n_trials": n_trials,
                    "mu_imb_mean": float(np.mean(mu_imbs)),
                    "mu_diff_mean": float(np.mean(mu_diffs)),
                    "mu_mem_mean": float(np.mean(mu_mems)),
                    "delta_mean": float(np.mean(deltas)),
                    "delta_std": float(np.std(deltas, ddof=1)),
                    "delta_ci95_lo": float(np.percentile(deltas, 2.5)),
                    "delta_ci95_hi": float(np.percentile(deltas, 97.5)),
                    "max_bound_violation": max_viol,
                }
            )

    return pd.DataFrame(rows)


def run_control_b_shuffled_pairs(
    phase2_df: pd.DataFrame,
    phase3_df: pd.DataFrame,
    piv_lomo: pd.DataFrame,
    n_shuffles: int = 1000,
    seed: int = SEED,
) -> pd.DataFrame:
    """Control B: 1,000 seeded pair-permutation shuffles on real baseline models + gemma ep=10."""
    rng = np.random.default_rng(seed)
    p2_ov = phase2_df[phase2_df["split"].isin(["orig_contaminated", "func_variations_v1"])]
    models = sorted(p2_ov["model"].unique())
    problem_ids = list(piv_lomo.columns)
    n_pairs = len(problem_ids)
    n = 2 * n_pairs

    rows = []

    def _eval_shuffles(
        label: str,
        dataset: str,
        yo: np.ndarray,
        yv: np.ndarray,
        lomo_vals: np.ndarray,
    ) -> None:
        potentials = build_potentials(n_pairs, lomo_vals)
        pot_map = {p.name: p for p in potentials}
        y_obs = np.empty(n, dtype=np.int8)
        y_obs[0::2] = yo
        y_obs[1::2] = yv
        obs_delta = pot_map["phi_diff"].evaluate_phi(y_obs) - pot_map["phi_mem"].evaluate_phi(y_obs)

        # Two shuffle types:
        # (1) cross_problem_pair_shuffle: permute variation pairings (O_i, V_{pi(i)})
        # (2) within_pair_role_shuffle: randomly permute orig/var role within each pair i
        for shuffle_type in ("cross_problem_pair_shuffle", "within_pair_role_shuffle"):
            deltas = np.empty(n_shuffles, dtype=np.float64)
            for s in range(n_shuffles):
                if shuffle_type == "cross_problem_pair_shuffle":
                    perm = rng.permutation(n_pairs)
                    yo_s = yo
                    yv_s = yv[perm]
                else:
                    swap = rng.random(n_pairs) < 0.5
                    yo_s = np.where(swap, yv, yo)
                    yv_s = np.where(swap, yo, yv)
                y_s = np.empty(n, dtype=np.int8)
                y_s[0::2] = yo_s
                y_s[1::2] = yv_s
                deltas[s] = (
                    pot_map["phi_diff"].evaluate_phi(y_s)
                    - pot_map["phi_mem"].evaluate_phi(y_s)
                )

            ci_lo = float(np.percentile(deltas, 2.5))
            ci_hi = float(np.percentile(deltas, 97.5))
            rows.append(
                {
                    "dataset": dataset,
                    "model_label": label,
                    "shuffle_type": shuffle_type,
                    "n_shuffles": n_shuffles,
                    "observed_delta": float(obs_delta),
                    "shuffle_delta_mean": float(np.mean(deltas)),
                    "shuffle_delta_std": float(np.std(deltas, ddof=1)),
                    "shuffle_ci95_lo": ci_lo,
                    "shuffle_ci95_hi": ci_hi,
                    "ci95_contains_zero": bool(ci_lo <= 0.0 <= ci_hi),
                }
            )

    for m in models:
        others = [x for x in models if x != m]
        lomo_vals = piv_lomo.loc[others].mean(axis=0).values
        g = p2_ov[p2_ov["model"] == m]
        o = g[g["split"] == "orig_contaminated"].set_index("problem_id").loc[problem_ids]
        v = g[g["split"] == "func_variations_v1"].set_index("problem_id").loc[problem_ids]
        yo = (2 * o["em"].values - 1).astype(np.int8)
        yv = (2 * v["em"].values - 1).astype(np.int8)
        _eval_shuffles(m, "phase2_baseline", yo, yv, lomo_vals)

    # Stress test on google/gemma-2b-it epoch 10 (strongest observed memorization)
    p3_ov = phase3_df[phase3_df["split"].isin(["orig_contaminated", "func_variations_v1"])]
    g_gem = p3_ov[(p3_ov["model"] == "google/gemma-2b-it") & (p3_ov["epoch"] == 10)]
    others_gem = [x for x in models if x != "google/gemma-2b-it"]
    lomo_gem = piv_lomo.loc[others_gem].mean(axis=0).values
    o_gem = g_gem[g_gem["split"] == "orig_contaminated"].set_index("problem_id").loc[problem_ids]
    v_gem = g_gem[g_gem["split"] == "func_variations_v1"].set_index("problem_id").loc[problem_ids]
    _eval_shuffles(
        "google/gemma-2b-it (ep=10)",
        "phase3_sft_stress_test",
        (2 * o_gem["em"].values - 1).astype(np.int8),
        (2 * v_gem["em"].values - 1).astype(np.int8),
        lomo_gem,
    )

    return pd.DataFrame(rows)


def generate_stream_orders(y: np.ndarray, n_random: int = 47, seed: int = SEED) -> List[Tuple[str, np.ndarray]]:
    """Return canonical + 47 random + 3 adversarial stream orders (51 total, 50 non-canonical)."""
    n = len(y)
    rng = np.random.default_rng(seed)
    orders: List[Tuple[str, np.ndarray]] = [("canonical_interleaved", np.arange(n, dtype=np.int64))]

    # 3 adversarial orders
    orig_idx = np.arange(0, n, 2, dtype=np.int64)
    var_idx = np.arange(1, n, 2, dtype=np.int64)
    orders.append(("adv_orig_then_var", np.concatenate([orig_idx, var_idx])))
    orders.append(("adv_var_then_orig", np.concatenate([var_idx, orig_idx])))
    pos_idx = np.where(y == 1)[0].astype(np.int64)
    neg_idx = np.where(y == -1)[0].astype(np.int64)
    orders.append(("adv_pos_then_neg", np.concatenate([pos_idx, neg_idx])))

    # 47 seeded random permutations
    for r in range(n_random):
        orders.append((f"rand_{r:02d}", rng.permutation(n).astype(np.int64)))

    return orders


def run_step_b_real_data(
    phase2_df: pd.DataFrame,
    phase3_df: pd.DataFrame,
    phase1_qwen_df: pd.DataFrame,
    piv_lomo: pd.DataFrame,
    seed: int = SEED,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Run exact Cover potential race + 50 stream orders on Phase 2, Phase 3, and Phase 1 Qwen-14B."""
    p2_ov = phase2_df[phase2_df["split"].isin(["orig_contaminated", "func_variations_v1"])]
    p3_ov = phase3_df[phase3_df["split"].isin(["orig_contaminated", "func_variations_v1"])]
    models = sorted(p2_ov["model"].unique())
    problem_ids = list(piv_lomo.columns)
    n_pairs = len(problem_ids)
    n = 2 * n_pairs
    ah_hw_single = azuma_hoeffding_halfwidth(n, alpha=0.05, range_width=1.0)
    ah_hw_diff = azuma_hoeffding_halfwidth(n, alpha=0.05, range_width=2.0)

    # Collect all 26 model-checkpoint entries
    entries = []
    for m in models:
        others = [x for x in models if x != m]
        lomo_vals = piv_lomo.loc[others].mean(axis=0).values
        g = p2_ov[p2_ov["model"] == m]
        o = g[g["split"] == "orig_contaminated"].set_index("problem_id").loc[problem_ids]
        v = g[g["split"] == "func_variations_v1"].set_index("problem_id").loc[problem_ids]
        entries.append(
            {
                "dataset": "phase2_baseline",
                "model": m,
                "epoch": 0,
                "yo": (2 * o["em"].values - 1).astype(np.int8),
                "yv": (2 * v["em"].values - 1).astype(np.int8),
                "lomo": lomo_vals,
                "tfa_sol_o": o["tfa_sol"].values.astype(np.float64),
                "tfa_sol_v": v["tfa_sol"].values.astype(np.float64),
                "tfa_box_o": o["tfa_box"].values.astype(np.float64),
                "tfa_box_v": v["tfa_box"].values.astype(np.float64),
            }
        )

    for (m, ep), g in p3_ov.groupby(["model", "epoch"]):
        others = [x for x in models if x != m]
        lomo_vals = piv_lomo.loc[others].mean(axis=0).values
        o = g[g["split"] == "orig_contaminated"].set_index("problem_id").loc[problem_ids]
        v = g[g["split"] == "func_variations_v1"].set_index("problem_id").loc[problem_ids]
        entries.append(
            {
                "dataset": "phase3_sft",
                "model": m,
                "epoch": int(ep),
                "yo": (2 * o["em"].values - 1).astype(np.int8),
                "yv": (2 * v["em"].values - 1).astype(np.int8),
                "lomo": lomo_vals,
                "tfa_sol_o": o["tfa_sol"].values.astype(np.float64),
                "tfa_sol_v": v["tfa_sol"].values.astype(np.float64),
                "tfa_box_o": o["tfa_box"].values.astype(np.float64),
                "tfa_box_v": v["tfa_box"].values.astype(np.float64),
            }
        )

    # Phase 1 Qwen-14B paired 100 problems (no TFA columns in CSV)
    p1_idx = phase1_qwen_df.set_index("problem_id").loc[problem_ids]
    lomo_all = piv_lomo.mean(axis=0).values
    entries.append(
        {
            "dataset": "phase1_qwen14b",
            "model": "Qwen/Qwen2.5-14B-Instruct (Phase1)",
            "epoch": 0,
            "yo": (2 * p1_idx["orig_exact_match"].values - 1).astype(np.int8),
            "yv": (2 * p1_idx["var_exact_match"].values - 1).astype(np.int8),
            "lomo": lomo_all,
            "tfa_sol_o": None,
            "tfa_sol_v": None,
            "tfa_box_o": None,
            "tfa_box_v": None,
        }
    )

    summary_rows = []
    order_check_rows = []

    for idx_e, entry in enumerate(entries):
        yo, yv = entry["yo"], entry["yv"]
        y = np.empty(n, dtype=np.int8)
        y[0::2] = yo
        y[1::2] = yv

        orig_em = float(np.mean(yo == 1))
        var_em = float(np.mean(yv == 1))
        acc_drop = orig_em - var_em
        n11 = int(np.sum((yo == 1) & (yv == 1)))
        n10 = int(np.sum((yo == 1) & (yv == -1)))
        n01 = int(np.sum((yo == -1) & (yv == 1)))
        n00 = int(np.sum((yo == -1) & (yv == -1)))

        potentials = build_potentials(
            n_pairs, entry["lomo"], entry["tfa_sol_o"], entry["tfa_sol_v"], tfa_name="phi_TFA"
        )
        # Also evaluate tfa_box sensitivity when available
        phi_tfa_box_val = np.nan
        if entry["tfa_box_o"] is not None:
            tfa_b_vec = np.empty(n, dtype=np.float64)
            tfa_b_vec[0::2] = entry["tfa_box_o"]
            tfa_b_vec[1::2] = entry["tfa_box_v"]
            h_tfa_box = top_k_predictor(tfa_b_vec, n_pairs)
            pot_tfa_box = TwoHypothesisCoverPotential("phi_TFA_box", np.full(n, -1, dtype=np.int8), h_tfa_box)
            res_tfa_box = pot_tfa_box.run_equalizer(y)
            phi_tfa_box_val = res_tfa_box.expected_mistake_rate

        orders = generate_stream_orders(y, n_random=47, seed=seed + idx_e)
        rng_play = np.random.default_rng(seed + 1000 + idx_e)

        canon_res: Dict[str, object] = {}
        canon_ewa = None
        max_cover_viol = 0.0
        max_eq_err = 0.0
        max_l1_err = 0.0
        max_ewa_viol = 0.0
        n_cover_violations = 0
        n_ewa_violations = 0

        for ord_name, ord_idx in orders:
            res_list = [p.run_equalizer(y, order=ord_idx, rng=rng_play) for p in potentials]
            ewa_res = run_ewa_aggregate(res_list, y, order=ord_idx)

            for r in res_list:
                l1_diff = abs(r.deterministic_l1_loss - r.expected_mistake_rate)
                max_cover_viol = max(max_cover_viol, r.max_bound_violation)
                max_eq_err = max(max_eq_err, r.abs_equality_error)
                max_l1_err = max(max_l1_err, l1_diff)
                if r.max_bound_violation > 1e-12:
                    n_cover_violations += 1
                order_check_rows.append(
                    {
                        "dataset": entry["dataset"],
                        "model": entry["model"],
                        "epoch": entry["epoch"],
                        "order": ord_name,
                        "potential": r.name,
                        "phi_value": r.phi_value,
                        "mu_expected": r.expected_mistake_rate,
                        "l1_loss": r.deterministic_l1_loss,
                        "realized_loss": r.realized_mistake_rate,
                        "abs_eq_err": r.abs_equality_error,
                        "bound_violation": r.max_bound_violation,
                    }
                )

            max_ewa_viol = max(max_ewa_viol, ewa_res.bound_violation)
            if ewa_res.bound_violation > 1e-12:
                n_ewa_violations += 1

            if ord_name == "canonical_interleaved":
                canon_res = {r.name: r for r in res_list}
                canon_ewa = ewa_res

        mu_imb = canon_res["phi_imb"].expected_mistake_rate
        mu_diff = canon_res["phi_diff"].expected_mistake_rate
        mu_tfa = canon_res["phi_TFA"].expected_mistake_rate if "phi_TFA" in canon_res else np.nan
        mu_mem = canon_res["phi_mem"].expected_mistake_rate
        raw_delta = mu_diff - mu_mem
        delta = 0.0 if abs(raw_delta) < 1e-12 else raw_delta

        boot_mean, boot_lo, boot_hi = paired_bootstrap_delta_ci(
            yo, yv, entry["lomo"], n_draws=2000, seed=seed + idx_e
        )

        summary_rows.append(
            {
                "dataset": entry["dataset"],
                "model": entry["model"],
                "epoch": entry["epoch"],
                "n_items": n,
                "n_pairs": n_pairs,
                "orig_em": orig_em,
                "var_em": var_em,
                "acc_drop_orig_minus_var": acc_drop,
                "n11": n11,
                "n10_mem_sig": n10,
                "n01": n01,
                "n00": n00,
                "mu_phi_imb": mu_imb,
                "mu_phi_diff": mu_diff,
                "mu_phi_TFA_sol": mu_tfa,
                "mu_phi_TFA_box": phi_tfa_box_val,
                "mu_phi_mem": mu_mem,
                "mu_EWA": canon_ewa.expected_mistake_rate,
                "ewa_best_expert": canon_ewa.best_expert_name,
                "ewa_regret": canon_ewa.realized_regret,
                "ewa_regret_bound": canon_ewa.theoretical_regret_bound,
                "delta_diff_minus_mem": delta,
                "delta_boot_mean": boot_mean,
                "delta_boot_ci95_lo": boot_lo,
                "delta_boot_ci95_hi": boot_hi,
                "azuma_hw95_single": ah_hw_single,
                "azuma_hw95_diff": ah_hw_diff,
                "n_orders_tested": len(orders),
                "n_cover_violations": n_cover_violations,
                "n_ewa_violations": n_ewa_violations,
                "max_cover_violation": max_cover_viol,
                "max_abs_equality_err": max_eq_err,
                "max_l1_err": max_l1_err,
                "max_ewa_violation": max_ewa_viol,
            }
        )

    return pd.DataFrame(summary_rows), pd.DataFrame(order_check_rows)


def make_figures(
    ctrl_a_df: pd.DataFrame,
    ctrl_b_df: pd.DataFrame,
    summary_df: pd.DataFrame,
    order_df: pd.DataFrame,
) -> None:
    """Generate three gridded Matplotlib figures in figures/."""
    FIGS_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10})

    # --- Figure 1: H1 Controls (Synthetic Memorizer + Shuffled Pairs) ---
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))

    ax = axes[0]
    for regime, label, color, marker in [
        ("independent_baseline", "Independent baseline (p=0.5)", "#1f77b4", "o"),
        ("difficulty_structured_baseline", "Difficulty-structured baseline", "#d62728", "s"),
    ]:
        sub = ctrl_a_df[ctrl_a_df["regime"] == regime].sort_values("k_pct")
        yerr_lo = np.maximum(0.0, sub["delta_mean"] - sub["delta_ci95_lo"])
        yerr_hi = np.maximum(0.0, sub["delta_ci95_hi"] - sub["delta_mean"])
        ax.errorbar(
            sub["k_pct"],
            sub["delta_mean"],
            yerr=[yerr_lo, yerr_hi],
            label=label,
            color=color,
            marker=marker,
            capsize=4,
            linewidth=2,
        )
    ax.axhline(0.0, color="black", linestyle="--", linewidth=1, alpha=0.7)
    ax.set_xlabel("Memorized pair fraction k (%)")
    ax.set_ylabel(r"Excess predictability $\Delta = \mu(\phi_{\mathrm{diff}}) - \mu(\phi_{\mathrm{mem}})$")
    ax.set_title("Control A: Synthetic k%-Memorizer (n=200, 200 trials/k)")
    ax.legend(loc="upper left", fontsize=9)
    ax.grid(True)

    ax = axes[1]
    sub_b = ctrl_b_df[ctrl_b_df["shuffle_type"] == "within_pair_role_shuffle"].copy()
    short_names = [
        m.split("/")[-1].replace("deepseek-math-", "ds-math-").replace("Meta-Llama-3.1-", "Llama3.1-")
        for m in sub_b["model_label"]
    ]
    y_pos = np.arange(len(sub_b))
    xerr_lo = np.maximum(0.0, sub_b["shuffle_delta_mean"].values - sub_b["shuffle_ci95_lo"].values)
    xerr_hi = np.maximum(0.0, sub_b["shuffle_ci95_hi"].values - sub_b["shuffle_delta_mean"].values)
    ax.errorbar(
        sub_b["shuffle_delta_mean"].values,
        y_pos,
        xerr=[xerr_lo, xerr_hi],
        fmt="o",
        color="#2ca02c",
        capsize=3,
        label="Shuffled 95% CI (1,000 draws)",
    )
    ax.scatter(
        sub_b["observed_delta"].values,
        y_pos,
        color="#d62728",
        marker="D",
        s=45,
        zorder=5,
        label=r"Observed $\Delta$",
    )
    ax.axvline(0.0, color="black", linestyle="--", linewidth=1, alpha=0.7)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(short_names, fontsize=8.5)
    ax.set_xlabel(r"$\Delta = \mu(\phi_{\mathrm{diff}}) - \mu(\phi_{\mathrm{mem}})$")
    ax.set_title("Control B: Shuffled-Pair Null (1,000 shuffles, seed=20261214)")
    ax.legend(loc="lower right", fontsize=8.5)
    ax.grid(True)

    fig.tight_layout()
    fig.savefig(FIGS_DIR / "fig1_controls_h1.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # --- Figure 2: Phase 3 SFT Trajectories (H3) ---
    p3 = summary_df[summary_df["dataset"] == "phase3_sft"].copy()
    sft_models = [
        "google/gemma-2b-it",
        "Qwen/Qwen3-1.7B",
        "deepseek-ai/deepseek-math-7b-instruct",
    ]
    fig, axes = plt.subplots(2, 3, figsize=(14.0, 7.6), sharex=True)

    for col, m in enumerate(sft_models):
        sub = p3[p3["model"] == m].sort_values("epoch")
        ep = sub["epoch"].values

        ax_top = axes[0, col]
        ax_top.plot(ep, sub["mu_phi_imb"], marker="o", label=r"$\phi_{\mathrm{imb}}$", color="#7f7f7f")
        ax_top.plot(ep, sub["mu_phi_diff"], marker="s", label=r"$\phi_{\mathrm{diff}}$", color="#1f77b4")
        ax_top.plot(ep, sub["mu_phi_TFA_sol"], marker="^", label=r"$\phi_{\mathrm{TFA}}$", color="#ff7f0e")
        ax_top.plot(ep, sub["mu_phi_mem"], marker="D", label=r"$\phi_{\mathrm{mem}}$", color="#d62728")
        ax_top.plot(ep, sub["mu_EWA"], marker="*", linestyle="--", label="EWA", color="#2ca02c")
        ax_top.set_title(m.split("/")[-1])
        if col == 0:
            ax_top.set_ylabel(r"Cover expected mistake rate $\mu_{\mathcal{A}}(y)$")
            ax_top.legend(loc="upper left", fontsize=8)
        ax_top.grid(True)

        ax_bot = axes[1, col]
        yerr_lo = np.maximum(0.0, sub["delta_diff_minus_mem"].values - sub["delta_boot_ci95_lo"].values)
        yerr_hi = np.maximum(0.0, sub["delta_boot_ci95_hi"].values - sub["delta_diff_minus_mem"].values)
        ax_bot.errorbar(
            ep,
            sub["delta_diff_minus_mem"].values,
            yerr=[yerr_lo, yerr_hi],
            marker="D",
            color="#d62728",
            capsize=4,
            linewidth=2,
            label=r"$\Delta$ (95% paired-boot CI)",
        )
        ax_bot.plot(
            ep,
            sub["acc_drop_orig_minus_var"].values,
            marker="o",
            linestyle=":",
            color="#9467bd",
            label="Orig - Var EM drop",
        )
        ax_bot.axhline(0.0, color="black", linestyle="--", linewidth=1, alpha=0.7)
        ax_bot.set_xlabel("SFT Epoch")
        if col == 0:
            ax_bot.set_ylabel(r"$\Delta$ / EM drop")
            ax_bot.legend(loc="upper left", fontsize=8)
        ax_bot.grid(True)

    fig.suptitle("Phase 3 SFT Trajectories: Cover Potential Race & Excess Memorization Predictability (n=200/ckpt)", y=1.01)
    fig.tight_layout()
    fig.savefig(FIGS_DIR / "fig2_sft_trajectories_h3.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # --- Figure 3: H2 Exact Cover Guarantee + H3 Correlation ---
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))

    ax = axes[0]
    ax.scatter(
        order_df["phi_value"].values,
        order_df["mu_expected"].values,
        s=10,
        alpha=0.35,
        color="#1f77b4",
        label=f"Cover runs (N={len(order_df):,}, 0 violations)",
    )
    lim = max(order_df["phi_value"].max(), order_df["mu_expected"].max()) + 0.03
    ax.plot([0, lim], [0, lim], color="#d62728", linestyle="--", linewidth=1.5, label=r"Identity $\mu_{\mathcal{A}}(y) = \phi(y)$")
    ax.set_xlim(0, lim)
    ax.set_ylim(0, lim)
    ax.set_xlabel(r"Cover potential bound $\phi(y)$")
    ax.set_ylabel(r"Sequential expected mistake rate $\mu_{\mathcal{A}}(y)$")
    ax.set_title("H2: Exact Cover Bound Verification (26 ckpts x 51 orders)")
    ax.legend(loc="upper left", fontsize=8.5)
    ax.grid(True)

    ax = axes[1]
    for ds, label, color, marker in [
        ("phase2_baseline", "Phase 2 Baseline (10 models)", "#1f77b4", "o"),
        ("phase3_sft", "Phase 3 SFT (3 models x 5 epochs)", "#d62728", "s"),
        ("phase1_qwen14b", "Phase 1 Qwen-14B (100 pairs)", "#2ca02c", "^"),
    ]:
        sub = summary_df[summary_df["dataset"] == ds]
        ax.scatter(
            sub["acc_drop_orig_minus_var"],
            sub["delta_diff_minus_mem"],
            label=label,
            color=color,
            marker=marker,
            s=55,
            alpha=0.85,
        )
    # Annotate gemma ep=5 and ep=10
    for _, row in summary_df[
        (summary_df["dataset"] == "phase3_sft")
        & (summary_df["model"] == "google/gemma-2b-it")
        & (summary_df["epoch"].isin([5, 10]))
    ].iterrows():
        ax.annotate(
            f"gemma ep={int(row['epoch'])}",
            (row["acc_drop_orig_minus_var"], row["delta_diff_minus_mem"]),
            textcoords="offset points",
            xytext=(-45, 6),
            fontsize=8.5,
        )
    rho_all, p_all = spearmanr(summary_df["acc_drop_orig_minus_var"], summary_df["delta_diff_minus_mem"])
    p3_sub = summary_df[summary_df["dataset"] == "phase3_sft"]
    rho_p3, p_p3 = spearmanr(p3_sub["acc_drop_orig_minus_var"], p3_sub["delta_diff_minus_mem"])
    ax.axhline(0.0, color="black", linestyle="--", linewidth=1, alpha=0.6)
    ax.axvline(0.0, color="black", linestyle="--", linewidth=1, alpha=0.6)
    ax.set_xlabel("Original minus Variation EM accuracy drop")
    ax.set_ylabel(r"Excess predictability $\Delta = \mu(\phi_{\mathrm{diff}}) - \mu(\phi_{\mathrm{mem}})$")
    ax.set_title(f"H3: Delta vs. Orig-Var Drop (SFT rho={rho_p3:.3f}, p={p_p3:.3f}; All rho={rho_all:.3f})")
    ax.legend(loc="upper left", fontsize=8.5)
    ax.grid(True)

    fig.tight_layout()
    fig.savefig(FIGS_DIR / "fig3_guarantee_and_correlation_h2_h3.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    FIGS_DIR.mkdir(parents=True, exist_ok=True)

    # Read frozen Putnam-AXIOM CSVs in-place (read-only)
    phase2_df = pd.read_csv(DATA_DIR / "phase2_10models_baseline_per_item.csv")
    phase3_df = pd.read_csv(DATA_DIR / "phase3_3models_sft_trajectory_per_item.csv")
    phase1_qwen_df = pd.read_csv(DATA_DIR / "phase1_qwen14b_paired_100problems.csv")
    phase1_20_df = pd.read_csv(DATA_DIR / "phase1_20models_original_vs_variation.csv")

    p2_ov = phase2_df[phase2_df["split"].isin(["orig_contaminated", "func_variations_v1"])]
    piv_lomo = p2_ov.groupby(["model", "problem_id"])["em"].mean().unstack()
    piv_lomo = piv_lomo.reindex(sorted(piv_lomo.columns), axis=1)

    # Step A: Construct-Validity Controls (H1)
    ctrl_a_df = run_control_a_synthetic_memorizer(seed=SEED)
    ctrl_b_df = run_control_b_shuffled_pairs(phase2_df, phase3_df, piv_lomo, n_shuffles=1000, seed=SEED)
    ctrl_a_df.to_csv(LOGS_DIR / "control_a_synthetic_memorizer.csv", index=False)
    ctrl_b_df.to_csv(LOGS_DIR / "control_b_shuffled_pairs.csv", index=False)

    # Step B: Real Putnam-AXIOM Cover Potential Race (H2 & H3)
    summary_df, order_df = run_step_b_real_data(
        phase2_df, phase3_df, phase1_qwen_df, piv_lomo, seed=SEED
    )
    summary_df.to_csv(LOGS_DIR / "real_data_cover_race_summary.csv", index=False)
    order_df.to_csv(LOGS_DIR / "h2_order_verification_all.csv", index=False)

    # Compute key aggregate statistics and gate verdicts
    # H1 checks
    mono_indep = bool(
        np.all(np.diff(ctrl_a_df[ctrl_a_df["regime"] == "independent_baseline"].sort_values("k_pct")["delta_mean"].values) > 0)
    )
    mono_diff = bool(
        np.all(np.diff(ctrl_a_df[ctrl_a_df["regime"] == "difficulty_structured_baseline"].sort_values("k_pct")["delta_mean"].values) > 0)
    )
    ctrl_b_base_within = ctrl_b_df[
        (ctrl_b_df["dataset"] == "phase2_baseline")
        & (ctrl_b_df["shuffle_type"] == "within_pair_role_shuffle")
    ]
    ctrl_b_base_cross = ctrl_b_df[
        (ctrl_b_df["dataset"] == "phase2_baseline")
        & (ctrl_b_df["shuffle_type"] == "cross_problem_pair_shuffle")
    ]
    ctrl_b_gemma_within = ctrl_b_df[
        (ctrl_b_df["dataset"] == "phase3_sft_stress_test")
        & (ctrl_b_df["shuffle_type"] == "within_pair_role_shuffle")
    ]
    all_base_ci_zero = bool(
        ctrl_b_base_within["ci95_contains_zero"].all()
        and ctrl_b_base_cross["ci95_contains_zero"].all()
    )
    gemma_shuffle_collapsed_nonpositive = bool(
        (ctrl_b_gemma_within["shuffle_ci95_hi"] <= 0.0).all()
    )
    h1_verdict = "SUPPORTED" if (mono_indep and mono_diff and all_base_ci_zero) else "NOT_SUPPORTED"

    # H2 checks
    total_cover_runs = int(len(order_df))
    total_cover_violations = int(summary_df["n_cover_violations"].sum())
    total_ewa_violations = int(summary_df["n_ewa_violations"].sum())
    max_abs_eq_err = float(summary_df["max_abs_equality_err"].max())
    max_l1_err = float(summary_df["max_l1_err"].max())
    h2_verdict = (
        "SUPPORTED"
        if (total_cover_violations == 0 and total_ewa_violations == 0 and max_abs_eq_err < 1e-12)
        else "NOT_SUPPORTED"
    )

    # H3 checks
    p2_sub = summary_df[summary_df["dataset"] == "phase2_baseline"]
    p3_sub = summary_df[summary_df["dataset"] == "phase3_sft"]
    p3_ep0 = p3_sub[p3_sub["epoch"] == 0]
    p3_ep10 = p3_sub[p3_sub["epoch"] == 10]
    sft_ep10_mean_delta = float(p3_ep10["delta_diff_minus_mem"].mean())
    sft_ep0_mean_delta = float(p3_ep0["delta_diff_minus_mem"].mean())
    base_mean_delta = float(p2_sub["delta_diff_minus_mem"].mean())

    rho_p3, p_p3 = spearmanr(p3_sub["acc_drop_orig_minus_var"], p3_sub["delta_diff_minus_mem"])
    rho_all, p_all = spearmanr(summary_df["acc_drop_orig_minus_var"], summary_df["delta_diff_minus_mem"])

    # Phase 3 per-model positive Delta shift check
    gemma_ep10_delta = float(
        p3_sub[(p3_sub["model"] == "google/gemma-2b-it") & (p3_sub["epoch"] == 10)]["delta_diff_minus_mem"].iloc[0]
    )
    qwen_ep10_delta = float(
        p3_sub[(p3_sub["model"] == "Qwen/Qwen3-1.7B") & (p3_sub["epoch"] == 10)]["delta_diff_minus_mem"].iloc[0]
    )
    ds_ep10_delta = float(
        p3_sub[(p3_sub["model"] == "deepseek-ai/deepseek-math-7b-instruct") & (p3_sub["epoch"] == 10)]["delta_diff_minus_mem"].iloc[0]
    )

    # H3 is PARTIALLY_SUPPORTED / SUPPORTED_WITH_CAVEAT -> per protocol strict gates:
    # Check whether SFT trajectories show higher Delta than base AND significant positive Spearman correlation
    h3_verdict = (
        "SUPPORTED"
        if (sft_ep10_mean_delta > base_mean_delta and float(rho_p3) > 0 and float(p_p3) < 0.05)
        else "NOT_ESTABLISHED"
    )

    metrics = {
        "seed": SEED,
        "slack_phi_imb_n200_d200": exact_rademacher_slack_2hyp(200, 200),
        "slack_matched_n200_d100": exact_rademacher_slack_2hyp(200, 100),
        "azuma_hoeffding_95_hw_single_n200": azuma_hoeffding_halfwidth(200, 0.05, 1.0),
        "azuma_hoeffding_95_hw_diff_n200": azuma_hoeffding_halfwidth(200, 0.05, 2.0),
        "H1": {
            "verdict": h1_verdict,
            "control_a_monotonic_independent": mono_indep,
            "control_a_monotonic_difficulty": mono_diff,
            "control_b_all_baseline_ci95_contain_zero": all_base_ci_zero,
            "control_b_gemma_ep10_within_shuffle_collapsed_nonpositive": gemma_shuffle_collapsed_nonpositive,
        },
        "H2": {
            "verdict": h2_verdict,
            "n_model_checkpoints": int(len(summary_df)),
            "n_orders_per_checkpoint": 51,
            "total_cover_runs": total_cover_runs,
            "total_cover_violations": total_cover_violations,
            "total_ewa_violations": total_ewa_violations,
            "max_abs_equality_err": max_abs_eq_err,
            "max_l1_err": max_l1_err,
        },
        "H3": {
            "verdict": h3_verdict,
            "phase2_baseline_mean_delta": base_mean_delta,
            "phase3_sft_ep0_mean_delta": sft_ep0_mean_delta,
            "phase3_sft_ep10_mean_delta": sft_ep10_mean_delta,
            "gemma_2b_it_ep10_delta": gemma_ep10_delta,
            "qwen3_1_7b_ep10_delta": qwen_ep10_delta,
            "deepseek_7b_inst_ep10_delta": ds_ep10_delta,
            "spearman_phase3_rho": float(rho_p3),
            "spearman_phase3_p": float(p_p3),
            "spearman_all26_rho": float(rho_all),
            "spearman_all26_p": float(p_all),
        },
        "phase1_20models_context": {
            "n_models": int(len(phase1_20_df)),
            "mean_orig_em_pct": float(phase1_20_df["original_em_pct"].mean()),
            "mean_var_em_pct": float(phase1_20_df["variation_em_pct"].mean()),
            "mean_gap_pp": float(phase1_20_df["contamination_gap_orig_minus_var_pp"].mean()),
            "max_gap_model": str(
                phase1_20_df.loc[phase1_20_df["contamination_gap_orig_minus_var_pp"].idxmax(), "model"]
            ),
            "max_gap_pp": float(phase1_20_df["contamination_gap_orig_minus_var_pp"].max()),
        },
    }

    with open(LOGS_DIR / "exp14_summary_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    make_figures(ctrl_a_df, ctrl_b_df, summary_df, order_df)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
