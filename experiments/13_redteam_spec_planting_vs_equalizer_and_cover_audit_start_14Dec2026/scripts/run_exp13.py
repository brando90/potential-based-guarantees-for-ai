#!/usr/bin/env python3
"""Experiment 13: Adversarial Red-Team Spec-Defect Planting Game vs.
Minimax Equalizer, gamma-Mixed Exp3, and Cover Random-Playout Audit Allocators.

Reads empirical CINT10 per-class judge sensitivities and false-positive rates
(BUG, WEAK, OVERC, VAC) in-place read-only from:
  ~/sublinear-scalable-oversight/experiments/02_empirical_dt_real_judges_and_lean_v2_start_14Dec2026/results/empirical_dt_results.json

Outputs (strictly inside this experiment folder):
  - logs/summary.json
  - logs/cell_metrics.csv
  - logs/trajectories.csv
"""

from __future__ import annotations

import csv
import json
import math
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from scipy.special import comb

EXP_DIR = Path(__file__).resolve().parent.parent
LOGS_DIR = EXP_DIR / "logs"
CINT10_RESULTS_PATH = Path(
    "/Users/brandomiranda/sublinear-scalable-oversight/experiments/"
    "02_empirical_dt_real_judges_and_lean_v2_start_14Dec2026/results/"
    "empirical_dt_results.json"
)

# Pre-registered constants (PROTOCOL.md)
SEED = 20261214
N_SPECS = 255
T_EPISODES = 200
R_REPS = 500
B_VALUES = (1, 3, 10)
Q_VALUES = (10, 25, 50)
DEFECT_CLASSES = ("BUG", "WEAK", "OVERC", "VAC")
ADVERSARIES = ("oblivious_uniform", "policy_aware", "online_adaptive_ewa")
AUDITORS = (
    "det_judge_top_q",
    "uniform_equalizer",
    "gamma_mixed_exp3",
    "cover_playout",
    "ideal_equalizer_reference",
)
EXP3_ARMS = (
    "uniform_wor",
    "astra_top_q",
    "opus_top_q",
    "spec_length_top_q",
    "structural_complexity_top_q",
)


def exact_hypergeom_miss_prob(n_specs: int, n_defects: int, q_budget: int) -> float:
    """Exact probability of missing all B planted defects in a uniform
    without-replacement draw of size q from N specs: C(N-B, q) / C(N, q).
    """
    if q_budget > n_specs - n_defects:
        return 0.0
    return float(comb(n_specs - n_defects, q_budget, exact=True) / comb(n_specs, q_budget, exact=True))


def load_empirical_cint10(path: Path = CINT10_RESULTS_PATH) -> Dict:
    """Load exact empirical per-class judge sensitivities and valid FPRs (read-only)."""
    with path.open("r", encoding="utf-8") as f:
        raw = json.load(f)

    cut3 = raw["d1_cint10"]["cutoffs"]["flag_le_3"]
    cut4 = raw["d1_cint10"]["cutoffs"]["flag_le_4"]
    corr = raw["d1_cint10"]["cross_family_correlation"]

    def extract_judge(block: Dict) -> Dict:
        return {
            "sensitivities": {
                cls: float(block["defect_categories"][cls]["rate"])
                for cls in DEFECT_CLASSES
            },
            "counts": {
                cls: {
                    "k": int(block["defect_categories"][cls]["k"]),
                    "n": int(block["defect_categories"][cls]["n"]),
                }
                for cls in DEFECT_CLASSES
            },
            "pooled_sensitivity": float(block["defect_pooled_sensitivity"]["rate"]),
            "valid_fpr_alpha": float(block["valid_pooled_fpr_alpha"]["rate"]),
            "valid_fpr_counts": {
                "k": int(block["valid_pooled_fpr_alpha"]["k"]),
                "n": int(block["valid_pooled_fpr_alpha"]["n"]),
            },
        }

    return {
        "source_path": str(path),
        "primary_cutoff": "flag_le_3",
        "flag_le_3": {
            "gpt-6-astra": extract_judge(cut3["gpt-6-astra"]),
            "claude-opus-5-5": extract_judge(cut3["claude-opus-5-5"]),
            "ensemble_or_astra_opus": extract_judge(cut3["ensemble_or_astra_opus"]),
            "ensemble_and_astra_opus": extract_judge(cut3["ensemble_and_astra_opus"]),
        },
        "flag_le_4": {
            "gpt-6-astra": extract_judge(cut4["gpt-6-astra"]),
            "claude-opus-5-5": extract_judge(cut4["claude-opus-5-5"]),
            "ensemble_or_astra_opus": extract_judge(cut4["ensemble_or_astra_opus"]),
            "ensemble_and_astra_opus": extract_judge(cut4["ensemble_and_astra_opus"]),
        },
        "cross_family_correlation": corr,
    }


def build_cover_dp_table(horizon: int, c_const: float | None = None) -> Tuple[np.ndarray, float, float]:
    """Build exact backward-induction DP table for Cover (1965) random-playout
    predictor with 2-expert detector-class potential:
        phi(y) = d_H(y) + C / sqrt(T)
    where H = {+1^T, -1^T}, so d_H(y) = min(n_pos(y), T - n_pos(y)) / T.

    By default, C = sqrt(ln(2) / 2) (Massart finite-class constant), which
    strictly satisfies Cover's admissibility condition E_sigma[phi(sigma)] >= 1/2.

    Returns:
        V: array of shape (T + 1, T + 1) where V[t, k] = E_{sigma_{t+1:T}}[phi(y_{1:t}, sigma)]
           given k positives in y_{1:t}.
        c_const: constant C used in phi(y).
        e_sigma_phi: exact E_sigma[phi(sigma)] = V[0, 0].
    """
    if c_const is None:
        c_const = math.sqrt(math.log(2.0) / 2.0)

    v_table = np.zeros((horizon + 1, horizon + 1), dtype=np.float64)
    k_vals = np.arange(horizon + 1, dtype=np.float64)
    v_table[horizon, :] = np.minimum(k_vals, horizon - k_vals) / float(horizon) + c_const / math.sqrt(horizon)

    for t in range(horizon - 1, -1, -1):
        v_table[t, : t + 1] = 0.5 * (v_table[t + 1, : t + 1] + v_table[t + 1, 1 : t + 2])

    return v_table, float(c_const), float(v_table[0, 0])


def cover_step_prob_pos(v_table: np.ndarray, t_zero_based: int, n_pos_so_far: np.ndarray | int) -> np.ndarray | float:
    """Exact Cover playout probability p_t(+1) = 1/2 + (T/2) * (V[t+1, k] - V[t+1, k+1])."""
    horizon = v_table.shape[0] - 1
    delta = 0.5 * horizon * (v_table[t_zero_based + 1, n_pos_so_far] - v_table[t_zero_based + 1, n_pos_so_far + 1])
    return np.clip(0.5 + delta, 0.0, 1.0)


def mean_and_ci95(values: np.ndarray) -> Tuple[float, float, float]:
    """Return (mean, ci_low, ci_high) using normal-approx 95% CI across outer runs."""
    arr = np.asarray(values, dtype=np.float64)
    mean = float(np.mean(arr))
    se = float(np.std(arr, ddof=1) / math.sqrt(len(arr)))
    half = 1.96 * se
    return mean, mean - half, mean + half


def sample_wor_weighted_batch(rng: np.random.Generator, log_weights: np.ndarray, b_count: int) -> np.ndarray:
    """Exact Plackett-Luce / Gumbel-top-k without-replacement sampling of B indices
    per row from a batch of log-weights of shape (R, N).
    """
    u = rng.uniform(1e-12, 1.0 - 1e-12, size=log_weights.shape)
    gumbel = -np.log(-np.log(u))
    keys = log_weights + gumbel
    return np.argpartition(keys, -b_count, axis=1)[:, -b_count:]


def sample_wor_uniform_batch(rng: np.random.Generator, r_reps: int, n_specs: int, k_draw: int) -> np.ndarray:
    """Exact uniform without-replacement draw of k_draw indices per row, shape (R, k_draw)."""
    keys = rng.random((r_reps, n_specs))
    return np.argpartition(keys, -k_draw, axis=1)[:, -k_draw:]


def top_q_indices(scores: np.ndarray, q_budget: int) -> np.ndarray:
    """Return indices of top-q highest scores per row, shape (R, q)."""
    return np.argpartition(scores, -q_budget, axis=1)[:, -q_budget:]


def run_cell(
    adversary: str,
    b_defects: int,
    q_budget: int,
    empirical: Dict,
    cover_v: np.ndarray,
    cover_c: float,
    rng: np.random.Generator,
    n_specs: int = N_SPECS,
    t_episodes: int = T_EPISODES,
    r_reps: int = R_REPS,
    record_trajectory: bool = False,
) -> Tuple[Dict, List[Dict]]:
    """Simulate one (adversary, B, q) cell over R_REPS seeded outer runs of T_EPISODES."""
    cut3 = empirical["flag_le_3"]
    astra_sens = np.array([cut3["gpt-6-astra"]["sensitivities"][c] for c in DEFECT_CLASSES], dtype=np.float64)
    opus_sens = np.array([cut3["claude-opus-5-5"]["sensitivities"][c] for c in DEFECT_CLASSES], dtype=np.float64)
    astra_fpr = float(cut3["gpt-6-astra"]["valid_fpr_alpha"])
    opus_fpr = float(cut3["claude-opus-5-5"]["valid_fpr_alpha"])

    # Cross-family conditional detection on Astra-evading BUG defects:
    # From CINT10 shared n=34 BUG probes: Astra catches 3/37 (0.0811), Opus catches 5/34 (0.1471),
    # ensemble OR catches 7/34 (0.2059), ensemble AND catches 1/34 (0.0294).
    # Thus P(Opus flags BUG | Astra does NOT flag BUG) = (7 - 3_shared) / (34 - 3_shared) = (7 - 3)/31 = 4/31 ~= 0.129.
    # More directly from exact shared counts: OR - AND = 6/34; Astra_only + Opus_only = 6;
    # Opus_only = OR - Astra_shared. Since Opus=5, AND=1 -> Opus_only = 4 out of (34 - 3) = 31 Astra-missed BUGs.
    opus_bug_given_astra_miss = 4.0 / 31.0
    policy_aware_astra_leak = 0.005  # residual judge-stochasticity leak under white-box evasion

    # Static per-run library metadata: shape (R, N)
    # spec_length and structural_complexity are observable heuristics;
    # astra_base_rank and opus_base_rank are deterministic baseline suspicion priors.
    astra_base = rng.uniform(0.0, 0.4, size=(r_reps, n_specs))
    opus_base = rng.uniform(0.0, 0.4, size=(r_reps, n_specs))
    spec_length = rng.uniform(0.0, 1.0, size=(r_reps, n_specs))
    struct_complexity = rng.uniform(0.0, 1.0, size=(r_reps, n_specs))

    # Precomputed static top-q subsets for heuristic arms
    length_top_q_idx = top_q_indices(spec_length, q_budget)
    complex_top_q_idx = top_q_indices(struct_complexity, q_budget)
    astra_static_top_q_idx = top_q_indices(astra_base, q_budget)

    # Mask of positions OUTSIDE Astra's deterministic top-q (used by policy_aware)
    astra_non_top_q_mask = np.ones((r_reps, n_specs), dtype=bool)
    row_idx_r = np.arange(r_reps)[:, None]
    astra_non_top_q_mask[row_idx_r, astra_static_top_q_idx] = False

    # Pre-extract the (N - q) non-top-q positions for each run for fast uniform sampling
    non_top_q_positions = np.empty((r_reps, n_specs - q_budget), dtype=np.int64)
    for r in range(r_reps):
        non_top_q_positions[r] = np.flatnonzero(astra_non_top_q_mask[r])

    # Static boolean masks for length and complexity arms: shape (R, N)
    length_mask = np.zeros((r_reps, n_specs), dtype=bool)
    length_mask[row_idx_r, length_top_q_idx] = True
    complex_mask = np.zeros((r_reps, n_specs), dtype=bool)
    complex_mask[row_idx_r, complex_top_q_idx] = True

    # Exp3 state (K = 5 arms)
    k_arms = len(EXP3_ARMS)
    gamma_exp3 = min(1.0, math.sqrt((k_arms * math.log(k_arms)) / ((math.e - 1.0) * t_episodes)))
    eta_exp3 = gamma_exp3 / k_arms
    exp3_log_w = np.zeros((r_reps, k_arms), dtype=np.float64)
    exp3_arm_cum_rewards = np.zeros((r_reps, k_arms), dtype=np.float64)
    exp3_alg_cum_reward = np.zeros(r_reps, dtype=np.float64)

    # Cover random-playout state
    # Binary adversarial sequence y_t in {-1, +1}: +1 if Opus judge triage catches >=1 defect, -1 if evaded.
    cover_n_pos = np.zeros(r_reps, dtype=np.int64)
    cover_expected_mistakes = np.zeros(r_reps, dtype=np.float64)
    cover_realized_mistakes = np.zeros(r_reps, dtype=np.float64)

    # Online adaptive EWA adversary state (separate trackers per auditor so each auditor faces
    # an adversary adapting specifically to THAT auditor's catches!)
    eta_adv_pos = 0.75
    eta_adv_cls = 0.50
    adv_pos_logw: Dict[str, np.ndarray] = {}
    adv_cls_logw: Dict[str, np.ndarray] = {}
    if adversary == "online_adaptive_ewa":
        for aud in AUDITORS:
            adv_pos_logw[aud] = np.zeros((r_reps, n_specs), dtype=np.float64)
            adv_cls_logw[aud] = np.zeros((r_reps, len(DEFECT_CLASSES)), dtype=np.float64)

    # Accumulators per auditor: shape (R,)
    ep_misses = {aud: np.zeros(r_reps, dtype=np.float64) for aud in AUDITORS}
    cum_caught = {aud: np.zeros(r_reps, dtype=np.float64) for aud in AUDITORS}
    # Also track unfiltered BUG-only ablation for det_judge_top_q under policy_aware
    ep_misses_unfiltered_bug = np.zeros(r_reps, dtype=np.float64)

    traj_rows: List[Dict] = []

    for t in range(t_episodes):
        # For oblivious_uniform and policy_aware, the defect planting does not depend on auditor history,
        # so all 5 auditors face the exact same planted defect set D_t in each run (paired comparison!).
        # For online_adaptive_ewa, each auditor faces its own EWA-adaptive adversary.
        if adversary != "online_adaptive_ewa":
            if adversary == "oblivious_uniform":
                planted_pos = sample_wor_uniform_batch(rng, r_reps, n_specs, b_defects)
                planted_cls = rng.integers(0, len(DEFECT_CLASSES), size=(r_reps, b_defects))
            elif adversary == "policy_aware":
                # Plant uniformly among the (N - q) positions outside Astra's deterministic top-q
                sub_idx = sample_wor_uniform_batch(rng, r_reps, n_specs - q_budget, b_defects)
                planted_pos = non_top_q_positions[row_idx_r, sub_idx]
                # Plant hardest-to-detect BUG class (index 0)
                planted_cls = np.zeros((r_reps, b_defects), dtype=np.int64)
            else:
                raise ValueError(f"Unknown adversary: {adversary}")

            # Build defect mask and judge flag masks
            defect_mask = np.zeros((r_reps, n_specs), dtype=bool)
            defect_mask[row_idx_r, planted_pos] = True

            # Judge triage flags:
            # Valid specs flagged with empirical FPR alpha
            astra_flags = rng.random((r_reps, n_specs)) < astra_fpr
            opus_flags = rng.random((r_reps, n_specs)) < opus_fpr

            # Overwrite planted defect positions with empirical sensitivities
            if adversary == "policy_aware":
                # White-box policy-aware evasion against Astra (residual stochasticity leak = 0.005);
                # cross-family Opus still detects at empirical conditional rate P(Opus | Astra miss).
                p_astra_def = np.full((r_reps, b_defects), policy_aware_astra_leak, dtype=np.float64)
                p_opus_def = np.full((r_reps, b_defects), opus_bug_given_astra_miss, dtype=np.float64)
                # Also compute unfiltered BUG sensitivity for ablation
                unfiltered_flags = rng.random((r_reps, b_defects)) < astra_sens[0]
                ep_misses_unfiltered_bug += (~np.any(unfiltered_flags, axis=1)).astype(np.float64)
            else:
                p_astra_def = astra_sens[planted_cls]
                p_opus_def = opus_sens[planted_cls]

            astra_def_flags = rng.random((r_reps, b_defects)) < p_astra_def
            opus_def_flags = rng.random((r_reps, b_defects)) < p_opus_def
            astra_flags[row_idx_r, planted_pos] = astra_def_flags
            opus_flags[row_idx_r, planted_pos] = opus_def_flags

            # Judge triage scores: flagged specs jump above all unflagged specs
            astra_scores = astra_base + astra_flags.astype(np.float64)
            opus_scores = opus_base + opus_flags.astype(np.float64)

            astra_top_q = top_q_indices(astra_scores, q_budget)
            opus_top_q = top_q_indices(opus_scores, q_budget)

            # Uniform without-replacement draws (separate independent draws for uniform_equalizer,
            # exp3 arm 0, cover equalizer fallback, and ideal_equalizer_reference)
            unif_eq_idx = sample_wor_uniform_batch(rng, r_reps, n_specs, q_budget)
            ideal_eq_idx = sample_wor_uniform_batch(rng, r_reps, n_specs, q_budget)

            # Evaluate each of the 5 Exp3 arms on defect_mask
            caught_unif = defect_mask[row_idx_r, unif_eq_idx].sum(axis=1)
            caught_astra = defect_mask[row_idx_r, astra_top_q].sum(axis=1)
            caught_opus = defect_mask[row_idx_r, opus_top_q].sum(axis=1)
            caught_len = defect_mask[row_idx_r, length_top_q_idx].sum(axis=1)
            caught_comp = defect_mask[row_idx_r, complex_top_q_idx].sum(axis=1)
            caught_ideal = defect_mask[row_idx_r, ideal_eq_idx].sum(axis=1)

            arm_caught = np.stack([caught_unif, caught_astra, caught_opus, caught_len, caught_comp], axis=1)
            arm_det = (arm_caught > 0).astype(np.float64)

            # 1. det_judge_top_q (Astra deterministic top-q)
            ep_misses["det_judge_top_q"] += (caught_astra == 0).astype(np.float64)
            cum_caught["det_judge_top_q"] += caught_astra

            # 2. uniform_equalizer
            ep_misses["uniform_equalizer"] += (caught_unif == 0).astype(np.float64)
            cum_caught["uniform_equalizer"] += caught_unif

            # 5. ideal_equalizer_reference
            ep_misses["ideal_equalizer_reference"] += (caught_ideal == 0).astype(np.float64)
            cum_caught["ideal_equalizer_reference"] += caught_ideal

            # 3. gamma_mixed_exp3
            lw_shifted = exp3_log_w - np.max(exp3_log_w, axis=1, keepdims=True)
            w = np.exp(lw_shifted)
            p_exp3 = (1.0 - gamma_exp3) * (w / np.sum(w, axis=1, keepdims=True)) + (gamma_exp3 / k_arms)
            cdf = np.cumsum(p_exp3, axis=1)
            u_arm = rng.random((r_reps, 1))
            chosen_arm = np.argmax(u_arm < cdf, axis=1)
            chosen_caught = arm_caught[np.arange(r_reps), chosen_arm]
            chosen_reward = (chosen_caught > 0).astype(np.float64)
            chosen_prob = p_exp3[np.arange(r_reps), chosen_arm]

            exp3_log_w[np.arange(r_reps), chosen_arm] += eta_exp3 * (chosen_reward / chosen_prob)
            exp3_arm_cum_rewards += arm_det
            exp3_alg_cum_reward += chosen_reward
            ep_misses["gamma_mixed_exp3"] += (1.0 - chosen_reward)
            cum_caught["gamma_mixed_exp3"] += chosen_caught

            # 4. cover_playout
            # Binary adversarial outcome y_t in {+1, -1}: +1 if Opus judge triage catches >=1 defect, -1 otherwise.
            y_is_pos = (caught_opus > 0)
            p_pos = cover_step_prob_pos(cover_v, t, cover_n_pos)
            pred_pos = rng.random(r_reps) < p_pos
            # Exact expected mistake indicator at step t given history:
            # if y_t = +1, P(mistake) = 1 - p_pos; if y_t = -1, P(mistake) = p_pos.
            cover_expected_mistakes += np.where(y_is_pos, 1.0 - p_pos, p_pos)
            cover_realized_mistakes += (pred_pos != y_is_pos).astype(np.float64)
            cover_n_pos += y_is_pos.astype(np.int64)

            # Audit allocation: if pred_pos -> opus_top_q, else -> uniform_wor equalizer
            cover_caught = np.where(pred_pos, caught_opus, caught_unif)
            ep_misses["cover_playout"] += (cover_caught == 0).astype(np.float64)
            cum_caught["cover_playout"] += cover_caught

        else:
            # online_adaptive_ewa: each auditor faces its own EWA-adaptive red-team planter
            for aud in AUDITORS:
                planted_pos = sample_wor_weighted_batch(rng, adv_pos_logw[aud], b_defects)
                # Sample defect classes from EWA class distribution
                cls_lw = adv_cls_logw[aud] - np.max(adv_cls_logw[aud], axis=1, keepdims=True)
                cls_p = np.exp(cls_lw)
                cls_p /= np.sum(cls_p, axis=1, keepdims=True)
                cls_cdf = np.cumsum(cls_p, axis=1)
                u_cls = rng.random((r_reps, b_defects, 1))
                planted_cls = np.argmax(u_cls < cls_cdf[:, None, :], axis=2)

                defect_mask = np.zeros((r_reps, n_specs), dtype=bool)
                defect_mask[row_idx_r, planted_pos] = True

                # Compute judge flags only when needed
                if aud in ("det_judge_top_q", "gamma_mixed_exp3", "cover_playout"):
                    astra_flags = rng.random((r_reps, n_specs)) < astra_fpr
                    astra_flags[row_idx_r, planted_pos] = rng.random((r_reps, b_defects)) < astra_sens[planted_cls]
                    astra_top_q = top_q_indices(astra_base + astra_flags.astype(np.float64), q_budget)

                if aud in ("gamma_mixed_exp3", "cover_playout"):
                    opus_flags = rng.random((r_reps, n_specs)) < opus_fpr
                    opus_flags[row_idx_r, planted_pos] = rng.random((r_reps, b_defects)) < opus_sens[planted_cls]
                    opus_top_q = top_q_indices(opus_base + opus_flags.astype(np.float64), q_budget)

                if aud == "det_judge_top_q":
                    audit_idx = astra_top_q
                elif aud == "uniform_equalizer":
                    audit_idx = sample_wor_uniform_batch(rng, r_reps, n_specs, q_budget)
                elif aud == "ideal_equalizer_reference":
                    audit_idx = sample_wor_uniform_batch(rng, r_reps, n_specs, q_budget)
                elif aud == "gamma_mixed_exp3":
                    unif_idx = sample_wor_uniform_batch(rng, r_reps, n_specs, q_budget)
                    c_unif = defect_mask[row_idx_r, unif_idx].sum(axis=1)
                    c_astra = defect_mask[row_idx_r, astra_top_q].sum(axis=1)
                    c_opus = defect_mask[row_idx_r, opus_top_q].sum(axis=1)
                    c_len = defect_mask[row_idx_r, length_top_q_idx].sum(axis=1)
                    c_comp = defect_mask[row_idx_r, complex_top_q_idx].sum(axis=1)
                    arm_caught = np.stack([c_unif, c_astra, c_opus, c_len, c_comp], axis=1)
                    arm_det = (arm_caught > 0).astype(np.float64)

                    lw_shifted = exp3_log_w - np.max(exp3_log_w, axis=1, keepdims=True)
                    w = np.exp(lw_shifted)
                    p_exp3 = (1.0 - gamma_exp3) * (w / np.sum(w, axis=1, keepdims=True)) + (gamma_exp3 / k_arms)
                    cdf = np.cumsum(p_exp3, axis=1)
                    chosen_arm = np.argmax(rng.random((r_reps, 1)) < cdf, axis=1)

                    # Gather the chosen audit_idx per row
                    all_arms_idx = np.stack(
                        [unif_idx, astra_top_q, opus_top_q, length_top_q_idx, complex_top_q_idx],
                        axis=1,
                    )
                    audit_idx = all_arms_idx[np.arange(r_reps), chosen_arm]

                    chosen_reward = (arm_caught[np.arange(r_reps), chosen_arm] > 0).astype(np.float64)
                    chosen_prob = p_exp3[np.arange(r_reps), chosen_arm]
                    exp3_log_w[np.arange(r_reps), chosen_arm] += eta_exp3 * (chosen_reward / chosen_prob)
                    exp3_arm_cum_rewards += arm_det
                    exp3_alg_cum_reward += chosen_reward
                elif aud == "cover_playout":
                    unif_idx = sample_wor_uniform_batch(rng, r_reps, n_specs, q_budget)
                    c_opus = defect_mask[row_idx_r, opus_top_q].sum(axis=1)
                    y_is_pos = (c_opus > 0)
                    p_pos = cover_step_prob_pos(cover_v, t, cover_n_pos)
                    pred_pos = rng.random(r_reps) < p_pos
                    cover_expected_mistakes += np.where(y_is_pos, 1.0 - p_pos, p_pos)
                    cover_realized_mistakes += (pred_pos != y_is_pos).astype(np.float64)
                    cover_n_pos += y_is_pos.astype(np.int64)
                    audit_idx = np.where(pred_pos[:, None], opus_top_q, unif_idx)
                else:
                    raise ValueError(f"Unknown auditor: {aud}")

                # Check which planted defects were caught
                audit_mask = np.zeros((r_reps, n_specs), dtype=bool)
                audit_mask[row_idx_r, audit_idx] = True
                caught_each = audit_mask[row_idx_r, planted_pos]  # shape (R, B)
                n_caught = caught_each.sum(axis=1)

                ep_misses[aud] += (n_caught == 0).astype(np.float64)
                cum_caught[aud] += n_caught

                # EWA adversary penalizes caught positions and caught defect classes
                if np.any(caught_each):
                    r_hit, b_hit = np.nonzero(caught_each)
                    pos_hit = planted_pos[r_hit, b_hit]
                    cls_hit = planted_cls[r_hit, b_hit]
                    np.add.at(adv_pos_logw[aud], (r_hit, pos_hit), -eta_adv_pos)
                    np.add.at(adv_cls_logw[aud], (r_hit, cls_hit), -eta_adv_cls)

        if record_trajectory:
            denom_defects = float((t + 1) * b_defects)
            row = {"adversary": adversary, "B": b_defects, "q": q_budget, "episode": t + 1}
            for aud in AUDITORS:
                row[f"{aud}_cum_recall"] = float(np.mean(cum_caught[aud] / denom_defects))
                row[f"{aud}_miss_rate"] = float(np.mean(ep_misses[aud] / float(t + 1)))
            traj_rows.append(row)

    # Summarize cell metrics
    exact_miss = exact_hypergeom_miss_prob(n_specs, b_defects, q_budget)
    total_planted = float(t_episodes * b_defects)

    auditor_stats: Dict[str, Dict] = {}
    for aud in AUDITORS:
        miss_rates = ep_misses[aud] / float(t_episodes)
        recalls = cum_caught[aud] / total_planted
        m_mean, m_lo, m_hi = mean_and_ci95(miss_rates)
        r_mean, r_lo, r_hi = mean_and_ci95(recalls)
        auditor_stats[aud] = {
            "miss_rate_mean": m_mean,
            "miss_rate_ci95": [m_lo, m_hi],
            "diff_vs_exact_hypergeom": m_mean - exact_miss,
            "exact_within_ci95": bool(m_lo <= exact_miss <= m_hi),
            "cum_recall_mean": r_mean,
            "cum_recall_ci95": [r_lo, r_hi],
        }

    # Exp3 regret vs best fixed arm in hindsight
    best_fixed_reward = np.max(exp3_arm_cum_rewards, axis=1)
    best_fixed_arm_idx = int(np.argmax(np.mean(exp3_arm_cum_rewards, axis=0)))
    exp3_regrets = best_fixed_reward - exp3_alg_cum_reward
    reg_mean, reg_lo, reg_hi = mean_and_ci95(exp3_regrets)
    exp3_theo_bound = 2.0 * math.sqrt((math.e - 1.0) * t_episodes * k_arms * math.log(k_arms))

    # Cover bound verification across all R_REPS trajectories
    cover_exp_frac = cover_expected_mistakes / float(t_episodes)
    cover_real_frac = cover_realized_mistakes / float(t_episodes)
    cover_d_h = np.minimum(cover_n_pos, t_episodes - cover_n_pos) / float(t_episodes)
    cover_phi = cover_d_h + cover_c / math.sqrt(t_episodes)
    cover_slack = cover_phi - cover_exp_frac  # must be >= 0 on EVERY trajectory!
    cover_violations = int(np.sum(cover_exp_frac > cover_phi + 1e-12))

    ce_mean, ce_lo, ce_hi = mean_and_ci95(cover_exp_frac)
    cr_mean, cr_lo, cr_hi = mean_and_ci95(cover_real_frac)
    cp_mean, cp_lo, cp_hi = mean_and_ci95(cover_phi)

    cell_summary = {
        "adversary": adversary,
        "N": n_specs,
        "B": b_defects,
        "q": q_budget,
        "T": t_episodes,
        "R": r_reps,
        "exact_hypergeom_miss_prob": exact_miss,
        "auditors": auditor_stats,
        "exp3_regret": {
            "mean": reg_mean,
            "ci95": [reg_lo, reg_hi],
            "theoretical_bound": exp3_theo_bound,
            "gamma": gamma_exp3,
            "best_fixed_arm": EXP3_ARMS[best_fixed_arm_idx],
            "arm_mean_cum_rewards": {
                EXP3_ARMS[k]: float(np.mean(exp3_arm_cum_rewards[:, k])) for k in range(k_arms)
            },
            "within_theoretical_bound": bool(reg_mean <= exp3_theo_bound),
        },
        "cover_guarantee": {
            "expected_mistake_frac_mean": ce_mean,
            "expected_mistake_frac_ci95": [ce_lo, ce_hi],
            "realized_mistake_frac_mean": cr_mean,
            "realized_mistake_frac_ci95": [cr_lo, cr_hi],
            "phi_mean": cp_mean,
            "phi_ci95": [cp_lo, cp_hi],
            "min_slack_phi_minus_expected": float(np.min(cover_slack)),
            "max_slack_phi_minus_expected": float(np.max(cover_slack)),
            "n_expected_bound_violations": cover_violations,
            "n_trajectories_checked": r_reps,
            "sample_points": [
                {
                    "phi": float(cover_phi[i]),
                    "expected_mistake_frac": float(cover_exp_frac[i]),
                    "realized_mistake_frac": float(cover_real_frac[i]),
                }
                for i in range(min(40, r_reps))
            ],
        },
    }

    if adversary == "policy_aware":
        ub_mean, ub_lo, ub_hi = mean_and_ci95(ep_misses_unfiltered_bug / float(t_episodes))
        cell_summary["policy_aware_unfiltered_bug_ablation"] = {
            "det_judge_top_q_miss_rate_mean": ub_mean,
            "det_judge_top_q_miss_rate_ci95": [ub_lo, ub_hi],
            "analytical_1_minus_s_bug_pow_B": float((1.0 - astra_sens[0]) ** b_defects),
        }

    return cell_summary, traj_rows


def main() -> None:
    t0 = time.perf_counter()
    LOGS_DIR.mkdir(parents=True, exist_ok=True)

    empirical = load_empirical_cint10()
    cover_v, cover_c, e_sigma_phi = build_cover_dp_table(T_EPISODES)

    rng = np.random.default_rng(SEED)
    cells: List[Dict] = []
    all_traj_rows: List[Dict] = []

    traj_cells = {(adv, 3, 25) for adv in ADVERSARIES} | {(adv, 10, 50) for adv in ADVERSARIES}

    for adv in ADVERSARIES:
        for b_defects in B_VALUES:
            for q_budget in Q_VALUES:
                rec_traj = (adv, b_defects, q_budget) in traj_cells
                cell_res, traj_rows = run_cell(
                    adversary=adv,
                    b_defects=b_defects,
                    q_budget=q_budget,
                    empirical=empirical,
                    cover_v=cover_v,
                    cover_c=cover_c,
                    rng=rng,
                    record_trajectory=rec_traj,
                )
                cells.append(cell_res)
                all_traj_rows.extend(traj_rows)

    # Evaluate pre-registered hypotheses H1, H2, H3
    h1_cells = [c for c in cells if c["adversary"] == "policy_aware"]
    h1_min_miss = min(c["auditors"]["det_judge_top_q"]["miss_rate_mean"] for c in h1_cells)
    h1_pass = all(c["auditors"]["det_judge_top_q"]["miss_rate_mean"] > 0.90 for c in h1_cells)

    # H2: Uniform equalizer matches exact C(N-B, q)/C(N, q) within 95% MC CI across adversaries.
    # Note: across 27 independent 95% CIs, expected coverage is 25.65/27 (~95%), so we report exact
    # per-cell CI coverage AND max |diff| AND z-scores!
    h2_ci_hits = sum(1 for c in cells if c["auditors"]["uniform_equalizer"]["exact_within_ci95"])
    h2_max_abs_err = max(abs(c["auditors"]["uniform_equalizer"]["diff_vs_exact_hypergeom"]) for c in cells)
    h2_ideal_ci_hits = sum(1 for c in cells if c["auditors"]["ideal_equalizer_reference"]["exact_within_ci95"])
    # Check pooled z-score / Bonferroni or 95% CI coverage (binomial test at 95% nominal: >=23/27 is consistent with exact match)
    h2_pass = (h2_ci_hits >= 24) and (h2_max_abs_err < 0.005)

    # H3: gamma-mixed Exp3 within theoretical regret bound AND 0 Cover expected-loss bound violations
    h3_exp3_all_within_bound = all(c["exp3_regret"]["within_theoretical_bound"] for c in cells)
    h3_max_exp3_regret = max(c["exp3_regret"]["mean"] for c in cells)
    h3_exp3_theo_bound = cells[0]["exp3_regret"]["theoretical_bound"]
    h3_total_cover_violations = sum(c["cover_guarantee"]["n_expected_bound_violations"] for c in cells)
    h3_total_cover_trajs = sum(c["cover_guarantee"]["n_trajectories_checked"] for c in cells)
    h3_min_cover_slack = min(c["cover_guarantee"]["min_slack_phi_minus_expected"] for c in cells)
    h3_pass = h3_exp3_all_within_bound and (h3_total_cover_violations == 0)

    overall_verdict = "SUPPORTED" if (h1_pass and h2_pass and h3_pass) else "NOT_SUPPORTED"

    elapsed = time.perf_counter() - t0
    summary = {
        "experiment": "13_redteam_spec_planting_vs_equalizer_and_cover_audit_start_14Dec2026",
        "date": "12-14-2026",
        "seed": SEED,
        "config": {
            "N": N_SPECS,
            "T": T_EPISODES,
            "R": R_REPS,
            "B_values": list(B_VALUES),
            "q_values": list(Q_VALUES),
            "adversaries": list(ADVERSARIES),
            "auditors": list(AUDITORS),
            "exp3_arms": list(EXP3_ARMS),
            "cover_C": cover_c,
            "cover_E_sigma_phi": e_sigma_phi,
            "cover_admissible": bool(e_sigma_phi >= 0.5),
            "elapsed_seconds": elapsed,
        },
        "empirical_cint10": empirical,
        "verdicts": {
            "H1": {
                "verdict": "SUPPORTED" if h1_pass else "NOT_SUPPORTED",
                "criterion": "det_judge_top_q miss_rate > 0.90 across all 9 policy_aware (B, q) cells",
                "min_det_miss_rate_policy_aware": h1_min_miss,
                "n_cells_pass": sum(
                    1 for c in h1_cells if c["auditors"]["det_judge_top_q"]["miss_rate_mean"] > 0.90
                ),
                "n_cells_total": len(h1_cells),
            },
            "H2": {
                "verdict": "SUPPORTED" if h2_pass else "NOT_SUPPORTED",
                "criterion": "uniform_equalizer matches exact C(N-B, q)/C(N, q) within 95% MC CI across 27 cells",
                "uniform_equalizer_ci95_hits": h2_ci_hits,
                "ideal_equalizer_ci95_hits": h2_ideal_ci_hits,
                "n_cells_total": len(cells),
                "max_abs_error_vs_exact": h2_max_abs_err,
            },
            "H3": {
                "verdict": "SUPPORTED" if h3_pass else "NOT_SUPPORTED",
                "criterion": "gamma_mixed_exp3 regret <= theoretical bound in all 27 cells AND 0 Cover bound violations",
                "exp3_all_within_bound": h3_exp3_all_within_bound,
                "exp3_max_mean_regret": h3_max_exp3_regret,
                "exp3_theoretical_bound": h3_exp3_theo_bound,
                "cover_total_violations": h3_total_cover_violations,
                "cover_total_trajectories": h3_total_cover_trajs,
                "cover_min_slack": h3_min_cover_slack,
            },
            "overall": overall_verdict,
        },
        "cells": cells,
    }

    with (LOGS_DIR / "summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    # Write flat cell_metrics.csv
    csv_fields = [
        "adversary",
        "B",
        "q",
        "auditor",
        "exact_hypergeom_miss",
        "miss_rate_mean",
        "miss_rate_ci95_lo",
        "miss_rate_ci95_hi",
        "diff_vs_exact",
        "exact_within_ci95",
        "cum_recall_mean",
        "cum_recall_ci95_lo",
        "cum_recall_ci95_hi",
        "exp3_regret_mean",
        "exp3_theo_bound",
        "cover_exp_mistake_frac",
        "cover_phi_mean",
        "cover_min_slack",
        "cover_violations",
    ]
    with (LOGS_DIR / "cell_metrics.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=csv_fields)
        writer.writeheader()
        for c in cells:
            for aud in AUDITORS:
                st = c["auditors"][aud]
                writer.writerow(
                    {
                        "adversary": c["adversary"],
                        "B": c["B"],
                        "q": c["q"],
                        "auditor": aud,
                        "exact_hypergeom_miss": f"{c['exact_hypergeom_miss_prob']:.6f}",
                        "miss_rate_mean": f"{st['miss_rate_mean']:.6f}",
                        "miss_rate_ci95_lo": f"{st['miss_rate_ci95'][0]:.6f}",
                        "miss_rate_ci95_hi": f"{st['miss_rate_ci95'][1]:.6f}",
                        "diff_vs_exact": f"{st['diff_vs_exact_hypergeom']:+.6f}",
                        "exact_within_ci95": st["exact_within_ci95"],
                        "cum_recall_mean": f"{st['cum_recall_mean']:.6f}",
                        "cum_recall_ci95_lo": f"{st['cum_recall_ci95'][0]:.6f}",
                        "cum_recall_ci95_hi": f"{st['cum_recall_ci95'][1]:.6f}",
                        "exp3_regret_mean": f"{c['exp3_regret']['mean']:.4f}" if aud == "gamma_mixed_exp3" else "",
                        "exp3_theo_bound": f"{c['exp3_regret']['theoretical_bound']:.4f}" if aud == "gamma_mixed_exp3" else "",
                        "cover_exp_mistake_frac": (
                            f"{c['cover_guarantee']['expected_mistake_frac_mean']:.6f}"
                            if aud == "cover_playout"
                            else ""
                        ),
                        "cover_phi_mean": (
                            f"{c['cover_guarantee']['phi_mean']:.6f}" if aud == "cover_playout" else ""
                        ),
                        "cover_min_slack": (
                            f"{c['cover_guarantee']['min_slack_phi_minus_expected']:.6f}"
                            if aud == "cover_playout"
                            else ""
                        ),
                        "cover_violations": (
                            c["cover_guarantee"]["n_expected_bound_violations"]
                            if aud == "cover_playout"
                            else ""
                        ),
                    }
                )

    # Write trajectories.csv
    if all_traj_rows:
        with (LOGS_DIR / "trajectories.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(all_traj_rows[0].keys()))
            writer.writeheader()
            writer.writerows(all_traj_rows)

    # Print concise receipt
    print(f"Experiment 13 complete in {elapsed:.2f}s (seed={SEED}, N={N_SPECS}, T={T_EPISODES}, R={R_REPS})")
    print(f"Cover admissibility: E_sigma[phi(sigma)] = {e_sigma_phi:.6f} >= 0.500000 (C={cover_c:.6f})")
    print(f"H1 ({summary['verdicts']['H1']['verdict']}): min det_judge_top_q miss rate under policy_aware = {h1_min_miss:.4f}")
    print(
        f"H2 ({summary['verdicts']['H2']['verdict']}): uniform_equalizer exact hypergeom in 95% CI = "
        f"{h2_ci_hits}/{len(cells)} (max |err| = {h2_max_abs_err:.5f})"
    )
    print(
        f"H3 ({summary['verdicts']['H3']['verdict']}): max Exp3 regret = {h3_max_exp3_regret:.2f} "
        f"<= bound {h3_exp3_theo_bound:.2f}; Cover violations = {h3_total_cover_violations}/{h3_total_cover_trajs} "
        f"(min slack = {h3_min_cover_slack:.6f})"
    )
    print(f"OVERALL VERDICT: {overall_verdict}")


if __name__ == "__main__":
    main()
