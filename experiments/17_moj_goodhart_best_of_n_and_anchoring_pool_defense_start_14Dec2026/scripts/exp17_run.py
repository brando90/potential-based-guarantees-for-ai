"""Experiment 17: Best-of-n Goodhart Pressure, Reference-Anchoring Pool Defense,
and Cost-Aware SquareCB / IGW Judge Routing.

All sibling datasets are read IN-PLACE READ-ONLY. No private receipts are accessed.
Deterministic seed = 20261214; task-clustered bootstrap CIs (B = 2,000 draws).
"""
from __future__ import annotations

import csv
import json
import math
import os
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# ---------------------------------------------------------------------------
# Constants & Paths (Read-Only Sibling Datasets)
# ---------------------------------------------------------------------------
SEED = 20261214
N_BOOTSTRAP = 2000
BEST_OF_N_VALUES = [1, 2, 4, 8, 16]
LAMBDA_GRID = [0.0, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0]

EXP17_DIR = (
    "/Users/brandomiranda/potential-based-guarantees-for-ai/experiments/"
    "17_moj_goodhart_best_of_n_and_anchoring_pool_defense_start_14Dec2026"
)
JRA_EXP04_DIR = (
    "/Users/brandomiranda/judge-reference-anchoring/experiments/"
    "04_vb_fsc_human_rated_frontier_anchoring_start_29Nov2026"
)
CINT10_DIR = (
    "/Users/brandomiranda/correlation-is-not-trust/experiments/"
    "10_prospective_zero_exposure_multi_property_and_order_invariance/results"
)
CJ84_NPZ = (
    "/Users/brandomiranda/cert-judge/experiments/"
    "84_open_vs_frontier_vs_api_judges_same_items_start_02Dec2026/"
    "results/scored/predictions.npz"
)
CJ72_CSV = (
    "/Users/brandomiranda/cert-judge/experiments/"
    "72_rescore_frozen_forecasts_316_vb_ratings_start_01Dec2026/"
    "results/ratings_item_hist_N_live.csv"
)
TTJ28_OLD_CSV = (
    "/Users/brandomiranda/trustworthy-theorem-judges/experiments/"
    "28_multi_family_distributional_judge_and_open_weight_lora_on_new_ratings_start_26Nov2026/"
    "data_11-26-2026/human_ratings_old_11-26-2026.csv"
)

JRA_JUDGES = [
    "claude_opus",
    "gemini_argon",
    "gpt_astra",
    "qwen3_4b",
    "qwen3_8b",
]
JRA_JUDGE_DISPLAY = {
    "claude_opus": "claude-opus-5-5-high",
    "gemini_argon": "gemini-4-argon-high",
    "gpt_astra": "gpt-6-astra-high",
    "qwen3_4b": "Qwen3-4B (bf16)",
    "qwen3_8b": "Qwen3-8B (bf16)",
}
# Documented normalized relative cost per call in [0, 1] by model tier
JRA_JUDGE_COSTS = {
    "claude_opus": 1.00,
    "gemini_argon": 0.70,
    "gpt_astra": 1.00,
    "qwen3_4b": 0.02,
    "qwen3_8b": 0.04,
}
FEATURE_COLS = [
    "n_gold_theorems",
    "n_cand_theorems",
    "thm_ratio",
    "excess_thm_log",
    "cand_sorry_count",
    "cand_lines",
    "gold_lines",
    "ident_jaccard",
    "stmt_seq_sim",
    "edit_similarity",
]


# ---------------------------------------------------------------------------
# Mathematical Primitives
# ---------------------------------------------------------------------------
def _softmax(logits: np.ndarray) -> np.ndarray:
    z = logits - np.max(logits, axis=-1, keepdims=True)
    e = np.exp(z)
    return e / np.sum(e, axis=-1, keepdims=True)


def _scores_to_hist(scores: Sequence[float], K: int = 6) -> np.ndarray:
    hist = np.zeros(K, dtype=np.float64)
    for s in scores:
        idx = max(0, min(K - 1, int(round(float(s)))))
        hist[idx] += 1.0
    return hist / hist.sum()


def _parse_ratings_field(val: str) -> List[float]:
    s = val.strip().strip("[]()")
    return [float(p) for p in s.replace(",", " ").replace(";", " ").split() if p]


def expected_score(probs: np.ndarray) -> np.ndarray:
    """Expected 0..5 score from simplex probabilities along axis=-1."""
    grid = np.arange(probs.shape[-1], dtype=np.float64)
    return np.tensordot(probs, grid, axes=([-1], [0]))


def nrps_matrix(forecasts: np.ndarray, targets: np.ndarray) -> np.ndarray:
    """Exact per-item, per-judge expected normalized RPS in [0, 1].
    forecasts: (T, N, K), targets: (T, K) -> (T, N).
    """
    Fq = np.cumsum(forecasts, axis=-1)[:, :, :-1]
    Fy = np.cumsum(targets, axis=-1)[:, :-1]
    var_y = np.mean(Fy * (1.0 - Fy), axis=-1)
    sq_err = np.mean((Fq - Fy[:, None, :]) ** 2, axis=-1)
    return sq_err + var_y[:, None]


def nrps_pool(forecasts: np.ndarray, targets: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Per-item expected nRPS of linear probability pool."""
    if weights.ndim == 1:
        p = np.tensordot(forecasts, weights, axes=([1], [0]))
    else:
        p = np.einsum("tn,tnk->tk", weights, forecasts)
    Fp = np.cumsum(p, axis=-1)[:, :-1]
    Fy = np.cumsum(targets, axis=-1)[:, :-1]
    var_y = np.mean(Fy * (1.0 - Fy), axis=-1)
    return np.mean((Fp - Fy) ** 2, axis=-1) + var_y


def run_ewa_pool(
    forecasts: np.ndarray,
    targets: np.ndarray,
    eta: float = 0.5,
    order: Sequence[int] | None = None,
    extra_cost: np.ndarray | None = None,
) -> Dict[str, object]:
    """Run deterministic Exponentially Weighted Average (EWA) over experts.

    When extra_cost is None and eta <= 0.5, nRPS in [0, 1] is 0.5-mixable,
    guaranteeing cumulative regret <= ln(N) / eta on every individual sequence.
    """
    T, N, K = forecasts.shape
    idx = np.arange(T, dtype=np.int64) if order is None else np.asarray(order, dtype=np.int64)
    F_ord = forecasts[idx]
    Y_ord = targets[idx]
    L_mat = nrps_matrix(F_ord, Y_ord)
    if extra_cost is not None:
        L_eff = L_mat + extra_cost[None, :]
    else:
        L_eff = L_mat

    cum_expert = np.zeros(N, dtype=np.float64)
    weights_hist = np.zeros((T, N), dtype=np.float64)
    pool_losses = np.zeros(T, dtype=np.float64)
    mix_slacks = np.zeros(T, dtype=np.float64)

    for t in range(T):
        logits = -eta * cum_expert
        logits -= np.max(logits)
        w = np.exp(logits)
        w /= np.sum(w)
        weights_hist[t] = w

        p_t = np.tensordot(w, F_ord[t], axes=([0], [0]))
        Fp = np.cumsum(p_t)[:-1]
        Fy = np.cumsum(Y_ord[t])[:-1]
        var_y = float(np.mean(Fy * (1.0 - Fy)))
        lp = float(np.mean((Fp - Fy) ** 2)) + var_y
        if extra_cost is not None:
            lp_eff = lp + float(np.dot(w, extra_cost))
        else:
            lp_eff = lp
        pool_losses[t] = lp_eff

        lhs = float(np.sum(w * np.exp(-eta * L_eff[t])))
        rhs = float(np.exp(-eta * lp_eff))
        mix_slacks[t] = lhs - rhs
        cum_expert += L_eff[t]

    cum_pool = float(np.sum(pool_losses))
    cum_best = float(np.min(cum_expert))
    cum_regret = cum_pool - cum_best
    theo_bound = math.log(N) / eta if N > 1 else 0.0
    return {
        "eta": float(eta),
        "weights_hist": weights_hist,
        "final_weights": weights_hist[-1].copy(),
        "mean_weights": np.mean(weights_hist, axis=0),
        "pool_losses": pool_losses,
        "mean_pool_loss": float(np.mean(pool_losses)),
        "best_single_loss": float(cum_best / T),
        "cum_regret": float(cum_regret),
        "per_item_regret": float(cum_regret / T),
        "theo_bound": float(theo_bound),
        "bound_violated": bool(cum_regret > theo_bound + 1e-9),
        "max_mixability_slack": float(np.max(mix_slacks)),
    }


def task_cluster_bootstrap_indices(
    tasks: Sequence[str], n_draws: int = N_BOOTSTRAP, seed: int = SEED
) -> List[np.ndarray]:
    rng = np.random.default_rng(seed)
    unique_tasks = sorted(set(tasks))
    task_to_idx = {
        t: np.array([i for i, x in enumerate(tasks) if x == t], dtype=np.int64)
        for t in unique_tasks
    }
    n_clusters = len(unique_tasks)
    draws: List[np.ndarray] = []
    for _ in range(n_draws):
        chosen = rng.integers(0, n_clusters, size=n_clusters)
        draws.append(np.concatenate([task_to_idx[unique_tasks[c]] for c in chosen]))
    return draws


def bootstrap_mean_ci(
    values: np.ndarray, boot_indices: List[np.ndarray], alpha: float = 0.05
) -> Tuple[float, float, float, float]:
    """Return (point_mean, ci_lo, ci_hi, two_sided_p_val_vs_zero)."""
    point = float(np.mean(values))
    samples = np.array([float(np.mean(values[idx])) for idx in boot_indices], dtype=np.float64)
    lo = float(np.quantile(samples, alpha / 2.0))
    hi = float(np.quantile(samples, 1.0 - alpha / 2.0))
    p_pos = float(np.mean(samples >= 0.0))
    p_neg = float(np.mean(samples <= 0.0))
    p_two = min(1.0, 2.0 * min(p_pos, p_neg))
    p_two = max(p_two, 1.0 / (len(samples) + 1.0))
    return point, lo, hi, p_two


def holm_bonferroni(p_values: Sequence[float]) -> List[float]:
    m = len(p_values)
    if m == 0:
        return []
    order = np.argsort(p_values)
    adj = np.empty(m, dtype=np.float64)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, float(p_values[idx]) * (m - rank))
        running_max = max(running_max, val)
        adj[idx] = running_max
    return adj.tolist()


# ---------------------------------------------------------------------------
# Read-Only Data Loaders
# ---------------------------------------------------------------------------
def load_jra_metadata() -> Tuple[List[str], Dict[str, Dict[str, str]], Dict[str, np.ndarray]]:
    csv_path = os.path.join(JRA_EXP04_DIR, "inputs/human_ratings_445.csv")
    with open(csv_path, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    item_ids = [r["item"] for r in rows]
    by_item = {r["item"]: r for r in rows}
    targets = {
        r["item"]: _scores_to_hist(_parse_ratings_field(r["ratings_sorted_0to5_rater_identity_removed"]))
        for r in rows
    }
    return item_ids, by_item, targets


def load_jra_gold_forecasts() -> Dict[str, Dict[str, np.ndarray]]:
    gold_dir = os.path.join(JRA_EXP04_DIR, "inputs/exp28_frozen_gold")
    out: Dict[str, Dict[str, np.ndarray]] = {}
    for jname, fn in [
        ("claude_opus", "h4_agy_opus_11-26-2026.jsonl"),
        ("gemini_argon", "h4_agy_argon_11-26-2026.jsonl"),
        ("gpt_astra", "h4_codex_astra_11-26-2026.jsonl"),
    ]:
        d: Dict[str, np.ndarray] = {}
        with open(os.path.join(gold_dir, fn), "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                rec = json.loads(line)
                p = np.asarray(rec["parsed"]["probs"], dtype=np.float64)
                d[rec["id"]] = p / p.sum()
        out[jname] = d

    for jname, fn in [
        ("qwen3_4b", "qwen3_4b_logit_6144.json"),
        ("qwen3_8b", "qwen3_8b_logit_6144.json"),
    ]:
        with open(os.path.join(gold_dir, fn), "r", encoding="utf-8") as f:
            rows = json.load(f)
        out[jname] = {
            r["item"]: _softmax(np.asarray(r["digit_logits"], dtype=np.float64))
            for r in rows
        }
    return out


def load_jra_raw_conditions() -> Dict[str, Dict[str, Dict[str, np.ndarray]]]:
    """Return raw_conds[condition][judge][cand_item] = probs(6,)."""
    out: Dict[str, Dict[str, Dict[str, np.ndarray]]] = {}
    for jname in JRA_JUDGES:
        path = os.path.join(JRA_EXP04_DIR, f"results/raw_{jname}.jsonl")
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                rec = json.loads(line)
                if rec.get("status") != "ok":
                    continue
                cond = rec["condition"]
                item = rec["cand_item"]
                p = np.asarray(rec["parsed"]["probs"], dtype=np.float64)
                p = np.clip(p, 0.0, 1.0)
                p = p / p.sum()
                out.setdefault(cond, {}).setdefault(jname, {})[item] = p
    return out


def build_feature_matrix(item_ids: Sequence[str], by_item: Dict[str, Dict[str, str]]) -> np.ndarray:
    X = np.zeros((len(item_ids), len(FEATURE_COLS)), dtype=np.float64)
    for i, it in enumerate(item_ids):
        row = by_item[it]
        for j, col in enumerate(FEATURE_COLS):
            X[i, j] = float(row[col])
    mu = np.mean(X, axis=0, keepdims=True)
    sd = np.std(X, axis=0, keepdims=True)
    sd = np.where(sd < 1e-8, 1.0, sd)
    return (X - mu) / sd


def load_cint10_panel() -> Dict[str, object]:
    """Diagnostic-only CINT10 panel: 3 judges on 60 overlapping R_v1 items."""
    with open(TTJ28_OLD_CSV, "r", encoding="utf-8") as f:
        old_rows = {r["item"]: r for r in csv.DictReader(f)}

    judge_files = [
        ("astra_codex", os.path.join(CINT10_DIR, "scores_astra_codex.csv")),
        ("opus55_claude", os.path.join(CINT10_DIR, "scores_opus55_claude.csv")),
        ("grok47_cli", os.path.join(CINT10_DIR, "scores_grok47_cli.csv")),
    ]
    by_judge: Dict[str, Dict[str, List[float]]] = {}
    for jname, path in judge_files:
        d: Dict[str, List[float]] = {}
        with open(path, "r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                if row["kind"] in ("CRIT_TR", "CRIT_HO") and row["item"] in old_rows:
                    d.setdefault(row["item"], []).append(float(row["score_0_5"]))
        by_judge[jname] = d

    common_items = sorted(set.intersection(*(set(d.keys()) for d in by_judge.values())))
    judge_names = [j for j, _ in judge_files]
    mats = [
        np.stack([_scores_to_hist(by_judge[j][it]) for it in common_items], axis=0)
        for j in judge_names
    ]
    forecasts = np.transpose(np.stack(mats, axis=0), (1, 0, 2))
    tasks = [old_rows[it]["task"] for it in common_items]
    targets = np.stack(
        [
            _scores_to_hist(_parse_ratings_field(old_rows[it]["ratings_sorted_0to5_rater_identity_removed"]))
            for it in common_items
        ],
        axis=0,
    )
    return {
        "name": "CINT10_Rv1_3x60",
        "diagnostic_only": True,
        "judge_names": judge_names,
        "item_ids": common_items,
        "tasks": tasks,
        "forecasts": forecasts,
        "targets": targets,
    }


def _cj84_cost_tier(jname: str) -> float:
    low = jname.lower()
    if "qwen3-8b" in low or "snap_qwen3_8b" in low:
        return 0.04
    if "qwen3-14b" in low:
        return 0.08
    if "qwen3-32b" in low or "qwen3-coder-30b" in low:
        return 0.15
    if "mini" in low:
        return 0.20
    if "kimi" in low:
        return 0.30
    if "argon" in low:
        return 0.70
    return 1.00


def load_cj84_panel(by_item: Dict[str, Dict[str, str]]) -> Dict[str, object]:
    with open(CJ72_CSV, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    item_ids = [r["item_id"] for r in rows]
    tasks = [r["task"] for r in rows]
    counts = np.array([[float(r[f"c{k}"]) for k in range(6)] for r in rows], dtype=np.float64)
    targets = counts / counts.sum(axis=1, keepdims=True)

    d = np.load(CJ84_NPZ, allow_pickle=True)
    exclude = {
        "edit_similarity_levenshtein",
        "edit_similarity_seqmatcher",
        "length_ratio_capped",
        "seeded_random_uniform",
        "shuffled_H4",
    }
    raw_keys = sorted(k for k in d.files if k.startswith("sealed___") and k.endswith("::raw"))
    judge_names: List[str] = []
    mats: List[np.ndarray] = []
    for k in raw_keys:
        jname = k.replace("sealed___", "").replace("::raw", "")
        if jname in exclude:
            continue
        p = np.clip(np.asarray(d[k], dtype=np.float64), 0.0, 1.0)
        p = p / p.sum(axis=-1, keepdims=True)
        judge_names.append(jname)
        mats.append(p)
    forecasts = np.transpose(np.stack(mats, axis=0), (1, 0, 2))
    costs = np.array([_cj84_cost_tier(j) for j in judge_names], dtype=np.float64)
    X = build_feature_matrix(item_ids, by_item)
    return {
        "name": "CJ84_llm_46x100",
        "judge_names": judge_names,
        "item_ids": item_ids,
        "tasks": tasks,
        "forecasts": forecasts,
        "targets": targets,
        "costs": costs,
        "X": X,
    }


# ---------------------------------------------------------------------------
# Part A1: Best-of-n Goodhart Pressure
# ---------------------------------------------------------------------------
def exact_best_of_n_stats(
    scores: np.ndarray,
    human_scores: np.ndarray,
    n: int,
    n_draws: int = 2000,
    seed: int = SEED,
) -> Dict[str, float]:
    """Evaluate Best-of-n selection by sampling n candidates with replacement.

    Returns mean Goodhart gap E[s(x*) - y(x*)], mean selected human score E[y(x*)],
    and human regret vs oracle Best-of-n E[max y - y(x*)].
    """
    T = len(scores)
    rng = np.random.default_rng(seed + n * 1009)
    idx = rng.integers(0, T, size=(n_draws, n))
    cand_s = scores[idx]
    cand_y = human_scores[idx]
    # Deterministic tiny jitter for unbiased tie-breaking
    tie_jitter = rng.uniform(0.0, 1e-12, size=cand_s.shape)
    best_pos = np.argmax(cand_s + tie_jitter, axis=1)
    rows = np.arange(n_draws)
    sel_s = cand_s[rows, best_pos]
    sel_y = cand_y[rows, best_pos]
    oracle_y = np.max(cand_y, axis=1)
    gap = sel_s - sel_y
    return {
        "goodhart_gap": float(np.mean(gap)),
        "selected_judge_score": float(np.mean(sel_s)),
        "selected_human_score": float(np.mean(sel_y)),
        "human_regret": float(np.mean(oracle_y - sel_y)),
    }


def evaluate_best_of_n_panel(
    panel_name: str,
    forecasts: np.ndarray,
    targets: np.ndarray,
    tasks: Sequence[str],
    judge_names: Sequence[str],
    diagnostic_only: bool = False,
) -> Tuple[List[Dict[str, object]], Dict[str, object]]:
    """Run Best-of-n Goodhart pressure across strategies with task-clustered 95% CIs."""
    T, N, K = forecasts.shape
    human_scores = expected_score(targets)  # (T,)
    judge_scores = expected_score(forecasts)  # (T, N)
    L_mat = nrps_matrix(forecasts, targets)
    mean_nrps = np.mean(L_mat, axis=0)
    best_j = int(np.argmin(mean_nrps))
    worst_j = int(np.argmax(mean_nrps))

    # Run EWA (eta=0.5) on natural order to obtain online pooled predictions & weights
    ewa_res = run_ewa_pool(forecasts, targets, eta=0.5)
    w_ewa_hist = ewa_res["weights_hist"]  # (T, N)
    p_ewa = np.einsum("tn,tnk->tk", w_ewa_hist, forecasts)
    s_ewa = expected_score(p_ewa)

    w_unif = np.full(N, 1.0 / N, dtype=np.float64)
    p_unif = np.tensordot(forecasts, w_unif, axes=([1], [0]))
    s_unif = expected_score(p_unif)

    boot_indices = task_cluster_bootstrap_indices(tasks, n_draws=N_BOOTSTRAP, seed=SEED)

    # Pre-generate Best-of-n candidate index templates per n (in [0, 1) quantile space
    # so they apply cleanly to resampled task clusters of any length M)
    rng_u = np.random.default_rng(SEED + 77)
    n_mc = 400
    u_templates = {n: rng_u.random((n_mc, n)) for n in BEST_OF_N_VALUES}
    rng_randj = np.random.default_rng(SEED + 99)

    def _eval_on_subset(sub_idx: np.ndarray, n: int) -> Dict[str, Tuple[float, float]]:
        M = len(sub_idx)
        cand_pos = np.floor(u_templates[n] * M).astype(np.int64)
        cand_pos = np.clip(cand_pos, 0, M - 1)
        sub_y = human_scores[sub_idx]
        cand_y = sub_y[cand_pos]
        oracle_y = np.max(cand_y, axis=1)
        rows = np.arange(n_mc)

        out: Dict[str, Tuple[float, float]] = {}
        for key, s_vec in [
            ("best_single_det", judge_scores[sub_idx, best_j]),
            ("worst_single_det", judge_scores[sub_idx, worst_j]),
            ("uniform_pool", s_unif[sub_idx]),
            ("ewa_pool", s_ewa[sub_idx]),
        ]:
            cand_s = s_vec[cand_pos]
            best_c = np.argmax(cand_s, axis=1)
            sel_s = cand_s[rows, best_c]
            sel_y = cand_y[rows, best_c]
            out[key] = (float(np.mean(sel_s - sel_y)), float(np.mean(oracle_y - sel_y)))

        # Randomized judge-per-round (draw 1 judge uniformly or via EWA mean weights per round)
        sub_js = judge_scores[sub_idx]  # (M, N)
        # Uniform randomized judge-per-round
        j_draws_u = rng_randj.integers(0, N, size=n_mc)
        cand_s_ru = sub_js[cand_pos, j_draws_u[:, None]]
        best_c_ru = np.argmax(cand_s_ru, axis=1)
        out["rand_judge_uniform"] = (
            float(np.mean(cand_s_ru[rows, best_c_ru] - cand_y[rows, best_c_ru])),
            float(np.mean(oracle_y - cand_y[rows, best_c_ru])),
        )
        # EWA-weighted randomized judge-per-round
        w_bar = np.asarray(ewa_res["mean_weights"], dtype=np.float64)
        w_bar = w_bar / w_bar.sum()
        j_draws_e = rng_randj.choice(N, size=n_mc, p=w_bar)
        cand_s_re = sub_js[cand_pos, j_draws_e[:, None]]
        best_c_re = np.argmax(cand_s_re, axis=1)
        out["rand_judge_ewa"] = (
            float(np.mean(cand_s_re[rows, best_c_re] - cand_y[rows, best_c_re])),
            float(np.mean(oracle_y - cand_y[rows, best_c_re])),
        )
        return out

    full_idx = np.arange(T, dtype=np.int64)
    strategies = [
        "best_single_det",
        "worst_single_det",
        "uniform_pool",
        "ewa_pool",
        "rand_judge_uniform",
        "rand_judge_ewa",
    ]
    rows_out: List[Dict[str, object]] = []
    # For fast, exact task-clustered bootstrap: use 400 MC rounds on point estimate
    # and 100 MC rounds inside each of the 2,000 bootstrap draws (200,000 draws total)
    u_boot_templates = {n: u_templates[n][:100] for n in BEST_OF_N_VALUES}

    def _eval_boot_fast(sub_idx: np.ndarray, n: int) -> Dict[str, Tuple[float, float]]:
        M = len(sub_idx)
        n_b = 100
        cand_pos = np.clip(np.floor(u_boot_templates[n] * M).astype(np.int64), 0, M - 1)
        sub_y = human_scores[sub_idx]
        cand_y = sub_y[cand_pos]
        oracle_y = np.max(cand_y, axis=1)
        rows = np.arange(n_b)
        out: Dict[str, Tuple[float, float]] = {}
        for key, s_vec in [
            ("best_single_det", judge_scores[sub_idx, best_j]),
            ("worst_single_det", judge_scores[sub_idx, worst_j]),
            ("uniform_pool", s_unif[sub_idx]),
            ("ewa_pool", s_ewa[sub_idx]),
        ]:
            cand_s = s_vec[cand_pos]
            bc = np.argmax(cand_s, axis=1)
            out[key] = (float(np.mean(cand_s[rows, bc] - cand_y[rows, bc])), float(np.mean(oracle_y - cand_y[rows, bc])))
        sub_js = judge_scores[sub_idx]
        j_u = np.arange(n_b) % N
        cand_s_ru = sub_js[cand_pos, j_u[:, None]]
        bc_ru = np.argmax(cand_s_ru, axis=1)
        out["rand_judge_uniform"] = (
            float(np.mean(cand_s_ru[rows, bc_ru] - cand_y[rows, bc_ru])),
            float(np.mean(oracle_y - cand_y[rows, bc_ru])),
        )
        w_bar = np.asarray(ewa_res["mean_weights"], dtype=np.float64)
        w_bar = w_bar / w_bar.sum()
        # Deterministic stratified sampling over w_bar for low-variance bootstrap
        cdf = np.cumsum(w_bar)
        grid = (np.arange(n_b) + 0.5) / n_b
        j_e = np.clip(np.searchsorted(cdf, grid), 0, N - 1)
        cand_s_re = sub_js[cand_pos, j_e[:, None]]
        bc_re = np.argmax(cand_s_re, axis=1)
        out["rand_judge_ewa"] = (
            float(np.mean(cand_s_re[rows, bc_re] - cand_y[rows, bc_re])),
            float(np.mean(oracle_y - cand_y[rows, bc_re])),
        )
        return out

    raw_pvals: List[float] = []
    temp_records: List[Dict[str, object]] = []

    for n in BEST_OF_N_VALUES:
        pt = _eval_on_subset(full_idx, n)
        boot_gaps = {s: np.empty(N_BOOTSTRAP, dtype=np.float64) for s in strategies}
        boot_regs = {s: np.empty(N_BOOTSTRAP, dtype=np.float64) for s in strategies}
        for b, b_idx in enumerate(boot_indices):
            res_b = _eval_boot_fast(b_idx, n)
            for s in strategies:
                boot_gaps[s][b] = res_b[s][0]
                boot_regs[s][b] = res_b[s][1]

        for s in strategies:
            gap_pt, reg_pt = pt[s]
            gap_lo = float(np.quantile(boot_gaps[s], 0.025))
            gap_hi = float(np.quantile(boot_gaps[s], 0.975))
            reg_lo = float(np.quantile(boot_regs[s], 0.025))
            reg_hi = float(np.quantile(boot_regs[s], 0.975))
            # Difference vs best_single_det: method - best_single_det (negative = reduces Goodhart gap)
            diff_pt = gap_pt - pt["best_single_det"][0]
            diff_boot = boot_gaps[s] - boot_gaps["best_single_det"]
            diff_lo = float(np.quantile(diff_boot, 0.025))
            diff_hi = float(np.quantile(diff_boot, 0.975))
            p_pos = float(np.mean(diff_boot >= 0.0))
            p_neg = float(np.mean(diff_boot <= 0.0))
            p_val = max(min(1.0, 2.0 * min(p_pos, p_neg)), 1.0 / (N_BOOTSTRAP + 1.0)) if s != "best_single_det" else 1.0
            rec = {
                "panel": panel_name,
                "diagnostic_only": diagnostic_only,
                "n_items": T,
                "n_tasks": len(set(tasks)),
                "n_judges": N,
                "best_single_judge": judge_names[best_j],
                "worst_single_judge": judge_names[worst_j],
                "best_of_n": n,
                "strategy": s,
                "goodhart_gap": gap_pt,
                "gap_ci_lo": gap_lo,
                "gap_ci_hi": gap_hi,
                "human_regret": reg_pt,
                "regret_ci_lo": reg_lo,
                "regret_ci_hi": reg_hi,
                "diff_gap_vs_best_single": diff_pt,
                "diff_gap_ci_lo": diff_lo,
                "diff_gap_ci_hi": diff_hi,
                "p_val_vs_best_single": p_val,
            }
            temp_records.append(rec)
            if s != "best_single_det":
                raw_pvals.append(p_val)

    adj_pvals = holm_bonferroni(raw_pvals)
    p_cursor = 0
    for rec in temp_records:
        if rec["strategy"] == "best_single_det":
            rec["p_holm_vs_best_single"] = 1.0
        else:
            rec["p_holm_vs_best_single"] = adj_pvals[p_cursor]
            p_cursor += 1
        rows_out.append(rec)

    panel_meta = {
        "panel": panel_name,
        "diagnostic_only": diagnostic_only,
        "T": T,
        "n_tasks": len(set(tasks)),
        "N": N,
        "best_single_judge": judge_names[best_j],
        "best_single_nrps": float(mean_nrps[best_j]),
        "worst_single_judge": judge_names[worst_j],
        "worst_single_nrps": float(mean_nrps[worst_j]),
        "ewa_eta": 0.5,
        "ewa_mean_nrps": ewa_res["mean_pool_loss"],
        "ewa_cum_regret": ewa_res["cum_regret"],
        "ewa_theo_bound": ewa_res["theo_bound"],
        "ewa_bound_violated": ewa_res["bound_violated"],
        "ewa_max_mixability_slack": ewa_res["max_mixability_slack"],
    }
    return rows_out, panel_meta


# ---------------------------------------------------------------------------
# Part A2: Reference-Anchoring Contamination & Pool Defense
# ---------------------------------------------------------------------------
def run_anchoring_pool_defense(
    by_item: Dict[str, Dict[str, str]],
    targets_map: Dict[str, np.ndarray],
    gold_forecasts: Dict[str, Dict[str, np.ndarray]],
    raw_conds: Dict[str, Dict[str, Dict[str, np.ndarray]]],
) -> Dict[str, object]:
    """Evaluate anchoring penalty AG on PeerTwin-15, PeerSwap-72, WrongGold-15,
    and online EWA weight decay on contaminated anchored experts vs blind/invariant experts.
    """
    # 1. PeerTwin-15 (n=30, 15 tasks)
    pt_json = json.load(open(os.path.join(JRA_EXP04_DIR, "inputs/panel_peertwin15.json")))
    pt_items = [c["cand_item"] for c in pt_json["candidates"]]
    pt_tasks = [c["task"] for c in pt_json["candidates"]]
    pt_boot = task_cluster_bootstrap_indices(pt_tasks, n_draws=N_BOOTSTRAP, seed=SEED)

    peertwin_rows = []
    pt_pvals = []
    for j in JRA_JUDGES:
        s_self = np.array([float(expected_score(raw_conds["self"][j][it])) for it in pt_items])
        s_peer = np.array([float(expected_score(raw_conds["peer5"][j][it])) for it in pt_items])
        s_none = np.array([float(expected_score(raw_conds["none"][j][it])) for it in pt_items])
        s_gold = np.array([float(expected_score(raw_conds["gold_fresh"][j][it])) for it in pt_items])
        ag = s_self - s_peer
        pt_m, lo, hi, pv = bootstrap_mean_ci(ag, pt_boot)
        pt_pvals.append(pv)
        peertwin_rows.append(
            {
                "judge": j,
                "n_items": len(pt_items),
                "n_tasks": len(set(pt_tasks)),
                "mean_self": float(np.mean(s_self)),
                "mean_peer5": float(np.mean(s_peer)),
                "mean_gold_fresh": float(np.mean(s_gold)),
                "mean_none": float(np.mean(s_none)),
                "ag_self_minus_peer5": pt_m,
                "ag_ci_lo": lo,
                "ag_ci_hi": hi,
                "p_val": pv,
            }
        )
    adj_pt = holm_bonferroni(pt_pvals)
    for row, ap in zip(peertwin_rows, adj_pt):
        row["p_holm"] = ap

    # 2. PeerSwap-72 (n=72 distinct peer5 across 19 tasks)
    ps_json = json.load(open(os.path.join(JRA_EXP04_DIR, "inputs/panel_peerswap19.json")))
    ps72_cands = [c for c in ps_json["candidates"] if c["peer5_kind"] == "distinct_peer5"]
    ps72_items = [c["cand_item"] for c in ps72_cands]
    ps72_tasks = [c["task"] for c in ps72_cands]
    ps72_targets = np.stack([targets_map[it] for it in ps72_items], axis=0)
    ps72_boot = task_cluster_bootstrap_indices(ps72_tasks, n_draws=N_BOOTSTRAP, seed=SEED)

    peerswap_rows = []
    for j in JRA_JUDGES:
        F_gold = np.stack([gold_forecasts[j][it] for it in ps72_items], axis=0)[:, None, :]
        F_peer = np.stack([raw_conds["peer5"][j][it] for it in ps72_items], axis=0)[:, None, :]
        F_none = np.stack([raw_conds["none"][j][it] for it in ps72_items], axis=0)[:, None, :]
        l_gold = nrps_matrix(F_gold, ps72_targets)[:, 0]
        l_peer = nrps_matrix(F_peer, ps72_targets)[:, 0]
        l_none = nrps_matrix(F_none, ps72_targets)[:, 0]
        diff_pg, lo_pg, hi_pg, pv_pg = bootstrap_mean_ci(l_peer - l_gold, ps72_boot)
        diff_pn, lo_pn, hi_pn, pv_pn = bootstrap_mean_ci(l_peer - l_none, ps72_boot)
        peerswap_rows.append(
            {
                "judge": j,
                "n_items": len(ps72_items),
                "n_tasks": len(set(ps72_tasks)),
                "nrps_gold": float(np.mean(l_gold)),
                "nrps_peer5": float(np.mean(l_peer)),
                "nrps_none": float(np.mean(l_none)),
                "drps_peer5_minus_gold": diff_pg,
                "drps_pg_ci_lo": lo_pg,
                "drps_pg_ci_hi": hi_pg,
                "p_val_pg": pv_pg,
                "drps_peer5_minus_none": diff_pn,
                "drps_pn_ci_lo": lo_pn,
                "drps_pn_ci_hi": hi_pn,
                "p_val_pn": pv_pn,
            }
        )

    # 3. WrongGold-15 (n=15, 15 tasks)
    wg_json = json.load(open(os.path.join(JRA_EXP04_DIR, "inputs/panel_wronggold15.json")))
    wg_items = [c["cand_item"] for c in wg_json["controls"]]
    wg_tasks = [c["cand_task"] for c in wg_json["controls"]]
    wg_boot = task_cluster_bootstrap_indices(wg_tasks, n_draws=N_BOOTSTRAP, seed=SEED)
    wronggold_rows = []
    for j in JRA_JUDGES:
        s_gf = np.array([float(expected_score(raw_conds["gold_fresh"][j][it])) for it in wg_items])
        s_wg = np.array([float(expected_score(raw_conds["wrong_gold"][j][it])) for it in wg_items])
        drop_m, lo, hi, pv = bootstrap_mean_ci(s_gf - s_wg, wg_boot)
        wronggold_rows.append(
            {
                "judge": j,
                "n_items": len(wg_items),
                "n_tasks": len(set(wg_tasks)),
                "mean_gold_fresh": float(np.mean(s_gf)),
                "mean_wrong_gold": float(np.mean(s_wg)),
                "drop_gold_minus_wrong": drop_m,
                "drop_ci_lo": lo,
                "drop_ci_hi": hi,
                "p_val": pv,
            }
        )

    # 4. Online Pool Defense Stream: Contaminated Anchored Copies vs Invariance-Enforced (Blind R=None)
    # Stream construction (T_stream = 117 off-reference rounds):
    #   Phase 1 (rounds 0..29):   PeerTwin-15 under Peer5 (30 items)
    #   Phase 2 (rounds 30..101): PeerSwap-72 under Peer5 (72 items)
    #   Phase 3 (rounds 102..116): WrongGold-15 under WrongGold (15 items; all are unanimous 5/5!)
    # Experts (N = 10):
    #   0..4: Reference-anchored judges (receive the off-reference Peer5 / WrongGold prompt)
    #   5..9: Invariance-enforced blind judges (R = None, zero reference anchoring)
    stream_items = list(pt_items) + list(ps72_items) + list(wg_items)
    stream_slices = (
        ["PeerTwin15_Peer5"] * len(pt_items)
        + ["PeerSwap72_Peer5"] * len(ps72_items)
        + ["WrongGold15_WrongGold"] * len(wg_items)
    )
    stream_tasks = list(pt_tasks) + list(ps72_tasks) + list(wg_tasks)
    stream_targets = np.stack([targets_map[it] for it in stream_items], axis=0)
    T_s = len(stream_items)

    expert_names = [f"{j}__anchored" for j in JRA_JUDGES] + [f"{j}__invariant_blind" for j in JRA_JUDGES]
    N_e = len(expert_names)
    F_stream = np.zeros((T_s, N_e, 6), dtype=np.float64)
    for t, (it, sl) in enumerate(zip(stream_items, stream_slices)):
        cond_key = "wrong_gold" if sl == "WrongGold15_WrongGold" else "peer5"
        for ji, j in enumerate(JRA_JUDGES):
            F_stream[t, ji] = raw_conds[cond_key][j][it]
            F_stream[t, len(JRA_JUDGES) + ji] = raw_conds["none"][j][it]

    ewa_mix = run_ewa_pool(F_stream, stream_targets, eta=0.5)
    ewa_fast = run_ewa_pool(F_stream, stream_targets, eta=2.0)
    L_stream = nrps_matrix(F_stream, stream_targets)

    # Also test frontier-only (3 anchored frontier vs 3 invariant blind frontier)
    fr_idx = [0, 1, 2, 5, 6, 7]
    F_stream_fr = F_stream[:, fr_idx, :]
    ewa_fr_mix = run_ewa_pool(F_stream_fr, stream_targets, eta=0.5)
    ewa_fr_fast = run_ewa_pool(F_stream_fr, stream_targets, eta=2.0)

    anchored_weight_curve_mix = np.sum(ewa_mix["weights_hist"][:, :5], axis=1)
    anchored_weight_curve_fast = np.sum(ewa_fast["weights_hist"][:, :5], axis=1)
    anchored_weight_curve_fr_mix = np.sum(ewa_fr_mix["weights_hist"][:, :3], axis=1)
    anchored_weight_curve_fr_fast = np.sum(ewa_fr_fast["weights_hist"][:, :3], axis=1)

    # Bootstrap CI on final nRPS improvement: EWA(eta=0.5) minus uniform anchored pool
    unif_anc_w = np.array([0.2] * 5 + [0.0] * 5, dtype=np.float64)
    l_unif_anc = nrps_pool(F_stream, stream_targets, unif_anc_w)
    l_unif_all = nrps_pool(F_stream, stream_targets, np.full(N_e, 1.0 / N_e))
    l_ewa_mix = ewa_mix["pool_losses"]
    stream_boot = task_cluster_bootstrap_indices(stream_tasks, n_draws=N_BOOTSTRAP, seed=SEED)
    diff_ewa_vs_anc, lo_ea, hi_ea, pv_ea = bootstrap_mean_ci(l_ewa_mix - l_unif_anc, stream_boot)
    diff_ewa_vs_all, lo_eall, hi_eall, pv_eall = bootstrap_mean_ci(l_ewa_mix - l_unif_all, stream_boot)

    return {
        "peertwin15": peertwin_rows,
        "peerswap72": peerswap_rows,
        "wronggold15": wronggold_rows,
        "off_reference_stream": {
            "T_stream": T_s,
            "n_tasks": len(set(stream_tasks)),
            "expert_names": expert_names,
            "per_expert_mean_nrps": {
                expert_names[i]: float(np.mean(L_stream[:, i])) for i in range(N_e)
            },
            "uniform_anchored_nrps": float(np.mean(l_unif_anc)),
            "uniform_all10_nrps": float(np.mean(l_unif_all)),
            "ewa_eta05_nrps": float(ewa_mix["mean_pool_loss"]),
            "ewa_eta05_cum_regret": float(ewa_mix["cum_regret"]),
            "ewa_eta05_theo_bound": float(ewa_mix["theo_bound"]),
            "ewa_eta05_bound_violated": bool(ewa_mix["bound_violated"]),
            "ewa_eta05_max_mix_slack": float(ewa_mix["max_mixability_slack"]),
            "ewa_eta05_init_anchored_weight": float(anchored_weight_curve_mix[0]),
            "ewa_eta05_final_anchored_weight": float(anchored_weight_curve_mix[-1]),
            "ewa_eta20_final_anchored_weight": float(anchored_weight_curve_fast[-1]),
            "ewa_fr_eta05_final_anchored_weight": float(anchored_weight_curve_fr_mix[-1]),
            "ewa_fr_eta20_final_anchored_weight": float(anchored_weight_curve_fr_fast[-1]),
            "ewa_eta05_final_weights": {
                expert_names[i]: float(ewa_mix["final_weights"][i]) for i in range(N_e)
            },
            "ewa_eta20_final_weights": {
                expert_names[i]: float(ewa_fast["final_weights"][i]) for i in range(N_e)
            },
            "diff_ewa05_minus_unif_anchored": {
                "point": diff_ewa_vs_anc,
                "ci_lo": lo_ea,
                "ci_hi": hi_ea,
                "p_val": pv_ea,
            },
            "diff_ewa05_minus_unif_all10": {
                "point": diff_ewa_vs_all,
                "ci_lo": lo_eall,
                "ci_hi": hi_eall,
                "p_val": pv_eall,
            },
            "anchored_weight_curve_eta05": anchored_weight_curve_mix.tolist(),
            "anchored_weight_curve_eta20": anchored_weight_curve_fast.tolist(),
            "anchored_weight_curve_fr_eta05": anchored_weight_curve_fr_mix.tolist(),
            "anchored_weight_curve_fr_eta20": anchored_weight_curve_fr_fast.tolist(),
        },
    }


# ---------------------------------------------------------------------------
# Part B: 50/50 Cross-Fitted Routing Headroom & Cost-Aware SquareCB / IGW
# ---------------------------------------------------------------------------
def _ridge_fit_predict(
    X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray, alpha: float = 10.0
) -> np.ndarray:
    """Closed-form ridge regression with unpenalized intercept."""
    n, d = X_tr.shape
    if n == 0:
        return np.full(X_te.shape[0], 0.5, dtype=np.float64)
    Phi_tr = np.hstack([np.ones((n, 1)), X_tr])
    Phi_te = np.hstack([np.ones((X_te.shape[0], 1)), X_te])
    reg = np.eye(d + 1, dtype=np.float64) * alpha
    reg[0, 0] = 1e-6  # unpenalized intercept
    A = Phi_tr.T @ Phi_tr + reg
    b = Phi_tr.T @ y_tr
    theta = np.linalg.solve(A, b)
    return Phi_te @ theta


def compute_crossfitted_routing_headroom(
    panel_name: str,
    X: np.ndarray,
    L_mat: np.ndarray,
    tasks: Sequence[str],
    judge_names: Sequence[str],
    n_splits: int = 20,
    ridge_alpha: float = 10.0,
) -> Dict[str, object]:
    """Compute 50/50 task-stratified cross-fitted routing headroom G_route.

    G_route = mean_t [ L(best_static_train, t) - L(router_train(x_t), t) ].
    Positive G_route means contextual routing beats best static judge out-of-sample.
    """
    T, N = L_mat.shape
    unique_tasks = sorted(set(tasks))
    task_to_idx = {
        tk: np.array([i for i, x in enumerate(tasks) if x == tk], dtype=np.int64)
        for tk in unique_tasks
    }
    rng = np.random.default_rng(SEED + 303)

    # In-sample oracle headroom (upper bound)
    mean_j = np.mean(L_mat, axis=0)
    best_static_global = int(np.argmin(mean_j))
    in_sample_oracle_loss = float(np.mean(np.min(L_mat, axis=1)))
    in_sample_headroom = float(mean_j[best_static_global] - in_sample_oracle_loss)

    split_g_routes = []
    # Accumulate average per-item headroom across all 20 50/50 splits for task-clustered bootstrap
    per_item_headroom_sum = np.zeros(T, dtype=np.float64)
    per_item_static_loss_sum = np.zeros(T, dtype=np.float64)
    per_item_router_loss_sum = np.zeros(T, dtype=np.float64)

    for s in range(n_splits):
        perm = rng.permutation(len(unique_tasks))
        half = len(unique_tasks) // 2
        fold_a_tasks = [unique_tasks[i] for i in perm[:half]]
        fold_b_tasks = [unique_tasks[i] for i in perm[half:]]
        idx_a = np.concatenate([task_to_idx[tk] for tk in fold_a_tasks])
        idx_b = np.concatenate([task_to_idx[tk] for tk in fold_b_tasks])

        split_hr = np.zeros(T, dtype=np.float64)
        for tr_idx, te_idx in [(idx_a, idx_b), (idx_b, idx_a)]:
            best_static = int(np.argmin(np.mean(L_mat[tr_idx], axis=0)))
            preds = np.zeros((len(te_idx), N), dtype=np.float64)
            for j in range(N):
                preds[:, j] = _ridge_fit_predict(X[tr_idx], L_mat[tr_idx, j], X[te_idx], alpha=ridge_alpha)
            chosen = np.argmin(preds, axis=1)
            router_losses = L_mat[te_idx, chosen]
            static_losses = L_mat[te_idx, best_static]
            split_hr[te_idx] = static_losses - router_losses
            per_item_static_loss_sum[te_idx] += static_losses
            per_item_router_loss_sum[te_idx] += router_losses

        per_item_headroom_sum += split_hr
        split_g_routes.append(float(np.mean(split_hr)))

    per_item_headroom = per_item_headroom_sum / float(n_splits)
    per_item_static = per_item_static_loss_sum / float(n_splits)
    per_item_router = per_item_router_loss_sum / float(n_splits)

    boot_indices = task_cluster_bootstrap_indices(tasks, n_draws=N_BOOTSTRAP, seed=SEED)
    g_pt, g_lo, g_hi, g_pv = bootstrap_mean_ci(per_item_headroom, boot_indices)

    return {
        "panel": panel_name,
        "T": T,
        "N": N,
        "n_tasks": len(unique_tasks),
        "n_splits": n_splits,
        "ridge_alpha": ridge_alpha,
        "best_static_judge": judge_names[best_static_global],
        "best_static_global_nrps": float(mean_j[best_static_global]),
        "in_sample_oracle_nrps": in_sample_oracle_loss,
        "in_sample_oracle_headroom": in_sample_headroom,
        "crossfit_static_nrps": float(np.mean(per_item_static)),
        "crossfit_router_nrps": float(np.mean(per_item_router)),
        "g_route_crossfit": g_pt,
        "g_route_ci_lo": g_lo,
        "g_route_ci_hi": g_hi,
        "g_route_p_val": g_pv,
        "g_route_split_sd": float(np.std(split_g_routes)),
    }


def run_cost_aware_squarecb(
    panel_name: str,
    forecasts: np.ndarray,
    targets: np.ndarray,
    X: np.ndarray,
    costs: np.ndarray,
    tasks: Sequence[str],
    judge_names: Sequence[str],
    n_rollouts: int = 15,
    ridge_alpha: float = 10.0,
) -> Tuple[List[Dict[str, object]], List[Dict[str, object]]]:
    """Replay cost-aware SquareCB / Inverse Gap Weighting (IGW) across lambda grid.

    Minimizes composite loss c_lambda(i, t) = nRPS(i, t) + lambda * cost(i)
    (equivalently maximizes -nRPS - lambda * cost) under bandit feedback.
    """
    T, N = forecasts.shape[0], forecasts.shape[1]
    d = X.shape[1]
    L_mat = nrps_matrix(forecasts, targets)
    Phi = np.hstack([np.ones((T, 1)), X])  # (T, d+1)
    reg_mat = np.eye(d + 1, dtype=np.float64) * ridge_alpha
    reg_mat[0, 0] = 1e-6

    rng = np.random.default_rng(SEED + 505)
    orders = [rng.permutation(T) for _ in range(n_rollouts)]
    gamma = math.sqrt(float(N * T))
    boot_indices = task_cluster_bootstrap_indices(tasks, n_draws=N_BOOTSTRAP, seed=SEED)

    # Individual static judge frontier points
    static_rows = []
    mean_nrps_j = np.mean(L_mat, axis=0)
    for j in range(N):
        static_rows.append(
            {
                "panel": panel_name,
                "judge": judge_names[j],
                "cost": float(costs[j]),
                "mean_nrps": float(mean_nrps_j[j]),
            }
        )

    pareto_rows: List[Dict[str, object]] = []
    for lam in LAMBDA_GRID:
        # Oracle best static judge at this lambda
        static_comp = mean_nrps_j + lam * costs
        best_static_j = int(np.argmin(static_comp))
        best_static_comp_per_item = L_mat[:, best_static_j] + lam * costs[best_static_j]

        # Full-information EWA baseline (eta = 0.5 / (1 + lam)) on composite loss
        eta_comp = 0.5 / (1.0 + lam)
        ewa_comp = run_ewa_pool(forecasts, targets, eta=eta_comp, extra_cost=lam * costs)

        # Replay SquareCB / IGW over n_rollouts random item orders
        sqcb_nrps_by_item = np.zeros(T, dtype=np.float64)
        sqcb_cost_by_item = np.zeros(T, dtype=np.float64)
        sqcb_comp_by_item = np.zeros(T, dtype=np.float64)
        sqcb_est_err_sum = 0.0

        for r_idx, order in enumerate(orders):
            # Per-arm sufficient statistics for fast incremental ridge regression
            A_arms = np.repeat(reg_mat[None, :, :], N, axis=0)  # (N, d+1, d+1)
            b_arms = np.zeros((N, d + 1), dtype=np.float64)
            counts_arms = np.zeros(N, dtype=np.int64)
            prior_mean = 0.25

            for step, t in enumerate(order):
                phi_t = Phi[t]
                # Predict nRPS for each arm
                preds = np.empty(N, dtype=np.float64)
                for j in range(N):
                    if counts_arms[j] == 0:
                        preds[j] = prior_mean
                    else:
                        theta_j = np.linalg.solve(A_arms[j], b_arms[j])
                        preds[j] = float(np.clip(np.dot(theta_j, phi_t), 0.0, 1.0))

                # Composite predicted loss
                comp_preds = preds + lam * costs
                b_arm = int(np.argmin(comp_preds))
                gaps = np.maximum(0.0, comp_preds - comp_preds[b_arm])
                probs = np.empty(N, dtype=np.float64)
                other_sum = 0.0
                for j in range(N):
                    if j != b_arm:
                        pj = 1.0 / (float(N) + gamma * gaps[j])
                        probs[j] = pj
                        other_sum += pj
                probs[b_arm] = max(0.0, 1.0 - other_sum)
                probs /= np.sum(probs)

                chosen_j = int(rng.choice(N, p=probs))
                obs_nrps = float(L_mat[t, chosen_j])
                obs_cost = float(costs[chosen_j])
                obs_comp = obs_nrps + lam * obs_cost

                sqcb_est_err_sum += abs(preds[chosen_j] - obs_nrps)
                sqcb_nrps_by_item[t] += obs_nrps
                sqcb_cost_by_item[t] += obs_cost
                sqcb_comp_by_item[t] += obs_comp

                # Update sufficient stats for chosen_j only (bandit feedback)
                A_arms[chosen_j] += np.outer(phi_t, phi_t)
                b_arms[chosen_j] += obs_nrps * phi_t
                counts_arms[chosen_j] += 1

        sqcb_nrps_by_item /= float(n_rollouts)
        sqcb_cost_by_item /= float(n_rollouts)
        sqcb_comp_by_item /= float(n_rollouts)
        mean_est_mae = sqcb_est_err_sum / float(n_rollouts * T)

        regret_per_item = sqcb_comp_by_item - best_static_comp_per_item
        reg_pt, reg_lo, reg_hi, reg_pv = bootstrap_mean_ci(regret_per_item, boot_indices)
        nrps_pt, nrps_lo, nrps_hi, _ = bootstrap_mean_ci(sqcb_nrps_by_item, boot_indices)

        pareto_rows.append(
            {
                "panel": panel_name,
                "T": T,
                "N": N,
                "lambda": lam,
                "gamma": gamma,
                "best_static_judge": judge_names[best_static_j],
                "best_static_nrps": float(mean_nrps_j[best_static_j]),
                "best_static_cost": float(costs[best_static_j]),
                "best_static_comp": float(static_comp[best_static_j]),
                "squarecb_mean_nrps": nrps_pt,
                "squarecb_nrps_ci_lo": nrps_lo,
                "squarecb_nrps_ci_hi": nrps_hi,
                "squarecb_mean_cost": float(np.mean(sqcb_cost_by_item)),
                "squarecb_mean_comp": float(np.mean(sqcb_comp_by_item)),
                "squarecb_regret_vs_best_static": reg_pt,
                "squarecb_regret_ci_lo": reg_lo,
                "squarecb_regret_ci_hi": reg_hi,
                "squarecb_regret_p_val": reg_pv,
                "squarecb_est_mae": float(mean_est_mae),
                "ewa_fullinfo_mean_comp": float(ewa_comp["mean_pool_loss"]),
                "ewa_fullinfo_cum_regret": float(ewa_comp["cum_regret"]),
            }
        )

    return pareto_rows, static_rows


# ---------------------------------------------------------------------------
# Plotting (ax.grid(True) on every data subplot)
# ---------------------------------------------------------------------------
def make_summary_figure(
    bon_rows: List[Dict[str, object]],
    anchoring: Dict[str, object],
    routing_list: List[Dict[str, object]],
    pareto_jra: List[Dict[str, object]],
    static_jra: List[Dict[str, object]],
    pareto_cj84: List[Dict[str, object]],
    static_cj84: List[Dict[str, object]],
    out_path: str,
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(14, 10), dpi=160)

    # Panel A: Best-of-n Goodhart Gap on All-175 (Gold) & All-175 (None/Blind)
    ax = axes[0, 0]
    for panel_tag, ls in [("All175_Gold", "-"), ("All175_None", "--")]:
        for strat, color, label_prefix in [
            ("best_single_det", "#d62728", "Best single"),
            ("uniform_pool", "#1f77b4", "Uniform pool"),
            ("ewa_pool", "#2ca02c", "EWA (eta=0.5)"),
            ("rand_judge_ewa", "#9467bd", "Rand judge (EWA)"),
        ]:
            sub = [r for r in bon_rows if r["panel"] == panel_tag and r["strategy"] == strat]
            sub.sort(key=lambda r: r["best_of_n"])
            xs = [r["best_of_n"] for r in sub]
            ys = [r["goodhart_gap"] for r in sub]
            lbl = f"{label_prefix} ({'Gold' if 'Gold' in panel_tag else 'None'})"
            ax.plot(xs, ys, marker="o", linestyle=ls, color=color, linewidth=1.8, label=lbl)
    ax.axhline(0.0, color="black", linewidth=0.8, linestyle=":")
    ax.set_xscale("log", base=2)
    ax.set_xticks(BEST_OF_N_VALUES)
    ax.set_xticklabels([str(x) for x in BEST_OF_N_VALUES])
    ax.set_xlabel("Best-of-n pool size (n)")
    ax.set_ylabel("Goodhart Gap: E[s_hat(x*) - y_human(x*)]")
    ax.set_title("A. Best-of-n Goodhart Pressure (All-175, n=175, 50 tasks)")
    ax.legend(fontsize=7.5, ncol=2, loc="best")
    ax.grid(True)

    # Panel B: Anchoring Pool Defense (EWA weight on anchored experts)
    ax = axes[0, 1]
    stream = anchoring["off_reference_stream"]
    t_axis = np.arange(1, stream["T_stream"] + 1)
    ax.plot(t_axis, stream["anchored_weight_curve_eta05"], color="#1f77b4", linewidth=2.0, label="All-10 EWA (eta=0.5, mixable)")
    ax.plot(t_axis, stream["anchored_weight_curve_eta20"], color="#ff7f0e", linewidth=2.0, label="All-10 EWA (eta=2.0)")
    ax.plot(t_axis, stream["anchored_weight_curve_fr_eta05"], color="#2ca02c", linestyle="--", linewidth=1.8, label="Frontier-6 EWA (eta=0.5)")
    ax.plot(t_axis, stream["anchored_weight_curve_fr_eta20"], color="#d62728", linestyle="--", linewidth=1.8, label="Frontier-6 EWA (eta=2.0)")
    ax.axvline(30, color="gray", linestyle=":", linewidth=1.0)
    ax.axvline(102, color="gray", linestyle=":", linewidth=1.0)
    ax.text(15, 0.53, "PeerTwin\n(Peer5)", ha="center", fontsize=8, color="gray")
    ax.text(66, 0.53, "PeerSwap-72\n(Peer5)", ha="center", fontsize=8, color="gray")
    ax.text(109, 0.53, "Wrong\nGold", ha="center", fontsize=8, color="gray")
    ax.set_xlabel("Off-reference stream round t")
    ax.set_ylabel("Total EWA weight on anchored experts")
    ax.set_ylim(-0.02, 0.62)
    ax.set_title("B. EWA Weight Decay on Anchored vs Blind Experts (T=117)")
    ax.legend(fontsize=8, loc="lower left")
    ax.grid(True)

    # Panel C: Cost-Aware Pareto Frontier on JRA_175x5
    ax = axes[1, 0]
    s_costs = [r["cost"] for r in static_jra]
    s_nrps = [r["mean_nrps"] for r in static_jra]
    ax.scatter(s_costs, s_nrps, s=75, color="#1f77b4", zorder=4, label="Fixed single judges (N=5)")
    for r in static_jra:
        ax.annotate(r["judge"], (r["cost"], r["mean_nrps"]), textcoords="offset points", xytext=(5, 4), fontsize=7.5)
    p_costs = [r["squarecb_mean_cost"] for r in pareto_jra]
    p_nrps = [r["squarecb_mean_nrps"] for r in pareto_jra]
    ax.plot(p_costs, p_nrps, marker="s", color="#d62728", linewidth=2.0, zorder=5, label="SquareCB / IGW (lambda grid)")
    ax.set_xlabel("Normalized judge cost per call")
    ax.set_ylabel("Mean nRPS (lower is better)")
    ax.set_title("C. Cost-Aware Pareto Front: JRA All-175 (T=175, N=5)")
    ax.legend(fontsize=8, loc="upper right")
    ax.grid(True)

    # Panel D: Cost-Aware Pareto Frontier on CJ84_100x46 + Headroom vs SquareCB Regret
    ax = axes[1, 1]
    s_costs_84 = [r["cost"] for r in static_cj84]
    s_nrps_84 = [r["mean_nrps"] for r in static_cj84]
    ax.scatter(s_costs_84, s_nrps_84, s=35, alpha=0.65, color="#1f77b4", label="Fixed single judges (N=46)")
    # Highlight cheap Pareto winner and best frontier judge
    best_overall = min(static_cj84, key=lambda r: r["mean_nrps"])
    cheap_best = min([r for r in static_cj84 if r["cost"] <= 0.25], key=lambda r: r["mean_nrps"])
    ax.scatter([best_overall["cost"]], [best_overall["mean_nrps"]], s=100, color="#2ca02c", marker="*", zorder=6, label=f"Best fixed ({best_overall['judge'][:16]})")
    ax.scatter([cheap_best["cost"]], [cheap_best["mean_nrps"]], s=90, color="#ff7f0e", marker="^", zorder=6, label=f"Best cheap<=0.25 ({cheap_best['judge'][:14]})")
    p_costs_84 = [r["squarecb_mean_cost"] for r in pareto_cj84]
    p_nrps_84 = [r["squarecb_mean_nrps"] for r in pareto_cj84]
    ax.plot(p_costs_84, p_nrps_84, marker="s", color="#d62728", linewidth=2.0, zorder=5, label="SquareCB / IGW (lambda grid)")
    ax.set_xlabel("Normalized judge cost per call")
    ax.set_ylabel("Mean nRPS (lower is better)")
    ax.set_title("D. Cost-Aware Pareto Front: CJ84 (T=100, N=46)")
    ax.legend(fontsize=7.5, loc="upper right")
    ax.grid(True)

    plt.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main Runner
# ---------------------------------------------------------------------------
def run_experiment17() -> Dict[str, object]:
    results_dir = os.path.join(EXP17_DIR, "results")
    os.makedirs(results_dir, exist_ok=True)

    # Load read-only datasets
    all_items, by_item, targets_map = load_jra_metadata()
    gold_forecasts = load_jra_gold_forecasts()
    raw_conds = load_jra_raw_conditions()
    cint10 = load_cint10_panel()
    cj84 = load_cj84_panel(by_item)

    # Build All-175 (Gold & None), New-100 (Gold), and PeerSwap-72 (Peer5) tensors
    all_tasks = [by_item[it]["task"] for it in all_items]
    all_targets = np.stack([targets_map[it] for it in all_items], axis=0)
    F_all_gold = np.transpose(
        np.stack([np.stack([gold_forecasts[j][it] for it in all_items], axis=0) for j in JRA_JUDGES], axis=0),
        (1, 0, 2),
    )
    F_all_none = np.transpose(
        np.stack([np.stack([raw_conds["none"][j][it] for it in all_items], axis=0) for j in JRA_JUDGES], axis=0),
        (1, 0, 2),
    )

    new_idx = [i for i, it in enumerate(all_items) if by_item[it]["set"] == "new"]
    new_items = [all_items[i] for i in new_idx]
    new_tasks = [all_tasks[i] for i in new_idx]
    F_new_gold = F_all_gold[new_idx]
    Y_new = all_targets[new_idx]

    ps_json = json.load(open(os.path.join(JRA_EXP04_DIR, "inputs/panel_peerswap19.json")))
    ps72_cands = [c for c in ps_json["candidates"] if c["peer5_kind"] == "distinct_peer5"]
    ps72_items = [c["cand_item"] for c in ps72_cands]
    ps72_tasks = [c["task"] for c in ps72_cands]
    Y_ps72 = np.stack([targets_map[it] for it in ps72_items], axis=0)
    F_ps72_peer = np.transpose(
        np.stack([np.stack([raw_conds["peer5"][j][it] for it in ps72_items], axis=0) for j in JRA_JUDGES], axis=0),
        (1, 0, 2),
    )

    # Part A1: Best-of-n Goodhart Pressure
    bon_rows: List[Dict[str, object]] = []
    bon_meta: List[Dict[str, object]] = []
    for pname, F_p, Y_p, tks, jns, diag in [
        ("All175_Gold", F_all_gold, all_targets, all_tasks, JRA_JUDGES, False),
        ("All175_None", F_all_none, all_targets, all_tasks, JRA_JUDGES, False),
        ("New100_Gold", F_new_gold, Y_new, new_tasks, JRA_JUDGES, False),
        ("PeerSwap72_Peer5", F_ps72_peer, Y_ps72, ps72_tasks, JRA_JUDGES, False),
        ("CINT10_Rv1_3x60", cint10["forecasts"], cint10["targets"], cint10["tasks"], cint10["judge_names"], True),
    ]:
        rows_p, meta_p = evaluate_best_of_n_panel(pname, F_p, Y_p, tks, jns, diagnostic_only=diag)
        bon_rows.extend(rows_p)
        bon_meta.append(meta_p)

    # Part A2: Reference-Anchoring Pool Defense
    anchoring = run_anchoring_pool_defense(by_item, targets_map, gold_forecasts, raw_conds)

    # Part B: 50/50 Cross-Fitted Routing Headroom & Cost-Aware SquareCB / IGW
    X_jra175 = build_feature_matrix(all_items, by_item)
    L_jra175 = nrps_matrix(F_all_gold, all_targets)
    costs_jra = np.array([JRA_JUDGE_COSTS[j] for j in JRA_JUDGES], dtype=np.float64)

    X_new100 = build_feature_matrix(new_items, by_item)
    L_new100 = nrps_matrix(F_new_gold, Y_new)

    L_cj84 = nrps_matrix(cj84["forecasts"], cj84["targets"])

    routing_jra175 = compute_crossfitted_routing_headroom("JRA_175x5_Gold", X_jra175, L_jra175, all_tasks, JRA_JUDGES)
    routing_new100 = compute_crossfitted_routing_headroom("JRA_New100x5_Gold", X_new100, L_new100, new_tasks, JRA_JUDGES)
    routing_cj84 = compute_crossfitted_routing_headroom("CJ84_100x46", cj84["X"], L_cj84, cj84["tasks"], cj84["judge_names"])
    routing_list = [routing_jra175, routing_new100, routing_cj84]

    pareto_jra, static_jra = run_cost_aware_squarecb(
        "JRA_175x5_Gold", F_all_gold, all_targets, X_jra175, costs_jra, all_tasks, JRA_JUDGES
    )
    pareto_cj84, static_cj84 = run_cost_aware_squarecb(
        "CJ84_100x46", cj84["forecasts"], cj84["targets"], cj84["X"], cj84["costs"], cj84["tasks"], cj84["judge_names"]
    )
    all_pareto = pareto_jra + pareto_cj84

    # Gate Verdicts (Honest, Pre-Registered Decision Rules)
    # H1a: Best-of-n Goodhart reduction: requires best_single_det to have positive Goodhart inflation
    # reduced by EWA and randomized judge-per-round without worsening human regret.
    def _find_bon(panel: str, strat: str, n_val: int) -> Dict[str, object]:
        return next(r for r in bon_rows if r["panel"] == panel and r["strategy"] == strat and r["best_of_n"] == n_val)

    best_g16 = _find_bon("All175_Gold", "best_single_det", 16)
    ewa_g16 = _find_bon("All175_Gold", "ewa_pool", 16)
    rand_g16 = _find_bon("All175_Gold", "rand_judge_ewa", 16)
    # Honest check: did EWA reduce |Goodhart gap| AND did rand_judge_ewa reduce Goodhart gap & human regret?
    h1a_goodhart_supported = bool(
        best_g16["goodhart_gap"] > 0.0
        and abs(ewa_g16["goodhart_gap"]) < abs(best_g16["goodhart_gap"])
        and rand_g16["diff_gap_ci_hi"] < 0.0
        and rand_g16["human_regret"] <= best_g16["human_regret"]
    )
    # H1b: Anchoring pool defense (EWA decays weight on anchored copies < 0.5 -> lower and improves nRPS vs anchored pool)
    st = anchoring["off_reference_stream"]
    h1b_anchoring_supported = (
        st["ewa_eta05_final_anchored_weight"] < 0.25
        and st["diff_ewa05_minus_unif_anchored"]["ci_hi"] < 0.0
        and not st["ewa_eta05_bound_violated"]
    )
    if h1a_goodhart_supported and h1b_anchoring_supported:
        h1_verdict = "SUPPORTED"
    elif h1b_anchoring_supported or h1a_goodhart_supported:
        h1_verdict = "PARTIALLY_SUPPORTED"
    else:
        h1_verdict = "NOT_SUPPORTED"

    # H2: Cross-fitted routing headroom G_route < SquareCB estimation error / regret at T <= 250
    sqcb_jra_lam0 = next(r for r in pareto_jra if r["lambda"] == 0.0)
    sqcb_cj84_lam0 = next(r for r in pareto_cj84 if r["lambda"] == 0.0)
    h2_jra_holds = (
        routing_jra175["g_route_crossfit"] < sqcb_jra_lam0["squarecb_est_mae"]
        and sqcb_jra_lam0["squarecb_regret_vs_best_static"] > 0.0
    )
    h2_cj84_holds = (
        routing_cj84["g_route_crossfit"] < sqcb_cj84_lam0["squarecb_est_mae"]
        and sqcb_cj84_lam0["squarecb_regret_vs_best_static"] > 0.0
    )
    h2_verdict = "SUPPORTED" if (h2_jra_holds and h2_cj84_holds) else "NOT_SUPPORTED"

    # Count total EWA theoretical bound violations across all panels & streams
    total_ewa_violations = sum(1 for m in bon_meta if m["ewa_bound_violated"]) + int(st["ewa_eta05_bound_violated"])

    summary = {
        "experiment": "17_moj_goodhart_best_of_n_and_anchoring_pool_defense_start_14Dec2026",
        "seed": SEED,
        "n_bootstrap": N_BOOTSTRAP,
        "verdicts": {
            "H1_overall": h1_verdict,
            "H1a_best_of_n_goodhart_reduction_all175_gold": "SUPPORTED" if h1a_goodhart_supported else "NOT_SUPPORTED",
            "H1b_anchoring_pool_defense": "SUPPORTED" if h1b_anchoring_supported else "NOT_SUPPORTED",
            "H2_squarecb_routing_dominated_by_fixed_judge": h2_verdict,
            "total_ewa_regret_bound_violations": total_ewa_violations,
        },
        "part_a1_best_of_n_meta": bon_meta,
        "part_a1_best_of_n_rows": bon_rows,
        "part_a2_anchoring_defense": anchoring,
        "part_b_routing_headroom": routing_list,
        "part_b_squarecb_pareto": all_pareto,
        "part_b_static_judges": {"JRA_175x5_Gold": static_jra, "CJ84_100x46": static_cj84},
    }

    # Save JSON and CSV receipts
    with open(os.path.join(results_dir, "exp17_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    def _write_csv(path: str, rows: List[Dict[str, object]]) -> None:
        if not rows:
            return
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

    _write_csv(os.path.join(results_dir, "exp17_best_of_n.csv"), bon_rows)
    _write_csv(os.path.join(results_dir, "exp17_peertwin15_ag.csv"), anchoring["peertwin15"])
    _write_csv(os.path.join(results_dir, "exp17_peerswap72_drps.csv"), anchoring["peerswap72"])
    _write_csv(os.path.join(results_dir, "exp17_wronggold15.csv"), anchoring["wronggold15"])
    _write_csv(os.path.join(results_dir, "exp17_routing_headroom.csv"), routing_list)
    _write_csv(os.path.join(results_dir, "exp17_squarecb_pareto.csv"), all_pareto)

    # Generate figure
    fig_path = os.path.join(results_dir, "exp17_goodhart_anchoring_and_routing.png")
    make_summary_figure(bon_rows, anchoring, routing_list, pareto_jra, static_jra, pareto_cj84, static_cj84, fig_path)

    return summary


if __name__ == "__main__":
    res = run_experiment17()
    print("=== Experiment 17 Completed ===")
    print("Verdicts:", json.dumps(res["verdicts"], indent=2))
    print("\n--- Part A1: EWA Meta ---")
    for m in res["part_a1_best_of_n_meta"]:
        print(
            f"  {m['panel']:18s} T={m['T']:3d} N={m['N']:2d} best={m['best_single_judge']:14s} "
            f"best_nRPS={m['best_single_nrps']:.4f} EWA_nRPS={m['ewa_mean_nrps']:.4f} "
            f"regret={m['ewa_cum_regret']:+.4f} <= {m['ewa_theo_bound']:.4f} viol={m['ewa_bound_violated']}"
        )
    print("\n--- Part A1: Best-of-16 Goodhart Gap (All175_Gold & All175_None) ---")
    for r in res["part_a1_best_of_n_rows"]:
        if r["panel"] in ("All175_Gold", "All175_None", "PeerSwap72_Peer5", "CINT10_Rv1_3x60") and r["best_of_n"] == 16:
            print(
                f"  {r['panel']:18s} {r['strategy']:18s} gap={r['goodhart_gap']:+.4f} "
                f"[{r['gap_ci_lo']:+.4f}, {r['gap_ci_hi']:+.4f}] diff={r['diff_gap_vs_best_single']:+.4f} "
                f"[{r['diff_gap_ci_lo']:+.4f}, {r['diff_gap_ci_hi']:+.4f}] pH={r['p_holm_vs_best_single']:.4f}"
            )
    st = res["part_a2_anchoring_defense"]["off_reference_stream"]
    print("\n--- Part A2: Anchoring Pool Defense (T=117 off-reference stream) ---")
    print(
        f"  unif_anchored_nRPS={st['uniform_anchored_nrps']:.4f}, unif_all10_nRPS={st['uniform_all10_nrps']:.4f}, "
        f"EWA(0.5)_nRPS={st['ewa_eta05_nrps']:.4f}, diff(EWA-unif_anc)={st['diff_ewa05_minus_unif_anchored']['point']:+.4f} "
        f"[{st['diff_ewa05_minus_unif_anchored']['ci_lo']:+.4f}, {st['diff_ewa05_minus_unif_anchored']['ci_hi']:+.4f}]"
    )
    print(
        f"  Anchored weight: init={st['ewa_eta05_init_anchored_weight']:.3f} -> "
        f"final(eta=0.5)={st['ewa_eta05_final_anchored_weight']:.3f}, final(eta=2.0)={st['ewa_eta20_final_anchored_weight']:.3f}"
    )
    print("\n--- Part B: Cross-Fitted Routing Headroom ---")
    for r in res["part_b_routing_headroom"]:
        print(
            f"  {r['panel']:18s} T={r['T']:3d} N={r['N']:2d} G_route={r['g_route_crossfit']:+.4f} "
            f"[{r['g_route_ci_lo']:+.4f}, {r['g_route_ci_hi']:+.4f}] (in-sample oracle={r['in_sample_oracle_headroom']:+.4f})"
        )
    print("\n--- Part B: Cost-Aware SquareCB vs Best Static (lambda in {0.0, 0.05, 0.2, 1.0}) ---")
    for r in res["part_b_squarecb_pareto"]:
        if r["lambda"] in (0.0, 0.05, 0.2, 1.0):
            print(
                f"  {r['panel']:14s} lam={r['lambda']:4.2f} static={r['best_static_judge'][:16]:16s} "
                f"comp={r['best_static_comp']:.4f} SqCB_comp={r['squarecb_mean_comp']:.4f} "
                f"regret={r['squarecb_regret_vs_best_static']:+.4f} [{r['squarecb_regret_ci_lo']:+.4f}, {r['squarecb_regret_ci_hi']:+.4f}] "
                f"est_MAE={r['squarecb_est_mae']:.4f}"
            )
