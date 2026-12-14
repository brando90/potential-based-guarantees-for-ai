#!/usr/bin/env python3
"""Experiment 06: Anytime-valid Waudby-Smith & Ramdas hedged betting Confidence
Sequence (CS) audit vs fixed-q audits on frozen TTJ28 and VB200 bootstrap fleets.

Primary pre-registered protocol (PROTOCOL.md):
  - Datasets: TTJ28 (N=175, majority_2of3 judge: s=26/41, alpha=1/96) and
              VB200 (N=255, ideal Lean verifier: s=1.0, alpha=0.0)
  - Defect rates: eps* in {0, 0.01, 0.05, 0.1, 0.3}
  - Tolerance: eps_tol = 0.05 (primary); also eps_tol in {0.10, 0.30} (secondary regime boundary)
  - Confidence level: delta = 0.05 (95% confidence)
  - Bootstrap fleets per cell: 10,000 (seed = 20261214)
  - Auditors:
      1. one_strike_q91 (Lean v1)
      2. two_sided_midpoint_q91 (Lean v2)
      3. hoeffding_q91
      4. betting_cs_wr  (Waudby-Smith & Ramdas hedged/PrPl-EB CS, with replacement)
      5. betting_cs_wor (Waudby-Smith & Ramdas hedged/PrPl-EB CS, without replacement)
  - Batch schedules: {1, 2, 4, 8, inf} (geometric doubling up to q_max = N)
"""

from __future__ import annotations

import csv
import json
import math
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

EXP_DIR = Path(__file__).resolve().parent.parent
LOGS_DIR = EXP_DIR / "logs"

TTJ28_DIR = Path(
    "/Users/brandomiranda/trustworthy-theorem-judges/experiments/"
    "28_multi_family_distributional_judge_and_open_weight_lora_on_new_ratings_start_26Nov2026"
)
VB200_PAIRED = Path(
    "/Users/brandomiranda/veribench/experiments/"
    "200_vb255_master_contract_entailment_start_09Dec2026/results/paired.csv"
)

SEED = 20261214
N_FLEETS = 10_000
DELTA = 0.05
Q_FIXED = 91
EPS_STARS = [0.0, 0.01, 0.05, 0.10, 0.30]
BATCH_SCHEDULES = ["1", "2", "4", "8", "inf"]
Z_95 = 1.959963984540054


def wilson_ci(k: int, n: int, z: float = Z_95) -> tuple[float, float]:
    if n <= 0:
        return (0.0, 1.0)
    p = k / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def mean_ci95(arr: np.ndarray) -> tuple[float, float, float]:
    m = float(np.mean(arr))
    se = float(np.std(arr, ddof=1)) / math.sqrt(len(arr))
    return (m, m - Z_95 * se, m + Z_95 * se)


def load_frozen_pools() -> dict[str, dict[str, Any]]:
    # TTJ28 primary split (human_mean <= 2.5 defective, >= 4.5 valid), majority_2of3 flag <= 3
    items: dict[str, dict[str, Any]] = {}
    for fn in ("human_ratings_old_11-26-2026.csv", "human_ratings_new_11-26-2026.csv"):
        with open(TTJ28_DIR / "data_11-26-2026" / fn, newline="") as f:
            for r in csv.DictReader(f):
                ratings = [int(x) for x in r["ratings_sorted_0to5_rater_identity_removed"].split()]
                items[r["item"]] = {"item": r["item"], "human_mean": sum(ratings) / len(ratings)}

    judge_files = {
        "gemini-4-argon": TTJ28_DIR / "results" / "h4_agy_argon_11-26-2026.jsonl",
        "claude-opus-5-5": TTJ28_DIR / "results" / "h4_agy_opus_11-26-2026.jsonl",
        "gpt-6-astra": TTJ28_DIR / "results" / "h4_codex_astra_11-26-2026.jsonl",
    }
    for jname, jpath in judge_files.items():
        with open(jpath) as f:
            for line in f:
                rec = json.loads(line)
                if rec["id"] in items:
                    items[rec["id"]][jname] = int(rec["parsed"]["final_score_0_5"])

    item_list = sorted(items.values(), key=lambda x: x["item"])
    assert len(item_list) == 175

    def maj_flag(x: dict[str, Any]) -> int:
        return 1 if sum(1 for j in ("gemini-4-argon", "claude-opus-5-5", "gpt-6-astra") if x[j] <= 3) >= 2 else 0

    ttj_def = np.array([maj_flag(x) for x in item_list if x["human_mean"] <= 2.5], dtype=np.int8)
    ttj_val = np.array([maj_flag(x) for x in item_list if x["human_mean"] >= 4.5], dtype=np.int8)
    assert len(ttj_def) == 41 and int(ttj_def.sum()) == 26
    assert len(ttj_val) == 96 and int(ttj_val.sum()) == 1

    # VB200 frozen paired.csv (N=255 tasks, ideal Lean verifier: non-proved -> 1, proved -> 0)
    by_solver: dict[str, list[dict[str, str]]] = defaultdict(list)
    with open(VB200_PAIRED, newline="") as f:
        for r in csv.DictReader(f):
            by_solver[r["solver"]].append(r)
    fable_rows = by_solver["t2_fable51"]
    assert len(fable_rows) == 255
    vb_def = np.array([1 for r in fable_rows if r["signed_outcome"] != "proved"], dtype=np.int8)
    vb_val = np.array([0 for r in fable_rows if r["signed_outcome"] == "proved"], dtype=np.int8)
    assert len(vb_def) == 126 and len(vb_val) == 129

    return {
        "TTJ28": {
            "N": 175,
            "def_pool": ttj_def,
            "val_pool": ttj_val,
            "s": float(ttj_def.mean()),
            "alpha": float(ttj_val.mean()),
            "judge": "majority_2of3 (flag<=3)",
        },
        "VB200": {
            "N": 255,
            "def_pool": vb_def,
            "val_pool": vb_val,
            "s": float(vb_def.mean()),
            "alpha": float(vb_val.mean()),
            "judge": "ideal_lean_verifier",
        },
    }


def make_batch_checkpoints(q_max: int, sched: str) -> list[int]:
    if sched == "inf":
        return list(range(1, q_max + 1))
    k_batches = int(sched)
    if k_batches == 1:
        return [q_max]
    # Geometric doubling backwards from q_max: ceil(q_max / 2**(K - j))
    pts = sorted({max(1, math.ceil(q_max / (2 ** (k_batches - j)))) for j in range(1, k_batches + 1)})
    if pts[-1] != q_max:
        pts.append(q_max)
    return pts


def generate_fleets_wor(
    rng: np.random.Generator,
    n_fleets: int,
    N: int,
    B: int,
    def_pool: np.ndarray,
    val_pool: np.ndarray,
) -> np.ndarray:
    """Generate n_fleets x N binary matrix of judge verdicts in random order (WoR streams)."""
    fleets = np.empty((n_fleets, N), dtype=np.float64)
    if B > 0:
        fleets[:, :B] = rng.choice(def_pool, size=(n_fleets, B), replace=True)
    if B < N:
        fleets[:, B:] = rng.choice(val_pool, size=(n_fleets, N - B), replace=True)
    # Vectorized per-row shuffle using argsort of random keys
    keys = rng.random((n_fleets, N))
    order = np.argsort(keys, axis=1)
    rows = np.arange(n_fleets)[:, None]
    return fleets[rows, order]


def generate_streams_wr(
    rng: np.random.Generator,
    n_fleets: int,
    q_max: int,
    eps_star: float,
    def_pool: np.ndarray,
    val_pool: np.ndarray,
) -> np.ndarray:
    """Generate n_fleets x q_max i.i.d. binary query streams with defect prob eps_star (WR)."""
    is_def = rng.random((n_fleets, q_max)) < eps_star
    def_draws = rng.choice(def_pool, size=(n_fleets, q_max), replace=True)
    val_draws = rng.choice(val_pool, size=(n_fleets, q_max), replace=True)
    return np.where(is_def, def_draws, val_draws).astype(np.float64)


def compute_betting_wealth(
    X: np.ndarray,
    m_null: np.ndarray | float,
    delta: float,
    wor: bool,
    N: int,
    direction: str = "upper",
) -> np.ndarray:
    """Compute Waudby-Smith & Ramdas 4-component hedged/PrPl-EB betting wealth process.

    direction == "upper": tests H0: mu >= m_null (certifies mu < m_null when K_t >= 1/delta).
    direction == "lower": tests H0: mu <= m_null (rejects mu <= m_null when K_t >= 1/delta).

    m_null can be a scalar float or a 1D array of shape (n_fleets,).
    Returns wealth array K of shape (n_fleets, T).
    """
    n_fleets, T = X.shape
    if np.ndim(m_null) == 0:
        m_arr = np.full(n_fleets, float(m_null), dtype=np.float64)
    else:
        m_arr = np.asarray(m_null, dtype=np.float64)

    # 4-component uniform hedged mixture: [PrPl-EB (c=0.90), Kelly c=0.95, Kelly c=0.65, Kelly c=0.35]
    # All components have predictable lambda_t in [0, c_max / denom] so K_t is an exact nonnegative supermartingale.
    w = np.ones((4, n_fleets), dtype=np.float64)
    K_out = np.empty((n_fleets, T), dtype=np.float64)

    S_prev = np.zeros(n_fleets, dtype=np.float64)
    sum_sq_prev = np.zeros(n_fleets, dtype=np.float64)
    log_term = 2.0 * math.log(2.0 / delta)
    kelly_cs = (0.95, 0.65, 0.35)
    eb_c = 0.90

    for t in range(1, T + 1):
        x_t = X[:, t - 1]
        if wor:
            rem = N - t + 1
            m_t = (N * m_arr - S_prev) / rem
        else:
            m_t = m_arr

        # Predictable empirical mean and variance from t-1 observations (WSR PrPl-EB)
        mu_hat = (0.5 + S_prev) / t
        v_hat = (0.25 + sum_sq_prev) / t
        eb_raw = np.sqrt(log_term / (v_hat * t * math.log(t + 1.0)))

        if direction == "upper":
            # Testing H0: mu >= m_null; factor = 1 + lam * (m_t - x_t), 0 <= lam <= c / (1 - m_t)
            det_cert = m_t > 1.0 + 1e-12
            active = (m_t > 1e-12) & (~det_cert)
            denom = np.where(active, np.maximum(1.0 - m_t, 1e-9), 1.0)
            diff = m_t - x_t

            lam0 = np.where(active, np.minimum(eb_c / denom, eb_raw), 0.0)
            w[0] = np.where(det_cert, np.inf, w[0] * np.maximum(0.0, 1.0 + lam0 * diff))
            for idx, c_val in enumerate(kelly_cs, start=1):
                lam_c = np.where(active, c_val / denom, 0.0)
                w[idx] = np.where(det_cert, np.inf, w[idx] * np.maximum(0.0, 1.0 + lam_c * diff))
        else:
            # Testing H0: mu <= m_null; factor = 1 + lam * (x_t - m_t), 0 <= lam <= c / m_t
            det_rej = m_t < -1e-12
            active = (m_t < 1.0 - 1e-12) & (~det_rej)
            denom = np.where(active, np.maximum(m_t, 1e-9), 1.0)
            diff = x_t - m_t

            lam0 = np.where(active, np.minimum(eb_c / denom, eb_raw), 0.0)
            w[0] = np.where(det_rej, np.inf, w[0] * np.maximum(0.0, 1.0 + lam0 * diff))
            for idx, c_val in enumerate(kelly_cs, start=1):
                lam_c = np.where(active, c_val / denom, 0.0)
                w[idx] = np.where(det_rej, np.inf, w[idx] * np.maximum(0.0, 1.0 + lam_c * diff))

        # Cap finite wealth at 1e300 to avoid overflow while keeping >= 1/delta exact
        w = np.where(np.isinf(w), np.inf, np.minimum(w, 1e300))
        K_out[:, t - 1] = 0.25 * (w[0] + w[1] + w[2] + w[3])

        # Update predictable statistics for t+1
        sum_sq_prev += (x_t - mu_hat) ** 2
        S_prev += x_t

    return K_out


def eval_sequential_schedule(
    K_upper: np.ndarray,
    K_lower: np.ndarray,
    checkpoints: list[int],
    threshold: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate sequential stopping on checkpoints.
    Certifies when K_upper >= threshold; rejects early when K_lower >= threshold.
    Returns (certified_bool, queries_used, rounds_used).
    """
    n_fleets = K_upper.shape[0]
    certified = np.zeros(n_fleets, dtype=bool)
    stopped = np.zeros(n_fleets, dtype=bool)
    queries = np.full(n_fleets, checkpoints[-1], dtype=np.float64)
    rounds = np.full(n_fleets, len(checkpoints), dtype=np.float64)

    for r_idx, t in enumerate(checkpoints, start=1):
        ku = K_upper[:, t - 1]
        kl = K_lower[:, t - 1]
        hit_cert = (~stopped) & (ku >= threshold)
        hit_rej = (~stopped) & (~hit_cert) & (kl >= threshold)
        newly = hit_cert | hit_rej
        certified[hit_cert] = True
        queries[newly] = float(t)
        rounds[newly] = float(r_idx)
        stopped[newly] = True
        if np.all(stopped):
            break

    return certified, queries, rounds


def information_theoretic_lower_bounds(N: int, s: float, alpha: float, eps_tol: float, delta: float) -> dict[str, Any]:
    p0 = alpha
    ptol = alpha + eps_tol * (s - alpha)
    # KL(p0 || ptol)
    kl = 0.0
    if p0 > 0:
        kl += p0 * math.log(p0 / ptol)
    if p0 < 1:
        kl += (1.0 - p0) * math.log((1.0 - p0) / (1.0 - ptol))
    wald_wr_lb = math.log(1.0 / delta) / kl if kl > 0 else float("inf")

    # Exact ideal-judge (s=1, alpha=0) hypergeometric minimum q for WoR at B = ceil(eps_tol * N)
    B_tol = math.ceil(eps_tol * N)
    q_hypergeom = N
    for q in range(1, N + 1):
        if math.comb(N - B_tol, q) / math.comb(N, q) <= delta:
            q_hypergeom = q
            break

    # Hoeffding one-sided UCB q for clean fleet p_hat = p0
    gap = ptol - p0
    q_hoeff_ucb = math.ceil(math.log(1.0 / delta) / (2.0 * gap * gap)) if gap > 0 else -1
    q_hoeff_mid = math.ceil(2.0 * math.log(1.0 / delta) / (gap * gap)) if gap > 0 else -1
    q_cheb_mid = math.ceil(4.0 * ptol * (1.0 - ptol) / (delta * gap * gap)) if gap > 0 else -1

    return {
        "p0": round(p0, 6),
        "p_tol": round(ptol, 6),
        "gap": round(gap, 6),
        "kl_p0_ptol": round(kl, 6),
        "wald_wr_lower_bound_q": round(wald_wr_lb, 2),
        "ideal_hypergeom_wor_min_q": q_hypergeom,
        "hoeffding_ucb_min_q": q_hoeff_ucb,
        "hoeffding_midpoint_min_q": q_hoeff_mid,
        "lean_v2_chebyshev_min_q": q_cheb_mid,
    }


def run_study() -> dict[str, Any]:
    t0 = time.time()
    pools = load_frozen_pools()
    rng = np.random.default_rng(SEED)
    threshold = 1.0 / DELTA

    all_rows: list[dict[str, Any]] = []
    lb_summary: dict[str, Any] = {}

    for eps_tol in (0.05, 0.10, 0.30):
        role = "PRIMARY" if eps_tol == 0.05 else "SECONDARY_REGIME_BOUNDARY"
        lb_summary[f"eps_tol_{eps_tol:.2f}"] = {}

        for ds_name, ds in pools.items():
            N = ds["N"]
            s = ds["s"]
            alpha = ds["alpha"]
            def_pool = ds["def_pool"]
            val_pool = ds["val_pool"]

            p0 = alpha
            p_tol = alpha + eps_tol * (s - alpha)
            tau_mid = 0.5 * (p0 + p_tol)
            hoeff_rad_91 = math.sqrt(math.log(1.0 / DELTA) / (2.0 * Q_FIXED))

            lb_summary[f"eps_tol_{eps_tol:.2f}"][ds_name] = information_theoretic_lower_bounds(
                N, s, alpha, eps_tol, DELTA
            )

            # For secondary eps_tol, run all eps* for primary, and {0.0, eps_tol, 0.30} for secondary
            eps_list = EPS_STARS if eps_tol == 0.05 else sorted({0.0, eps_tol, 0.30})

            for eps_star in eps_list:
                B = 0 if eps_star == 0.0 else math.ceil(eps_star * N)
                realized_eps = B / N
                p_true_wr = alpha + eps_star * (s - alpha)

                # Generate 10,000 WoR finite fleets and 10,000 WR i.i.d. streams
                X_wor = generate_fleets_wor(rng, N_FLEETS, N, B, def_pool, val_pool)
                X_wr = generate_streams_wr(rng, N_FLEETS, N, eps_star, def_pool, val_pool)
                mu_fleet_wor = X_wor.mean(axis=1)

                # --- Fixed-q (q=91) auditors evaluated on WoR fleets (and WR streams noted) ---
                # 1. One-strike q=91 (Lean v1)
                s91_wor = X_wor[:, :Q_FIXED].sum(axis=1)
                p91_wor = s91_wor / Q_FIXED

                for aud_name, cert_mask in (
                    ("one_strike_q91", s91_wor == 0),
                    ("two_sided_midpoint_q91", p91_wor <= tau_mid),
                    ("hoeffding_q91", (p91_wor + hoeff_rad_91) < p_tol),
                ):
                    k_cert = int(cert_mask.sum())
                    lo, hi = wilson_ci(k_cert, N_FLEETS)
                    all_rows.append(
                        {
                            "role": role,
                            "dataset": ds_name,
                            "N": N,
                            "s": round(s, 6),
                            "alpha": round(alpha, 6),
                            "eps_tol": eps_tol,
                            "p_tol": round(p_tol, 6),
                            "eps_star": eps_star,
                            "B": B,
                            "realized_eps": round(realized_eps, 6),
                            "auditor": aud_name,
                            "sampling": "WoR",
                            "batch_schedule": "1",
                            "n_fleets": N_FLEETS,
                            "certify_k": k_cert,
                            "certify_rate": round(k_cert / N_FLEETS, 6),
                            "certify_ci95_lo": round(lo, 6),
                            "certify_ci95_hi": round(hi, 6),
                            "eq_mean": float(Q_FIXED),
                            "eq_ci95_lo": float(Q_FIXED),
                            "eq_ci95_hi": float(Q_FIXED),
                            "rounds_mean": 1.0,
                            "rounds_ci95_lo": 1.0,
                            "rounds_ci95_hi": 1.0,
                            "cs_upper_cov": None,
                            "cs_upper_cov_ci95_lo": None,
                            "cs_upper_cov_ci95_hi": None,
                            "cs_twosided_cov": None,
                            "cs_twosided_cov_ci95_lo": None,
                            "cs_twosided_cov_ci95_hi": None,
                        }
                    )

                # --- Betting CS auditors (WR and WoR) ---
                for aud_name, sampling, X_mat, wor_flag, mu_true in (
                    ("betting_cs_wr", "WR", X_wr, False, p_true_wr),
                    ("betting_cs_wor", "WoR", X_wor, True, mu_fleet_wor),
                ):
                    K_up_null = compute_betting_wealth(X_mat, p_tol, DELTA, wor=wor_flag, N=N, direction="upper")
                    K_lo_null = compute_betting_wealth(X_mat, p_tol, DELTA, wor=wor_flag, N=N, direction="lower")

                    # Time-uniform CS coverage at true mean (continuous monitoring across all t=1..N)
                    K_up_true = compute_betting_wealth(X_mat, mu_true, DELTA, wor=wor_flag, N=N, direction="upper")
                    K_lo_true = compute_betting_wealth(X_mat, mu_true, DELTA, wor=wor_flag, N=N, direction="lower")
                    K_hedge_true = 0.5 * K_up_true + 0.5 * K_lo_true

                    cov_up_k = int((np.max(K_up_true, axis=1) < threshold).sum())
                    cov_2s_k = int((np.max(K_hedge_true, axis=1) < threshold).sum())
                    cov_up_lo, cov_up_hi = wilson_ci(cov_up_k, N_FLEETS)
                    cov_2s_lo, cov_2s_hi = wilson_ci(cov_2s_k, N_FLEETS)

                    for sched in BATCH_SCHEDULES:
                        ckpts = make_batch_checkpoints(N, sched)
                        cert, q_used, r_used = eval_sequential_schedule(K_up_null, K_lo_null, ckpts, threshold)
                        k_cert = int(cert.sum())
                        c_lo, c_hi = wilson_ci(k_cert, N_FLEETS)
                        eq_m, eq_lo, eq_hi = mean_ci95(q_used)
                        rd_m, rd_lo, rd_hi = mean_ci95(r_used)

                        all_rows.append(
                            {
                                "role": role,
                                "dataset": ds_name,
                                "N": N,
                                "s": round(s, 6),
                                "alpha": round(alpha, 6),
                                "eps_tol": eps_tol,
                                "p_tol": round(p_tol, 6),
                                "eps_star": eps_star,
                                "B": B,
                                "realized_eps": round(realized_eps, 6),
                                "auditor": aud_name,
                                "sampling": sampling,
                                "batch_schedule": sched,
                                "n_fleets": N_FLEETS,
                                "certify_k": k_cert,
                                "certify_rate": round(k_cert / N_FLEETS, 6),
                                "certify_ci95_lo": round(c_lo, 6),
                                "certify_ci95_hi": round(c_hi, 6),
                                "eq_mean": round(eq_m, 3),
                                "eq_ci95_lo": round(eq_lo, 3),
                                "eq_ci95_hi": round(eq_hi, 3),
                                "rounds_mean": round(rd_m, 3),
                                "rounds_ci95_lo": round(rd_lo, 3),
                                "rounds_ci95_hi": round(rd_hi, 3),
                                "cs_upper_cov": round(cov_up_k / N_FLEETS, 6) if sched == "inf" else None,
                                "cs_upper_cov_ci95_lo": round(cov_up_lo, 6) if sched == "inf" else None,
                                "cs_upper_cov_ci95_hi": round(cov_up_hi, 6) if sched == "inf" else None,
                                "cs_twosided_cov": round(cov_2s_k / N_FLEETS, 6) if sched == "inf" else None,
                                "cs_twosided_cov_ci95_lo": round(cov_2s_lo, 6) if sched == "inf" else None,
                                "cs_twosided_cov_ci95_hi": round(cov_2s_hi, 6) if sched == "inf" else None,
                            }
                        )

    elapsed = round(time.time() - t0, 2)

    # Write CSV
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = LOGS_DIR / "exp06_main_results.csv"
    fieldnames = list(all_rows[0].keys())
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(all_rows)

    # Evaluate pre-registered primary decision rules (eps_tol = 0.05)
    # Gate 1: betting CS type-I <= 0.05 (+ MC margin: 95% Wilson CI lower bound <= 0.05) under continuous monitoring (batch=inf)
    # Gate 2: clean-fleet E[q] <= 91/2 = 45.5 in <= 4 batches
    primary_rows = [r for r in all_rows if r["role"] == "PRIMARY"]
    arm_verdicts: dict[str, Any] = {}
    for ds_name in ("TTJ28", "VB200"):
        for aud in ("betting_cs_wr", "betting_cs_wor"):
            bad_inf = [
                r for r in primary_rows
                if r["dataset"] == ds_name and r["auditor"] == aud and r["batch_schedule"] == "inf" and r["eps_star"] >= 0.05
            ]
            max_t1_row = max(bad_inf, key=lambda r: r["certify_rate"])
            # Gate 1 passes if worst-case type-I 95% Wilson CI lower bound <= 0.05
            type1_pass = max_t1_row["certify_ci95_lo"] <= 0.05

            clean_b4 = [
                r for r in primary_rows
                if r["dataset"] == ds_name and r["auditor"] == aud and r["batch_schedule"] == "4" and r["eps_star"] == 0.0
            ][0]
            clean_inf = [
                r for r in primary_rows
                if r["dataset"] == ds_name and r["auditor"] == aud and r["batch_schedule"] == "inf" and r["eps_star"] == 0.0
            ][0]
            speed_pass = clean_b4["eq_mean"] <= (Q_FIXED / 2.0)

            min_cov_2s = min(
                r["cs_twosided_cov"] for r in primary_rows
                if r["dataset"] == ds_name and r["auditor"] == aud and r["batch_schedule"] == "inf"
            )
            arm_verdicts[f"{ds_name}__{aud}"] = {
                "max_type1_eps_ge_0.05_inf": max_t1_row["certify_rate"],
                "max_type1_ci95": [max_t1_row["certify_ci95_lo"], max_t1_row["certify_ci95_hi"]],
                "max_type1_at_eps_star": max_t1_row["eps_star"],
                "type1_gate_pass": type1_pass,
                "clean_power_b4": clean_b4["certify_rate"],
                "clean_eq_b4": clean_b4["eq_mean"],
                "clean_rounds_b4": clean_b4["rounds_mean"],
                "clean_eq_inf": clean_inf["eq_mean"],
                "speed_gate_pass_eq_le_45.5_in_le_4_batches": speed_pass,
                "min_twosided_cs_coverage": min_cov_2s,
                "arm_verdict": "SUPPORTED" if (type1_pass and speed_pass) else "NOT_SUPPORTED",
            }

    overall_verdict = (
        "SUPPORTED"
        if all(v["arm_verdict"] == "SUPPORTED" for v in arm_verdicts.values())
        else "NOT_SUPPORTED"
    )

    summary = {
        "date": "12-14-2026",
        "seed": SEED,
        "n_fleets_per_cell": N_FLEETS,
        "delta": DELTA,
        "q_fixed": Q_FIXED,
        "elapsed_seconds": elapsed,
        "overall_primary_verdict_eps_tol_0.05": overall_verdict,
        "primary_arm_verdicts": arm_verdicts,
        "information_theoretic_bounds": lb_summary,
        "total_rows_written": len(all_rows),
    }
    (LOGS_DIR / "exp06_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main() -> None:
    summary = run_study()
    print(f"=== EXPERIMENT 06 COMPLETE ({summary['elapsed_seconds']}s, {summary['total_rows_written']} rows) ===")
    print(f"Overall Primary Verdict (eps_tol=0.05, delta=0.05): {summary['overall_primary_verdict_eps_tol_0.05']}")
    print("\n--- Primary Arm Verdicts (eps_tol=0.05) ---")
    for k, v in summary["primary_arm_verdicts"].items():
        print(
            f"  {k:24s}: verdict={v['arm_verdict']:13s} | "
            f"max_T1={v['max_type1_eps_ge_0.05_inf']:.4f} (CI {v['max_type1_ci95']}) "
            f"[T1_pass={v['type1_gate_pass']}] | "
            f"clean_b4 E[q]={v['clean_eq_b4']:.2f} (inf={v['clean_eq_inf']:.2f}), "
            f"power={v['clean_power_b4']:.4f}, rounds={v['clean_rounds_b4']:.2f} "
            f"[speed_pass={v['speed_gate_pass_eq_le_45.5_in_le_4_batches']}] | "
            f"min_CS_cov={v['min_twosided_cs_coverage']:.4f}"
        )
    print("\n--- Information-Theoretic & Fixed-q Lower Bounds ---")
    for et_key, dss in summary["information_theoretic_bounds"].items():
        print(f"  {et_key}:")
        for ds_name, lb in dss.items():
            print(
                f"    {ds_name}: p0={lb['p0']:.4f}, p_tol={lb['p_tol']:.4f}, "
                f"Wald_WR_LB={lb['wald_wr_lower_bound_q']}, "
                f"Ideal_WoR_min_q={lb['ideal_hypergeom_wor_min_q']}, "
                f"Hoeff_UCB_q={lb['hoeffding_ucb_min_q']}, "
                f"LeanV2_Cheb_q={lb['lean_v2_chebyshev_min_q']}"
            )


if __name__ == "__main__":
    main()
