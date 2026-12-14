#!/usr/bin/env python3
"""
Experiment 08: Sequential ranking replay on saved public VeriBench per-task matrices.

Strictly read-only access to public VeriBench CSVs under:
  /Users/brandomiranda/veribench/experiments/200_vb255_master_contract_entailment_start_09Dec2026/results/paired.csv
  /Users/brandomiranda/veribench/experiments/201_vb255_testing_rule_sensitivity_start_09Dec2026/paired.csv

No private VeriBench data (veribench-6857-private-receipts / vb-priv-bmg) is ever read or referenced.

Implements and compares four evaluation procedures over 10,000 random task orderings (seed=20261214) at delta=0.05:
  (i)   fixed_full: Fixed full benchmark run (all K agents on all N tasks).
  (ii)  wsr_wor_uniform: Uniform random tasks (without replacement) + Waudby-Smith & Ramdas (2024)
        pairwise hedged betting e-process / Confidence Sequence (WoR, Thm 4).
  (iii) cost_aware_sh: Cost-aware successive halving (eliminates dominated agents online via WoR
        betting e-process so eliminated agents incur zero further evaluation cost).
  (iv)  discordance_iw: Zero-leakage discordance-targeted importance-weighted WoR sampling
        (estimates stratum discordance on a uniform pilot prefix, then oversamples high-discordance
        strata with exact WoR Horvitz-Thompson importance weighting).

Also computes:
  - Empirical anytime-valid 95% WSR WoR hedged betting CS coverage of each agent's full-benchmark mean.
  - Analytical and empirical minimum resolvable gap Delta_min on N=255 and extrapolated N=896.
  - Cover's (1965) exact imbalance potential forecaster phi(y) = min(ybar, 1-ybar) + C/sqrt(n)
    on each agent's binary task-outcome stream, verifying 0 expected-loss bound violations.
"""

from __future__ import annotations

import csv
import json
import math
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

# Reproducibility constants (locked in PROTOCOL.md)
SEED = 20261214
N_PERMS = 10_000
DELTA = 0.05

# Read-only public VeriBench paths
VB200_PAIRED = Path(
    "/Users/brandomiranda/veribench/experiments/"
    "200_vb255_master_contract_entailment_start_09Dec2026/results/paired.csv"
)
VB201_PAIRED = Path(
    "/Users/brandomiranda/veribench/experiments/"
    "201_vb255_testing_rule_sensitivity_start_09Dec2026/paired.csv"
)

EXP_DIR = Path(__file__).resolve().parent.parent
LOGS_DIR = EXP_DIR / "logs"
FIG_DIR = EXP_DIR / "figures"

AGENTS = ["t2_fable51", "codex", "t2_astra", "claude_code"]
AGENT_LABELS = {
    "t2_fable51": "Claude Fable 5.1 (Terminus 2)",
    "codex": "GPT-5.6 Sol (Codex CLI)",
    "t2_astra": "GPT-6 Astra (Terminus 2)",
    "claude_code": "Claude Opus 5 (Claude Code)",
}
MAP_201_TO_AGENT = {
    "Claude Fable 5.1": "t2_fable51",
    "GPT-5.6 Sol": "codex",
    "GPT-6 Astra": "t2_astra",
    "Claude Opus 5": "claude_code",
}

# Unit cost ($1/agent-task) and Exp-109-anchored heterogeneous sensitivity cost ($/task):
# From public Exp 109 (results.md): t2_fable51 = $2849.86/896 = $3.1806/task,
# t2_astra = $928.28/896 = $1.0360/task.
# Sensitivity assumption for native harnesses not in Exp 109's Vals cost table:
# claude_code (Claude Opus 5) mapped to Claude frontier tier ($3.1806/task);
# codex (GPT-5.6 Sol) mapped to OpenAI frontier tier ($1.0360/task).
UNIT_COSTS = np.array([1.0, 1.0, 1.0, 1.0], dtype=np.float64)
HETERO_COSTS = np.array([3.180647, 1.036027, 1.036027, 3.180647], dtype=np.float64)

# Public Exp 109 (896-task) completeness audit (never imputed; partial agents flagged)
EXP109_COMPLETENESS_AUDIT = [
    {"agent": "t2_fable51", "n_scored_896": 896, "status": "complete_IC_only (FSC/SCSC sealed)", "vals_cost_usd": 2849.86},
    {"agent": "t2_astra", "n_scored_896": 896, "status": "complete_IC_only (FSC/SCSC sealed)", "vals_cost_usd": 928.28},
    {"agent": "t2_deepseek", "n_scored_896": 896, "status": "complete_IC_only (FSC/SCSC sealed)", "vals_cost_usd": 126.68},
    {"agent": "t2_glm", "n_scored_896": 896, "status": "complete_IC_only (FSC/SCSC sealed)", "vals_cost_usd": 442.19},
    {"agent": "t2_kimik3", "n_scored_896": 739, "status": "PARTIAL (157 IndustrySet missing; never imputed)", "vals_cost_usd": 641.48},
    {"agent": "t2_grok47", "n_scored_896": 450, "status": "PARTIAL (446 missing; never imputed)", "vals_cost_usd": 1368.51},
    {"agent": "terminus2_qwen", "n_scored_896": 275, "status": "PARTIAL (621 missing; never imputed)", "vals_cost_usd": 495.03},
    {"agent": "t2_mistral", "n_scored_896": 125, "status": "PARTIAL (771 missing; never imputed)", "vals_cost_usd": 1313.83},
    {"agent": "t2_gemini_frontier", "n_scored_896": None, "status": "EXCLUDED (private internal Google model)", "vals_cost_usd": None},
]


def task_macro_stratum(task_name: str) -> int:
    """Zero-leakage macro-stratum determined solely by task ID prefix.

    0 = security_set (N=136)
    1 = core_non_security (easy_set, cs_set, humaneval_set, realcode_set; N=40)
    2 = industry_set (all *_real / *_synthetic IndustrySet splits; N=79)
    """
    prefix = task_name.split("/")[0] if "/" in task_name else task_name
    if prefix == "security_set":
        return 0
    if prefix in {"easy_set", "cs_set", "humaneval_set", "realcode_set"}:
        return 1
    return 2


def load_public_vb255_matrices() -> Tuple[List[str], np.ndarray, Dict[str, np.ndarray]]:
    """Load complete public 255x4 VeriBench matrices from Exp 200 and Exp 201."""
    if not VB200_PAIRED.exists():
        raise FileNotFoundError(f"Missing public Exp 200 CSV: {VB200_PAIRED}")
    if not VB201_PAIRED.exists():
        raise FileNotFoundError(f"Missing public Exp 201 CSV: {VB201_PAIRED}")

    with open(VB200_PAIRED, newline="") as f:
        rows200 = list(csv.DictReader(f))
    with open(VB201_PAIRED, newline="") as f:
        rows201 = list(csv.DictReader(f))

    tasks = sorted({r["task"] for r in rows200})
    tasks201 = sorted({r["task"] for r in rows201})
    assert tasks == tasks201, f"Task mismatch between Exp 200 ({len(tasks)}) and Exp 201 ({len(tasks201)})"
    assert len(tasks) == 255, f"Expected 255 tasks, got {len(tasks)}"

    t_idx = {t: i for i, t in enumerate(tasks)}
    a_idx = {a: i for i, a in enumerate(AGENTS)}

    n = len(tasks)
    k = len(AGENTS)
    m_baseline = np.full((n, k), np.nan, dtype=np.float64)
    m_master = np.full((n, k), np.nan, dtype=np.float64)
    for r in rows200:
        i = t_idx[r["task"]]
        j = a_idx[r["solver"]]
        m_baseline[i, j] = float(int(r["baseline_C"]))
        m_master[i, j] = 1.0 if r["signed_outcome"] == "proved" else 0.0

    m_test_low = np.full((n, k), np.nan, dtype=np.float64)
    m_suite_joint = np.full((n, k), np.nan, dtype=np.float64)
    for r in rows201:
        i = t_idx[r["task"]]
        j = a_idx[MAP_201_TO_AGENT[r["model"]]]
        m_test_low[i, j] = float(r["test_low"])
        m_suite_joint[i, j] = float(int(r["suite_joint"]))

    for name, mat in [
        ("vb255_baseline_C", m_baseline),
        ("vb255_master_proved", m_master),
        ("vb255_test_low", m_test_low),
        ("vb255_suite_joint", m_suite_joint),
    ]:
        assert not np.isnan(mat).any(), f"Incomplete matrix {name}: found NaNs"
        assert np.all((mat >= 0.0) & (mat <= 1.0)), f"Matrix {name} out of [0, 1]"

    strata = np.array([task_macro_stratum(t) for t in tasks], dtype=np.int64)
    matrices = {
        "vb255_baseline_C": m_baseline,
        "vb255_master_proved": m_master,
        "vb255_test_low": m_test_low,
        "vb255_suite_joint": m_suite_joint,
    }
    return tasks, strata, matrices


def wsr_wor_directed_eprocess_matrix(
    M: np.ndarray,
    perms: np.ndarray,
    alpha: float,
    c_cap: float = 0.75,
) -> np.ndarray:
    """
    Vectorized Waudby-Smith & Ramdas (2024) without-replacement (WoR) directed betting e-process.

    For each permutation r in [0, B) and ordered pair (a, b) with a != b:
      Z_t = (X_{a, pi_r(t)} - X_{b, pi_r(t)} + 1) / 2 in [0, 1].
    Tests H0: mean(Z) <= 1/2 (i.e. Delta_{ab} <= 0) at level alpha.
    Returns cert_step of shape (B, K, K) where cert_step[r, a, b] in {1, ..., N, N+1}
    is the first step t where a is certified strictly better than b (or N+1 if never certified
    strictly before exhaustion of all N tasks).

    Validity:
      At step t (1-indexed), given prefix sum S_{t-1} = sum_{i=1}^{t-1} Z_i:
      Null conditional mean m_t = (N * 0.5 - S_{t-1}) / (N - t + 1).
      - If m_t < 0, then S_{t-1} > N/2, so even if all remaining Z_i = 0, full-pop mean > 1/2:
        deterministically certified at step t-1 (recorded as max(1, t-1)).
      - Otherwise, with F_{t-1}-predictable bet lambda_t in [0, c_cap / m_t],
        E[1 + lambda_t (Z_t - m_t) | F_{t-1}] <= 1 under H0.
        By Ville's inequality, P(exists t: E_t >= 1/alpha) <= alpha.
    """
    n, k = M.shape
    b = perms.shape[0]
    thresh = 1.0 / alpha
    log_thresh = math.log(thresh)

    cert_step = np.full((b, k, k), n + 1, dtype=np.int32)

    for a in range(k):
        for b_idx in range(k):
            if a == b_idx:
                continue
            z_pop = 0.5 * (M[:, a] - M[:, b_idx] + 1.0)  # shape (N,), in [0, 1]
            # Gather permuted Z: shape (B, N)
            z = z_pop[perms]

            log_e = np.zeros(b, dtype=np.float64)
            s_prev = np.zeros(b, dtype=np.float64)
            sum_sq_dev = np.zeros(b, dtype=np.float64)
            first_cert = np.full(b, n + 1, dtype=np.int32)
            active = np.ones(b, dtype=bool)

            for t in range(1, n + 1):
                if not active.any():
                    break
                rem = n - t + 1
                m_t = (0.5 * n - s_prev) / rem

                # Deterministic WoR certification: S_{t-1} > N/2 => m_t < 0
                det_hit = active & (m_t < -1e-12)
                if det_hit.any():
                    first_cert[det_hit] = max(1, t - 1)
                    active[det_hit] = False
                    if not active.any():
                        break

                # Predictable plug-in mean & variance from prefix (1..t-1)
                mu_hat = (0.5 + s_prev) / t
                # Regularized empirical variance (always strictly positive)
                var_hat = (0.25 + sum_sq_dev) / t

                # Predictable Kelly / GROW-style bet for H0: m <= m_t, clipped to [0, c_cap / m_t]
                edge = np.maximum(0.0, mu_hat - m_t)
                lam_raw = edge / (var_hat + edge * edge + 1e-12)
                # Safe upper bound so 1 + lam * (0 - m_t) >= 1 - c_cap > 0
                safe_m = np.maximum(m_t, 1e-9)
                lam = np.minimum(lam_raw, c_cap / safe_m)
                # If m_t > 1 (null impossible in opposite direction, i.e., a cannot beat b), lam = 0
                lam = np.where((m_t <= 0.0) | (m_t >= 1.0), 0.0, lam)

                zt = z[:, t - 1]
                factor = 1.0 + lam * (zt - m_t)
                factor = np.maximum(factor, 1e-15)
                log_e = np.where(active, log_e + np.log(factor), log_e)

                # Update sufficient stats for next step
                mu_after = (0.5 + s_prev + zt) / (t + 1)
                sum_sq_dev = sum_sq_dev + (zt - mu_after) ** 2
                s_prev = s_prev + zt

                # Check threshold crossing (or deterministic cert right after observing zt)
                det_after = (rem > 1) & (s_prev > 0.5 * n + 1e-12)
                hit = active & ((log_e >= log_thresh) | det_after)
                if hit.any():
                    first_cert[hit] = t
                    active[hit] = False

            cert_step[:, a, b_idx] = first_cert

    return cert_step


def evaluate_uniform_and_sh(
    M: np.ndarray,
    perms: np.ndarray,
    delta: float = DELTA,
) -> Dict[str, dict]:
    """Evaluate procedures (i) fixed_full, (ii) wsr_wor_uniform, (iii) cost_aware_sh."""
    n, k = M.shape
    b = perms.shape[0]
    true_means = M.mean(axis=0)
    true_winner = int(np.argmax(true_means))
    alpha_pair = delta / (k - 1)

    cert_step = wsr_wor_directed_eprocess_matrix(M, perms, alpha=alpha_pair)

    # --- Procedure (i): Fixed full run ---
    full_unit_cost = float(n * UNIT_COSTS.sum())
    full_hetero_cost = float(n * HETERO_COSTS.sum())
    res_fixed = {
        "procedure": "fixed_full",
        "mean_tasks": float(n),
        "tasks_ci95": [float(n), float(n)],
        "median_tasks": float(n),
        "mean_evals": float(n * k),
        "evals_ci95": [float(n * k), float(n * k)],
        "rel_cost_unit": 1.0,
        "rel_cost_unit_ci95": [1.0, 1.0],
        "mean_cost_hetero_usd": full_hetero_cost,
        "rel_cost_hetero": 1.0,
        "rel_cost_hetero_ci95": [1.0, 1.0],
        "certified_early_rate": 0.0,
        "miss_rate": 0.0,
        "miss_rate_ci95": [0.0, 0.0],
    }

    # --- Procedure (ii): Uniform random tasks + WSR WoR pairwise betting CS ---
    # Agent a is certified top-1 at step max_{b != a} cert_step[r, a, b].
    # Ignore diagonal by setting diag to 0.
    cs_no_diag = cert_step.copy()
    for a in range(k):
        cs_no_diag[:, a, a] = 0
    agent_cert_time = cs_no_diag.max(axis=2)  # shape (B, K)
    best_cert_time = agent_cert_time.min(axis=1)  # shape (B,)
    certified_early = best_cert_time <= n
    chosen_agent = np.where(certified_early, np.argmin(agent_cert_time, axis=1), true_winner)
    tasks_used_u = np.minimum(best_cert_time, n).astype(np.float64)
    evals_used_u = tasks_used_u * k
    cost_hetero_u = tasks_used_u * HETERO_COSTS.sum()
    misses_u = (chosen_agent != true_winner).astype(np.float64)

    res_uniform = _summarize_runs(
        "wsr_wor_uniform",
        tasks_used_u,
        evals_used_u,
        cost_hetero_u,
        certified_early.astype(np.float64),
        misses_u,
        full_unit_cost,
        full_hetero_cost,
    )

    # --- Procedure (iii): Cost-aware successive halving (online elimination) ---
    # Agent b is eliminated at the first step t where some currently active a certifies a > b.
    # To simulate exact sequential elimination with active set A_t:
    elim_time = np.full((b, k), n, dtype=np.int32)
    chosen_sh = np.full(b, true_winner, dtype=np.int32)
    cert_early_sh = np.zeros(b, dtype=np.float64)

    # Exact simulation over B permutations (fast: K=4, only up to 3 elimination events per perm!)
    # At each permutation, sort all (cert_step[r, a, b], a, b) events <= n.
    # Actually we can vectorize cleanly in <= K-1 rounds:
    # Since K=4, in each step we find the earliest elimination among active agents.
    active_mask = np.ones((b, k), dtype=bool)
    # Mask self pairs with n+1
    cs_events = cert_step.copy()
    for a in range(k):
        cs_events[:, a, a] = n + 1

    for _ in range(k - 1):
        # For each perm, find earliest event (a, b) with both a and b currently active
        # Shape (B, K, K)
        pair_active = active_mask[:, :, None] & active_mask[:, None, :]
        masked_events = np.where(pair_active, cs_events, n + 1)
        # Earliest time each b is eliminated by ANY active a
        min_t_for_b = masked_events.min(axis=1)  # shape (B, K)
        # Earliest elimination across all active b
        next_t = min_t_for_b.min(axis=1)  # shape (B,)
        has_event = next_t <= n
        if not has_event.any():
            break
        # Eliminate any b whose min_t_for_b == next_t (if multiple tie at exact same step,
        # keep at least one survivor: do not eliminate the eliminator if mutual, though impossible)
        to_elim = (min_t_for_b == next_t[:, None]) & has_event[:, None]
        # Guard against eliminating all remaining agents on a tie (never happens for valid supermartingales, but safe)
        would_empty = (active_mask & ~to_elim).sum(axis=1) == 0
        if would_empty.any():
            # Keep first active agent
            for r in np.where(would_empty)[0]:
                first_act = int(np.where(active_mask[r])[0][0])
                to_elim[r, first_act] = False
        elim_time = np.where(to_elim, next_t[:, None], elim_time)
        active_mask = active_mask & ~to_elim

    # Remaining active agents after all eliminations
    n_surv = active_mask.sum(axis=1)
    single_surv = n_surv == 1
    cert_early_sh = single_surv.astype(np.float64)
    # When 1 survivor remains, the procedure stops at the last elimination step!
    # The survivor's evaluation stops at max_{b != surv} elim_time[r, b] (which is <= n).
    # For perms with >1 survivor, remaining survivors run to n.
    tasks_sh = np.full(b, float(n), dtype=np.float64)
    evals_sh = np.zeros(b, dtype=np.float64)
    cost_hetero_sh = np.zeros(b, dtype=np.float64)

    # For single_surv: survivor's stop time is max elimination time among eliminated agents
    elim_only = np.where(~active_mask, elim_time, 0)
    last_elim_t = elim_only.max(axis=1)  # shape (B,)
    agent_run_t = np.where(active_mask & single_surv[:, None], last_elim_t[:, None], elim_time)
    tasks_sh = np.where(single_surv, last_elim_t.astype(np.float64), float(n))
    evals_sh = agent_run_t.sum(axis=1).astype(np.float64)
    cost_hetero_sh = (agent_run_t * HETERO_COSTS[None, :]).sum(axis=1)
    emp_final = cum_scores[:, -1, :]
    best_surv = np.argmax(np.where(active_mask, emp_final, -np.inf), axis=1)
    chosen_sh = np.where(single_surv, np.argmax(active_mask, axis=1), best_surv)
    misses_sh = (chosen_sh != true_winner).astype(np.float64)

    res_sh = _summarize_runs(
        "cost_aware_sh",
        tasks_sh,
        evals_sh,
        cost_hetero_sh,
        cert_early_sh,
        misses_sh,
        full_unit_cost,
        full_hetero_cost,
    )

    return {
        "fixed_full": res_fixed,
        "wsr_wor_uniform": res_uniform,
        "cost_aware_sh": res_sh,
    }


def evaluate_discordance_iw(
    M: np.ndarray,
    strata: np.ndarray,
    n_perms: int = N_PERMS,
    delta: float = DELTA,
    pilot_m0: int = 40,
    min_prob_ratio: float = 0.5,
    c_cap: float = 0.75,
    seed: int = SEED + 101,
) -> dict:
    """
    Procedure (iv): Zero-leakage discordance-targeted importance-weighted WoR sampling.

    Stage 1 (t = 1..pilot_m0): Uniform without-replacement pilot draw.
      Compute empirical stratum discordance q_hat_s (fraction of pilot tasks in stratum s
      where not all agents agree) strictly from Stage 1 (zero leakage).
    Stage 2 (t = pilot_m0+1..N): At each step t, let n_{s,t} be remaining unobserved tasks
      in stratum s, R_t = sum_s n_{s,t}, f_{s,t} = n_{s,t} / R_t.
      Set sampling distribution p_{s,t} proportional to f_{s,t} * sqrt(q_hat_s + 0.05),
      blended with f_{s,t} so that f_{s,t} / p_{s,t} <= W_max = 1 / min_prob_ratio = 2.0.
      Draw stratum S_t ~ p_{.,t}, then a uniform remaining task tau_t from S_t (without replacement).
      The importance-weighted difference D_tilde_t = (f_{S_t,t} / p_{S_t,t}) * (X_{a,tau_t} - X_{b,tau_t})
      satisfies:
        E[D_tilde_t | F_{t-1}] = (N * Delta_{ab} - sum_{i<t} D_{tau_i}) / (N - t + 1)
      and |D_tilde_t| <= W_t = max_{s: n_{s,t}>0} (f_{s,t} / p_{s,t}).
      Under H0: Delta_{ab} <= 0, the conditional mean is <= m_{D,t} = -sum_{i<t} D_{tau_i} / (N - t + 1),
      so E[1 + lambda_t (D_tilde_t - m_{D,t}) | F_{t-1}] <= 1 for predictable
      0 <= lambda_t <= c_cap / (W_t + m_{D,t}).
    """
    rng = np.random.default_rng(seed)
    n, k = M.shape
    n_strata = int(strata.max()) + 1
    alpha_pair = delta / (k - 1)
    log_thresh = math.log(1.0 / alpha_pair)
    true_winner = int(np.argmax(M.mean(axis=0)))

    # Pre-group task indices by stratum
    stratum_tasks = [np.where(strata == s)[0] for s in range(n_strata)]
    stratum_sizes = np.array([len(st) for st in stratum_tasks], dtype=np.int32)

    # Precompute pairwise diffs D_pop[tau, a, b] = M[tau, a] - M[tau, b] in [-1, 1]
    D_pop = M[:, :, None] - M[:, None, :]  # (N, K, K)
    any_disc_pop = (M.max(axis=1) - M.min(axis=1) > 1e-12).astype(np.float64)

    tasks_used = np.full(n_perms, float(n), dtype=np.float64)
    evals_used = np.zeros(n_perms, dtype=np.float64)
    cost_hetero = np.zeros(n_perms, dtype=np.float64)
    cert_early = np.zeros(n_perms, dtype=np.float64)
    misses = np.zeros(n_perms, dtype=np.float64)

    # Vectorize in chunks of 500 permutations for fast execution and low memory
    chunk_size = 500
    for start in range(0, n_perms, chunk_size):
        b = min(chunk_size, n_perms - start)
        # For each perm in chunk, draw random order within each stratum
        # and a random uniform pilot of size pilot_m0 across all N tasks.
        # Cleanest zero-leakage WoR implementation:
        # 1. Generate a uniform permutation of 0..N-1 for Stage 1 (take first pilot_m0).
        # 2. Remaining tasks per stratum are kept in their shuffled order!
        order = np.argsort(rng.random((b, n)), axis=1)
        pilot = order[:, :pilot_m0]  # (b, m0)
        rest = order[:, pilot_m0:]  # (b, N - m0)

        # Compute pilot stratum discordance q_hat[r, s] strictly from pilot
        pilot_strata = strata[pilot]  # (b, m0)
        pilot_disc = any_disc_pop[pilot]  # (b, m0)
        q_hat = np.zeros((b, n_strata), dtype=np.float64)
        for s in range(n_strata):
            mask_s = pilot_strata == s
            cnt_s = mask_s.sum(axis=1)
            disc_s = (pilot_disc * mask_s).sum(axis=1)
            # Laplace-smoothed pilot discordance
            q_hat[:, s] = (disc_s + 0.5) / (cnt_s + 1.0)

        # Build per-stratum queues for Stage 2 from `rest`
        # For each perm r and stratum s, store indices of remaining tasks in a padded array
        rest_strata = strata[rest]  # (b, N - m0)
        rem_counts = np.zeros((b, n_strata), dtype=np.int32)
        for s in range(n_strata):
            rem_counts[:, s] = (rest_strata == s).sum(axis=1)

        # Extract per-stratum queues: list of (b, max_len_s) arrays
        queues = []
        ptrs = np.zeros((b, n_strata), dtype=np.int32)
        for s in range(n_strata):
            max_len = int(rem_counts[:, s].max()) if b > 0 else 0
            q_arr = np.zeros((b, max(1, max_len)), dtype=np.int32)
            for r in range(b):
                idxs = rest[r, rest_strata[r] == s]
                if len(idxs) > 0:
                    q_arr[r, : len(idxs)] = idxs
            queues.append(q_arr)

        # State for pairwise e-processes (b, K, K)
        log_e = np.zeros((b, k, k), dtype=np.float64)
        sum_d = np.zeros((b, k, k), dtype=np.float64)  # unweighted sum of D_{tau_i}
        sum_w_d = np.zeros((b, k, k), dtype=np.float64)  # sum of D_tilde_i
        sum_w_d2 = np.zeros((b, k, k), dtype=np.float64)  # sum of D_tilde_i^2
        cert_mat = np.zeros((b, k, k), dtype=bool)
        active_perm = np.ones(b, dtype=bool)
        stop_t = np.full(b, n, dtype=np.int32)
        winner_perm = np.full(b, true_winner, dtype=np.int32)
        early_perm = np.zeros(b, dtype=bool)

        row_idx = np.arange(b)

        for t in range(1, n + 1):
            if not active_perm.any():
                break
            rem_total = n - t + 1

            if t <= pilot_m0:
                tau_t = pilot[:, t - 1]  # (b,)
                w_t = np.ones(b, dtype=np.float64)
                W_max_t = np.ones(b, dtype=np.float64)
            else:
                # Compute f_{s,t} = rem_counts / rem_total
                f_st = rem_counts / float(rem_total)  # (b, S)
                has_s = rem_counts > 0
                raw_p = np.where(has_s, f_st * np.sqrt(q_hat + 0.05), 0.0)
                raw_sum = np.maximum(raw_p.sum(axis=1, keepdims=True), 1e-12)
                p_raw = raw_p / raw_sum
                # Blend with f_st so p_{s,t} >= min_prob_ratio * f_{s,t} => w <= 1/min_prob_ratio
                p_st = (1.0 - min_prob_ratio) * p_raw + min_prob_ratio * f_st
                p_st = np.where(has_s, p_st, 0.0)
                p_st = p_st / np.maximum(p_st.sum(axis=1, keepdims=True), 1e-12)

                # Draw stratum S_t ~ p_st
                u = rng.random(b)
                cdf = np.cumsum(p_st, axis=1)
                s_draw = np.argmax(u[:, None] <= cdf, axis=1)
                # Pop next task from queue of s_draw
                tau_t = np.zeros(b, dtype=np.int32)
                for s in range(n_strata):
                    m_s = (s_draw == s) & active_perm
                    if m_s.any():
                        r_s = np.where(m_s)[0]
                        tau_t[r_s] = queues[s][r_s, ptrs[r_s, s]]
                        ptrs[r_s, s] += 1
                        rem_counts[r_s, s] -= 1
                # Importance weight f_{S_t, t} / p_{S_t, t}
                f_chosen = f_st[row_idx, s_draw]
                p_chosen = np.maximum(p_st[row_idx, s_draw], 1e-12)
                w_t = np.where(active_perm, f_chosen / p_chosen, 1.0)
                # Predictable max weight W_max_t = max_{s: has_s} f_{s,t} / p_{s,t}
                ratios = np.where(has_s, f_st / np.maximum(p_st, 1e-12), 0.0)
                W_max_t = np.maximum(ratios.max(axis=1), 1.0)

            # Null conditional mean of remaining unweighted population: m_D = -sum_d / rem_total
            m_d = -sum_d / float(rem_total)  # (b, K, K)

            # Deterministic WoR certification: sum_d > rem_total (i.e. m_d < -1.0)
            det_prev = m_d < -1.0 - 1e-12
            cert_mat |= det_prev

            # Predictable Kelly-style bet on D_tilde_t - m_d
            mu_hat = sum_w_d / float(t)
            var_hat = (1.0 + sum_w_d2) / float(t)
            edge = np.maximum(0.0, mu_hat - m_d)
            lam_raw = edge / (var_hat + edge * edge + 1e-12)
            # Safe bound: 1 + lam * (-W_max_t - m_d) >= 1 - c_cap > 0
            denom_safe = np.maximum(W_max_t[:, None, None] + m_d, 1e-9)
            lam = np.minimum(lam_raw, c_cap / denom_safe)
            lam = np.where((m_d <= -1.0) | (m_d >= 1.0), 0.0, lam)

            # Observe D_t = D_pop[tau_t] of shape (b, K, K)
            d_t = D_pop[tau_t]
            d_tilde = d_t * w_t[:, None, None]

            factor = 1.0 + lam * (d_tilde - m_d)
            factor = np.maximum(factor, 1e-15)
            log_e = np.where(active_perm[:, None, None], log_e + np.log(factor), log_e)

            sum_d = np.where(active_perm[:, None, None], sum_d + d_t, sum_d)
            sum_w_d = np.where(active_perm[:, None, None], sum_w_d + d_tilde, sum_w_d)
            sum_w_d2 = np.where(active_perm[:, None, None], sum_w_d2 + d_tilde * d_tilde, sum_w_d2)

            # Deterministic certification after observing tau_t: sum_d > N - t
            det_after = (rem_total > 1) & (sum_d > float(rem_total - 1) + 1e-12)
            cert_mat |= (log_e >= log_thresh) | det_after
            # Set diagonal to True so row.all() checks all b != a
            for a in range(k):
                cert_mat[:, a, a] = True

            # Check if any agent beats all others
            top1_found = cert_mat.all(axis=2)  # (b, K)
            any_top1 = top1_found.any(axis=1) & active_perm
            if any_top1.any():
                stop_t[any_top1] = t
                winner_perm[any_top1] = np.argmax(top1_found[any_top1], axis=1)
                early_perm[any_top1] = True
                active_perm[any_top1] = False

        end = start + b
        tasks_used[start:end] = stop_t.astype(np.float64)
        evals_used[start:end] = stop_t.astype(np.float64) * k
        cost_hetero[start:end] = stop_t.astype(np.float64) * HETERO_COSTS.sum()
        cert_early[start:end] = early_perm.astype(np.float64)
        misses[start:end] = (winner_perm != true_winner).astype(np.float64)

    full_unit_cost = float(n * UNIT_COSTS.sum())
    full_hetero_cost = float(n * HETERO_COSTS.sum())
    return _summarize_runs(
        "discordance_iw",
        tasks_used,
        evals_used,
        cost_hetero,
        cert_early,
        misses,
        full_unit_cost,
        full_hetero_cost,
    )


def _summarize_runs(
    name: str,
    tasks_used: np.ndarray,
    evals_used: np.ndarray,
    cost_hetero: np.ndarray,
    cert_early: np.ndarray,
    misses: np.ndarray,
    full_unit_cost: float,
    full_hetero_cost: float,
) -> dict:
    """Summarize 10,000-permutation metrics with 95% normal/Wilson CIs for means/rates."""
    b = len(tasks_used)
    z95 = 1.959963984540054

    def mean_ci(arr: np.ndarray) -> Tuple[float, List[float]]:
        m = float(arr.mean())
        se = float(arr.std(ddof=1) / math.sqrt(b))
        return m, [m - z95 * se, m + z95 * se]

    def wilson_ci(p: float, n_obs: int) -> List[float]:
        denom = 1.0 + z95 * z95 / n_obs
        center = (p + z95 * z95 / (2.0 * n_obs)) / denom
        half = (z95 / denom) * math.sqrt(p * (1.0 - p) / n_obs + z95 * z95 / (4.0 * n_obs * n_obs))
        return [max(0.0, center - half), min(1.0, center + half)]

    mt, mt_ci = mean_ci(tasks_used)
    me, me_ci = mean_ci(evals_used)
    rc_u, rc_u_ci = mean_ci(evals_used / full_unit_cost)
    ch, _ = mean_ci(cost_hetero)
    rc_h, rc_h_ci = mean_ci(cost_hetero / full_hetero_cost)
    miss_p = float(misses.mean())
    miss_ci = wilson_ci(miss_p, b)

    return {
        "procedure": name,
        "mean_tasks": mt,
        "tasks_ci95": mt_ci,
        "median_tasks": float(np.median(tasks_used)),
        "mean_evals": me,
        "evals_ci95": me_ci,
        "rel_cost_unit": rc_u,
        "rel_cost_unit_ci95": rc_u_ci,
        "mean_cost_hetero_usd": ch,
        "rel_cost_hetero": rc_h,
        "rel_cost_hetero_ci95": rc_h_ci,
        "certified_early_rate": float(cert_early.mean()),
        "miss_rate": miss_p,
        "miss_rate_ci95": miss_ci,
    }


def wsr_wor_cs_coverage(
    M: np.ndarray,
    perms: np.ndarray,
    delta: float = DELTA,
    c_cap: float = 0.75,
) -> Dict[str, dict]:
    """
    Verify anytime-valid 95% WSR WoR hedged betting Confidence Sequence coverage of each agent's
    full-benchmark mean mu_a over all B permutations.

    At the true finite-population mean mu_a:
      K_t(mu_a) = 0.5 * K_t^+(mu_a) + 0.5 * K_t^-(mu_a)
    is a nonnegative martingale with E[K_0] = 1, so mu_a is covered for all t=1..N iff
    max_{1<=t<=N} K_t(mu_a) < 1/delta.
    """
    n, k = M.shape
    b = perms.shape[0]
    thresh = 1.0 / delta
    out = {}

    for a in range(k):
        x_pop = M[:, a]
        mu = float(x_pop.mean())
        x = x_pop[perms]  # (B, N)

        k_plus = np.ones(b, dtype=np.float64)
        k_minus = np.ones(b, dtype=np.float64)
        max_k = np.ones(b, dtype=np.float64)
        s_prev = np.zeros(b, dtype=np.float64)
        sum_sq = np.zeros(b, dtype=np.float64)

        for t in range(1, n + 1):
            rem = n - t + 1
            m_t = (n * mu - s_prev) / rem
            # True finite-population mean always satisfies 0 <= m_t <= 1
            mu_hat = (0.5 + s_prev) / t
            var_hat = (0.25 + sum_sq) / t

            # Predictable empirical-Bernstein / WSR (2024) eq. (14) bet
            lam_base = np.sqrt(2.0 * math.log(2.0 / delta) / (var_hat * t * math.log(t + 1.0)))
            lam_p = np.where(m_t > 1e-12, np.minimum(lam_base, c_cap / np.maximum(m_t, 1e-12)), 0.0)
            lam_m = np.where(1.0 - m_t > 1e-12, np.minimum(lam_base, c_cap / np.maximum(1.0 - m_t, 1e-12)), 0.0)

            xt = x[:, t - 1]
            k_plus = k_plus * np.maximum(1.0 + lam_p * (xt - m_t), 0.0)
            k_minus = k_minus * np.maximum(1.0 - lam_m * (xt - m_t), 0.0)
            k_hedged = 0.5 * k_plus + 0.5 * k_minus
            max_k = np.maximum(max_k, k_hedged)

            mu_after = (0.5 + s_prev + xt) / (t + 1)
            sum_sq = sum_sq + (xt - mu_after) ** 2
            s_prev = s_prev + xt

        covered = (max_k < thresh).astype(np.float64)
        cov_rate = float(covered.mean())
        z95 = 1.959963984540054
        denom = 1.0 + z95 * z95 / b
        center = (cov_rate + z95 * z95 / (2.0 * b)) / denom
        half = (z95 / denom) * math.sqrt(cov_rate * (1.0 - cov_rate) / b + z95 * z95 / (4.0 * b * b))
        out[AGENTS[a]] = {
            "true_mean": mu,
            "anytime_coverage": cov_rate,
            "coverage_ci95": [max(0.0, center - half), min(1.0, center + half)],
            "miscoverage_rate": 1.0 - cov_rate,
        }
    return out


def compute_resolution_limit(
    q_values: List[float],
    n_values: List[int],
    delta: float = DELTA,
    k_agents: int = 4,
    n_sim: int = 2_000,
    seed: int = SEED + 202,
) -> dict:
    """
    Compute analytical fixed-n and empirical sequential WSR WoR minimum resolvable gaps.

    - Analytical fixed-n (80% power, one-sided alpha = delta/(K-1)):
        Delta_min_fixed = (z_{1-alpha} + z_{0.8}) * sqrt(q / N)
    - Empirical sequential WSR WoR (N=255, K=4 -> alpha = delta/3):
        Sweep synthetic paired ternary populations D in {-1, 0, +1} of size N with
        discordance q and gap Delta, finding:
          (a) Delta_min_80pct: smallest Delta with >= 80% early certification before N
          (b) Delta_min_2x: smallest Delta achieving >= 2x savings (mean tasks <= N/2).
    """
    alpha = delta / (k_agents - 1)
    # Normal quantiles (exact constants for standard levels)
    # z_{1 - 0.05/3} = z_{0.9833333} = 2.128045234
    # z_{1 - 0.05} = z_{0.95} = 1.644853627
    # z_{0.80} = 0.841621234
    z_alpha_bonf = 2.128045234
    z_alpha_pair = 1.644853627
    z_power80 = 0.841621234

    analytical = []
    for n in n_values:
        for q in q_values:
            d_bonf = (z_alpha_bonf + z_power80) * math.sqrt(q / n)
            d_pair = (z_alpha_pair + z_power80) * math.sqrt(q / n)
            analytical.append({
                "N": n,
                "discordance_q": q,
                "delta_min_fixed_bonf_K4": d_bonf,
                "delta_min_fixed_single_pair": d_pair,
            })

    # Empirical WSR WoR resolution sweep at N=255 for observed q in [0.11, 0.13, 0.20]
    rng = np.random.default_rng(seed)
    n_pop = 255
    perms = np.argsort(rng.random((n_sim, n_pop)), axis=1)
    sweep_rows = []
    for q in [0.11, 0.13, 0.20]:
        n_disc = int(round(q * n_pop))
        for delta_gap in np.linspace(0.02, 0.26, 13):
            # Construct exact finite population of D in {-1, 0, +1} with discordance ~ q and mean ~ delta_gap
            # n_pos + n_neg = n_disc, n_pos - n_neg = round(delta_gap * n_pop)
            diff_cnt = int(round(delta_gap * n_pop))
            if diff_cnt > n_disc:
                n_pos = diff_cnt
                n_neg = 0
            else:
                n_pos = (n_disc + diff_cnt) // 2
                n_neg = n_disc - n_pos
            if n_pos + n_neg > n_pop:
                continue
            d_vec = np.zeros(n_pop, dtype=np.float64)
            d_vec[:n_pos] = 1.0
            d_vec[n_pos : n_pos + n_neg] = -1.0
            realized_delta = float(d_vec.mean())
            realized_q = float((d_vec != 0).mean())

            # Construct 2-agent matrix whose difference is d_vec (pair test at alpha = delta/(K-1))
            M_syn = np.zeros((n_pop, 2), dtype=np.float64)
            M_syn[d_vec == 1.0, 0] = 1.0
            M_syn[d_vec == -1.0, 1] = 1.0
            cs = wsr_wor_directed_eprocess_matrix(M_syn, perms, alpha=alpha)
            t_cert = cs[:, 0, 1]  # step where agent 0 beats agent 1
            early = t_cert <= n_pop
            t_stop = np.minimum(t_cert, n_pop).astype(np.float64)
            sweep_rows.append({
                "target_q": q,
                "realized_q": realized_q,
                "realized_delta": realized_delta,
                "early_cert_rate": float(early.mean()),
                "mean_tasks": float(t_stop.mean()),
                "rel_cost": float(t_stop.mean() / n_pop),
                "speedup": float(n_pop / t_stop.mean()),
            })

    return {"analytical": analytical, "empirical_sweep_N255": sweep_rows}


def cover_imbalance_forecaster(y: np.ndarray, C: float) -> dict:
    """
    Exact Cover (1965) imbalance potential forecaster for binary sequence y in {0, 1}^n:
      phi_n(y) = min(k, n - k) / n + C / sqrt(n),  where k = sum(y).

    Uses exact arbitrary-precision integer binomial sums (zero approximation error) to compute
      G(s, r) = E_{E ~ Bin(r, 1/2)} [min(s + E, n - (s + E)) / n] + C / sqrt(n)
    and randomized prediction probability
      q_t = 1/2 + (n/2) * (G(s, n - t) - G(s + 1, n - t)) in [0, 1].
    """
    y_int = np.asarray(y, dtype=np.int64)
    assert np.all((y_int == 0) | (y_int == 1)), "Cover forecaster requires binary {0, 1} stream"
    n = len(y_int)
    shift = C / math.sqrt(n)

    # Precompute log2(comb(r, j)) or exact integer sums? For n=255, Python int math.comb is exact and fast!
    # Cache binomial rows for r = 0..n
    binom_rows: List[List[int]] = [[1]]
    for r in range(1, n + 1):
        prev = binom_rows[-1]
        row = [1] + [prev[j - 1] + prev[j] for j in range(1, r)] + [1]
        binom_rows.append(row)

    def expected_min_frac(s: int, r: int) -> float:
        """Exact E[min(s + E, n - s - E)] / n for E ~ Bin(r, 1/2)."""
        row = binom_rows[r]
        num = 0
        for j, coeff in enumerate(row):
            k_tot = s + j
            num += coeff * (k_tot if k_tot <= n - k_tot else n - k_tot)
        # Convert exact rational num / (n * 2^r) to float accurately
        return math.ldexp(num, -r) / n

    e_phi_unif = expected_min_frac(0, n) + shift
    # Tightest C where E[phi_n] == 1/2
    c_min_exact = (0.5 - expected_min_frac(0, n)) * math.sqrt(n)

    s = 0
    exp_loss_sum = 0.0
    q_min = 1.0
    q_max = 0.0
    for t in range(1, n + 1):
        r = n - t
        g0 = expected_min_frac(s, r)
        g1 = expected_min_frac(s + 1, r)
        # Note: shift cancels in g0 - g1
        q_t = 0.5 + 0.5 * n * (g0 - g1)
        q_min = min(q_min, q_t)
        q_max = max(q_max, q_t)
        # Expected mistake probability when predicting 1 w.p. q_t
        yt = int(y_int[t - 1])
        exp_loss_sum += (1.0 - q_t) if yt == 1 else q_t
        s += yt

    exp_mistake_rate = exp_loss_sum / n
    phi_y = min(s, n - s) / n + shift
    identity_rhs = phi_y + 0.5 - e_phi_unif
    identity_err = abs(exp_mistake_rate - identity_rhs)
    bound_violated = bool(exp_mistake_rate > phi_y + 1e-12)

    return {
        "n": n,
        "ones": int(s),
        "C": C,
        "C_min_exact": c_min_exact,
        "E_phi_unif": e_phi_unif,
        "phi_y": phi_y,
        "exp_mistake_rate": exp_mistake_rate,
        "expected_mistakes": exp_loss_sum,
        "bound_mistakes": n * phi_y,
        "identity_err": identity_err,
        "q_min": q_min,
        "q_max": q_max,
        "q_legal": bool(q_min >= -1e-12 and q_max <= 1.0 + 1e-12),
        "bound_violated": bound_violated,
    }


def make_figures(
    summary: dict,
    resolution: dict,
    cover_results: dict,
) -> None:
    """Generate gridded Matplotlib figures (ax.grid(True) on every data subplot)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    FIG_DIR.mkdir(parents=True, exist_ok=True)

    # --- Figure 1: Relative cost & tasks across the 4 procedures and 4 VB255 matrices ---
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), dpi=160)
    matrix_order = ["vb255_baseline_C", "vb255_master_proved", "vb255_suite_joint", "vb255_test_low"]
    matrix_labels = [
        "Whole-file proof\n(Δ₁₂=3.1 pp)",
        "Master entailment\n(Δ₁₂=2.0 pp)",
        "Suite-joint\n(Δ₁₂=2.7 pp)",
        "Testing floor\n(Δ₁₂=58.8 pp)",
    ]
    procs = ["fixed_full", "wsr_wor_uniform", "cost_aware_sh", "discordance_iw"]
    proc_labels = [
        "Fixed full (N=255)",
        "WSR WoR uniform",
        "Cost-aware SH",
        "Discordance IW",
    ]
    colors = ["#4c566a", "#2e86ab", "#e07a5f", "#3d9970"]

    x = np.arange(len(matrix_order))
    width = 0.19

    # Panel A: Relative unit cost
    ax = axes[0]
    for idx, (p, pl, col) in enumerate(zip(procs, proc_labels, colors)):
        vals = [summary["matrices"][m]["procedures"][p]["rel_cost_unit"] for m in matrix_order]
        ax.bar(x + (idx - 1.5) * width, vals, width, label=pl, color=col, edgecolor="black", linewidth=0.5)
    ax.axhline(0.5, color="#c0392b", linestyle="--", linewidth=1.4, label="2× savings target (0.50)")
    ax.set_xticks(x)
    ax.set_xticklabels(matrix_labels, fontsize=9)
    ax.set_ylabel("Relative evaluation cost (unit-cost, lower better)")
    ax.set_title("A. Relative Unit Cost to Certify Top-1 (δ=0.05, 10,000 perms)")
    ax.set_ylim(0, 1.15)
    ax.grid(True, alpha=0.35)
    ax.legend(fontsize=8, loc="lower left")

    # Panel B: Empirical miss rate vs delta=0.05
    ax = axes[1]
    for idx, (p, pl, col) in enumerate(zip(procs, proc_labels, colors)):
        vals = [summary["matrices"][m]["procedures"][p]["miss_rate"] for m in matrix_order]
        ax.bar(x + (idx - 1.5) * width, vals, width, label=pl, color=col, edgecolor="black", linewidth=0.5)
    ax.axhline(DELTA, color="#c0392b", linestyle="--", linewidth=1.4, label="Nominal FWER cap δ=0.05")
    ax.set_xticks(x)
    ax.set_xticklabels(matrix_labels, fontsize=9)
    ax.set_ylabel("Empirical top-1 miss rate (lower better)")
    ax.set_title("B. Empirical Miss Rate vs Full-Benchmark Winner")
    ax.set_ylim(0, 0.065)
    ax.grid(True, alpha=0.35)
    ax.legend(fontsize=8, loc="upper right")

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig1_procedure_comparison.png", bbox_inches="tight")
    plt.close(fig)

    # --- Figure 2: Resolution limit curve (speedup & early certification vs gap Delta on N=255) ---
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8), dpi=160)
    sweep = resolution["empirical_sweep_N255"]
    for q, col, marker in [(0.11, "#2e86ab", "o"), (0.13, "#e07a5f", "s"), (0.20, "#3d9970", "^")]:
        rows = [r for r in sweep if abs(r["target_q"] - q) < 1e-6]
        ds = [r["realized_delta"] * 100.0 for r in rows]
        certs = [r["early_cert_rate"] for r in rows]
        spds = [r["speedup"] for r in rows]
        axes[0].plot(ds, certs, marker=marker, color=col, linewidth=2, label=f"Discordance q = {q:.2f}")
        axes[1].plot(ds, spds, marker=marker, color=col, linewidth=2, label=f"Discordance q = {q:.2f}")

    # Annotate observed VB255 proof-pass top-2 gaps
    for ax in axes:
        ax.axvline(3.14, color="#6c5ce7", linestyle=":", linewidth=1.5, label="VB255 baseline_C Δ₁₂=3.14 pp")
        ax.axvline(1.96, color="#d63031", linestyle="-.", linewidth=1.5, label="VB255 master_proved Δ₁₂=1.96 pp")
        ax.grid(True, alpha=0.35)
        ax.set_xlabel("True top-2 accuracy gap Δ (percentage points)")

    axes[0].axhline(0.80, color="gray", linestyle="--", linewidth=1.1, label="80% certification threshold")
    axes[0].set_ylabel("Early certification rate (< 255 tasks)")
    axes[0].set_title("A. Certification Power on N=255 (WSR WoR, α=0.05/3)")
    axes[0].set_ylim(-0.02, 1.05)
    axes[0].legend(fontsize=8, loc="lower right")

    axes[1].axhline(2.0, color="#c0392b", linestyle="--", linewidth=1.2, label="2× speedup threshold")
    axes[1].set_ylabel("Speedup vs fixed full run (N / E[τ])")
    axes[1].set_title("B. Sequential Speedup vs Gap Δ on N=255")
    axes[1].legend(fontsize=8, loc="upper left")

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig2_resolution_limit.png", bbox_inches="tight")
    plt.close(fig)

    # --- Figure 3: Cover's imbalance potential forecaster vs bound on VB255 streams ---
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.6), dpi=160)
    for ax, mname, title in [
        (axes[0], "vb255_baseline_C", "A. Cover Forecaster: Whole-File Proof (N=255)"),
        (axes[1], "vb255_master_proved", "B. Cover Forecaster: Master Entailment (N=255)"),
    ]:
        rows = cover_results[mname]["canonical_C05"]
        idx = np.arange(len(AGENTS))
        exp_m = [rows[a]["exp_mistake_rate"] for a in AGENTS]
        phi_b = [rows[a]["phi_y"] for a in AGENTS]
        imb = [min(rows[a]["ones"], 255 - rows[a]["ones"]) / 255.0 for a in AGENTS]
        w = 0.26
        ax.bar(idx - w, imb, w, label="Imbalance min(ȳ, 1−ȳ)", color="#81a1c1", edgecolor="black", linewidth=0.5)
        ax.bar(idx, exp_m, w, label="Cover E[mistake rate]", color="#2e86ab", edgecolor="black", linewidth=0.5)
        ax.bar(idx + w, phi_b, w, label="Potential bound φ(y) (C=0.5)", color="#e07a5f", edgecolor="black", linewidth=0.5)
        ax.set_xticks(idx)
        ax.set_xticklabels(AGENTS, fontsize=9)
        ax.set_ylabel("Mistake rate (0–1, lower better)")
        ax.set_title(title)
        ax.set_ylim(0, 0.60)
        ax.grid(True, alpha=0.35)
        ax.legend(fontsize=8, loc="upper right")

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig3_cover_imbalance.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    t0 = time.time()
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    print(f"=== Experiment 08: Sequential Ranking Replay on Public VeriBench (seed={SEED}, B={N_PERMS}, delta={DELTA}) ===")
    tasks, strata, matrices = load_public_vb255_matrices()
    n = len(tasks)
    k = len(AGENTS)
    print(f"Loaded {len(matrices)} complete public VB255 matrices: N={n} tasks x K={k} agents (zero NaNs, zero imputation).")
    print(f"Strata counts: security_set={(strata==0).sum()}, core_non_security={(strata==1).sum()}, industry_set={(strata==2).sum()}")

    # Generate 10,000 shared random permutations (seed=20261214)
    rng = np.random.default_rng(SEED)
    perms = np.argsort(rng.random((N_PERMS, n)), axis=1).astype(np.int32)

    summary = {
        "seed": SEED,
        "n_perms": N_PERMS,
        "delta": DELTA,
        "n_tasks": n,
        "k_agents": k,
        "agents": AGENTS,
        "unit_costs": UNIT_COSTS.tolist(),
        "hetero_costs_usd": HETERO_COSTS.tolist(),
        "exp109_completeness_audit": EXP109_COMPLETENESS_AUDIT,
        "matrices": {},
    }

    csv_rows = []
    for mname, M in matrices.items():
        means = M.mean(axis=0)
        order = np.argsort(-means)
        winner = AGENTS[int(order[0])]
        runner_up = AGENTS[int(order[1])]
        gap12 = float(means[order[0]] - means[order[1]])
        disc12 = float(np.mean((M[:, order[0]] - M[:, order[1]]) != 0))
        d2_12 = float(np.mean((M[:, order[0]] - M[:, order[1]]) ** 2))
        print(f"\n--- Matrix: {mname} | winner={winner} ({means[order[0]]:.4f}) vs {runner_up} ({means[order[1]]:.4f}), Delta12={gap12:.4f}, q12={disc12:.4f} ---")

        procs_123 = evaluate_uniform_and_sh(M, perms, delta=DELTA)
        proc_4 = evaluate_discordance_iw(M, strata, n_perms=N_PERMS, delta=DELTA, seed=SEED + 101)
        procs_all = {**procs_123, "discordance_iw": proc_4}

        cs_cov = wsr_wor_cs_coverage(M, perms, delta=DELTA)

        for pname, r in procs_all.items():
            print(
                f"  {pname:18s}: tasks={r['mean_tasks']:6.2f} [{r['tasks_ci95'][0]:.2f}, {r['tasks_ci95'][1]:.2f}] "
                f"| rel_unit={r['rel_cost_unit']:.4f} | rel_het={r['rel_cost_hetero']:.4f} "
                f"| early={r['certified_early_rate']:.4f} | miss={r['miss_rate']:.4f}"
            )
            csv_rows.append({
                "matrix": mname,
                "procedure": pname,
                "winner": winner,
                "gap12": round(gap12, 6),
                "mean_tasks": round(r["mean_tasks"], 4),
                "tasks_ci95_lo": round(r["tasks_ci95"][0], 4),
                "tasks_ci95_hi": round(r["tasks_ci95"][1], 4),
                "median_tasks": round(r["median_tasks"], 4),
                "mean_evals": round(r["mean_evals"], 4),
                "rel_cost_unit": round(r["rel_cost_unit"], 6),
                "rel_cost_hetero": round(r["rel_cost_hetero"], 6),
                "mean_cost_hetero_usd": round(r["mean_cost_hetero_usd"], 2),
                "certified_early_rate": round(r["certified_early_rate"], 6),
                "miss_rate": round(r["miss_rate"], 6),
                "miss_rate_ci95_lo": round(r["miss_rate_ci95"][0], 6),
                "miss_rate_ci95_hi": round(r["miss_rate_ci95"][1], 6),
            })

        cov_str = ", ".join(f"{a}={cs_cov[a]['anytime_coverage']:.4f}" for a in AGENTS)
        print(f"  WSR WoR 95% CS anytime coverage: {cov_str}")

        summary["matrices"][mname] = {
            "means": {AGENTS[i]: float(means[i]) for i in range(k)},
            "ranking": [AGENTS[int(i)] for i in order],
            "winner": winner,
            "runner_up": runner_up,
            "gap_top1_top2": gap12,
            "discordance_top1_top2": disc12,
            "second_moment_top1_top2": d2_12,
            "procedures": procs_all,
            "cs_coverage": cs_cov,
        }

    # --- Minimum resolvable gap ---
    print("\n--- Computing analytical and empirical minimum resolvable gap ---")
    resolution = compute_resolution_limit(
        q_values=[0.11, 0.13, 0.20],
        n_values=[255, 896],
        delta=DELTA,
        k_agents=k,
        n_sim=2_000,
        seed=SEED + 202,
    )
    for row in resolution["analytical"]:
        print(
            f"  Analytical fixed-n (80% power): N={row['N']:3d}, q={row['discordance_q']:.2f} -> "
            f"Delta_min(Bonf K=4)={row['delta_min_fixed_bonf_K4']:.4f}, Delta_min(single pair)={row['delta_min_fixed_single_pair']:.4f}"
        )
    summary["resolution_limit"] = resolution

    # --- Cover's imbalance potential forecaster on binary task-outcome streams ---
    print("\n--- Running Cover's exact imbalance potential forecaster (N=255) ---")
    cover_results = {}
    total_cover_streams = 0
    total_cover_violations = 0
    max_identity_err = 0.0
    rng_cov = np.random.default_rng(SEED + 303)
    for mname in ["vb255_baseline_C", "vb255_master_proved"]:
        M = matrices[mname]
        canon_c05 = {}
        canon_cmin = {}
        rand_violations = 0
        rand_streams = 0
        for j, a in enumerate(AGENTS):
            r05 = cover_imbalance_forecaster(M[:, j], C=0.5)
            rmin = cover_imbalance_forecaster(M[:, j], C=r05["C_min_exact"])
            canon_c05[a] = r05
            canon_cmin[a] = rmin
            total_cover_streams += 2
            total_cover_violations += int(r05["bound_violated"]) + int(rmin["bound_violated"])
            max_identity_err = max(max_identity_err, r05["identity_err"], rmin["identity_err"])
            print(
                f"  {mname} | {a:12s} | ones={r05['ones']:3d}/255 | E[loss]={r05['exp_mistake_rate']:.5f} "
                f"<= phi(C=0.5)={r05['phi_y']:.5f} (C_min={r05['C_min_exact']:.5f}, id_err={r05['identity_err']:.2e}, viol={r05['bound_violated']})"
            )
            # Also check 50 random orderings per agent
            for _ in range(50):
                perm_y = rng_cov.permutation(M[:, j])
                rr = cover_imbalance_forecaster(perm_y, C=0.5)
                rand_streams += 1
                total_cover_streams += 1
                if rr["bound_violated"]:
                    rand_violations += 1
                    total_cover_violations += 1
                max_identity_err = max(max_identity_err, rr["identity_err"])
        cover_results[mname] = {
            "canonical_C05": canon_c05,
            "canonical_Cmin": canon_cmin,
            "random_orderings_checked": rand_streams,
            "random_orderings_violations": rand_violations,
        }
    cover_results["total_streams_checked"] = total_cover_streams
    cover_results["total_violations"] = total_cover_violations
    cover_results["max_identity_err"] = max_identity_err
    summary["cover_forecaster"] = cover_results
    print(
        f"Cover summary: {total_cover_streams} streams checked, {total_cover_violations} bound violations, "
        f"max_identity_err={max_identity_err:.2e}"
    )

    # Decision rule evaluation
    primary_matrices = ["vb255_baseline_C", "vb255_master_proved"]
    any_primary_2x = False
    for mname in primary_matrices:
        for pname in ["wsr_wor_uniform", "cost_aware_sh", "discordance_iw"]:
            r = summary["matrices"][mname]["procedures"][pname]
            if r["rel_cost_unit"] <= 0.5 and r["miss_rate"] <= DELTA:
                any_primary_2x = True
    summary["verdict"] = "SUPPORTED" if any_primary_2x else "NOT_SUPPORTED"
    print(f"\n=== FINAL VERDICT (primary proof-pass matrices): {summary['verdict']} ===")

    # Save artifacts in logs/
    with open(LOGS_DIR / "exp08_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    with open(LOGS_DIR / "exp08_procedures.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        writer.writeheader()
        writer.writerows(csv_rows)

    with open(LOGS_DIR / "exp08_resolution_sweep.csv", "w", newline="") as f:
        srows = resolution["empirical_sweep_N255"]
        writer = csv.DictWriter(f, fieldnames=list(srows[0].keys()))
        writer.writeheader()
        writer.writerows(srows)

    make_figures(summary, resolution, cover_results)
    elapsed = time.time() - t0
    print(f"Completed in {elapsed:.2f}s. Saved logs/exp08_summary.json, logs/exp08_procedures.csv, logs/exp08_resolution_sweep.csv, and 3 gridded figures in figures/.")


if __name__ == "__main__":
    main()
