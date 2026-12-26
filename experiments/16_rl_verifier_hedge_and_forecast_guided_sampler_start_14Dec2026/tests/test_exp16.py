"""Deterministic pytest suite for Experiment 16:
Full-Information Verifier Hedge (Hack-Gap Bracket) & Forecast-Guided U(rho, H) Sampler.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

EXP_DIR = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = EXP_DIR / "scripts"
RESULTS_DIR = EXP_DIR / "results"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import exp16_run as e16


def test_hedge_single_and_batch_match_and_satisfy_bounds():
    rng = np.random.default_rng(12345)
    T, K = 200, 5
    V = rng.uniform(0.0, 1.0, size=(T, K))
    ref = rng.uniform(0.0, 1.0, size=T)
    hacks = np.clip(V - ref[:, None], 0.0, 1.0)
    eta_lin = math.sqrt(8.0 * math.log(K) / T)

    single = e16.run_hedge(hacks, eta_lin)
    perms = np.arange(T)[None, :]
    r_la, r_lc, r_ma, r_mc = e16.run_hedge_batch_linear_and_mixable(V, ref, perms, eta_lin, eta_mix=0.5)

    assert math.isclose(single["regret_avg"], float(r_la[0]), rel_tol=1e-12, abs_tol=1e-12)
    assert math.isclose(single["regret_cum"], float(r_lc[0]), rel_tol=1e-12, abs_tol=1e-12)
    assert float(r_la[0]) <= math.sqrt(math.log(K) / (2.0 * T)) + 1e-12
    assert float(r_mc[0]) <= 2.0 * math.log(K) + 1e-12


def test_hedge_adversarial_alternating_sequence_respects_bounds():
    T, K = 300, 4
    V = np.zeros((T, K), dtype=float)
    ref = np.zeros(T, dtype=float)
    for t in range(T):
        # Rotate the single zero-loss expert every round
        V[t, :] = 1.0
        V[t, t % K] = 0.0
    eta_lin = math.sqrt(8.0 * math.log(K) / T)
    perms = np.arange(T)[None, :]
    r_la, _, _, r_mc = e16.run_hedge_batch_linear_and_mixable(V, ref, perms, eta_lin, eta_mix=0.5)
    assert float(r_la[0]) <= math.sqrt(math.log(K) / (2.0 * T)) + 1e-12
    assert float(r_mc[0]) <= 2.0 * math.log(K) + 1e-12


def test_adaptive_best_of_k_respects_linear_and_mixable_bounds():
    rng = np.random.default_rng(999)
    T, K = 120, 5
    task_V = [rng.uniform(0.0, 1.0, size=(7, K)) for _ in range(T)]
    task_ref = [np.min(v[:, :4], axis=1) for v in task_V]
    a_la, _, _, a_mc = e16.run_adaptive_best_of_k_streams(task_V, task_ref, rng, n_streams=25, k=5, eta_mix=0.5)
    assert np.all(a_la <= math.sqrt(math.log(K) / (2.0 * T)) + 1e-12)
    assert np.all(a_mc <= 2.0 * math.log(K) + 1e-12)


def test_eq7_reproduces_frozen_14b_panel_rmse_and_order():
    heldout = json.loads((e16.EXP16_SIBLING_DIR / "results/heldout_14b_scores.json").read_text())
    errs = []
    for b, row in e16.OBS14_PP.items():
        for env, obs_pp in row.items():
            pred_pp = e16.eq7_predict_pp(e16.TABLE5_14B[env]["rho"], e16.TABLE5_14B[env]["H"], b)
            errs.append(pred_pp - obs_pp)
    rmse_pp = float(np.sqrt(np.mean(np.square(errs))))
    assert math.isclose(rmse_pp, heldout["rmse_percentage_points"], abs_tol=1e-4)
    # Predicted environment order at 16M must match HL > HH > LL > LH
    preds_16 = {
        e: e16.eq7_predict_pp(e16.TABLE5_14B[e]["rho"], e16.TABLE5_14B[e]["H"], 16.0)
        for e in e16.ENVS_14B
    }
    order = sorted(e16.ENVS_14B, key=lambda e: -preds_16[e])
    assert order == heldout["environment_order"]


def test_distribution_rho_h_uniform_identity_and_topk_bound():
    rng = np.random.default_rng(7)
    M = 256
    masses = rng.uniform(0.1, 2.0, size=M)
    tokens = rng.uniform(10000.0, 50000.0, size=M)
    q_unif = np.full(M, 1.0 / M)
    rho_u, H_u = e16.eval_distribution_rho_h(q_unif, masses, tokens)
    expected_rho = float(masses.sum() / tokens.sum() * 1e6)
    expected_H = float((masses.sum() ** 2) / (M * (masses ** 2).sum()))
    assert math.isclose(rho_u, expected_rho, rel_tol=1e-12)
    assert math.isclose(H_u, expected_H, rel_tol=1e-12)

    # Top-k distribution must satisfy H(q) <= k / M by Cauchy-Schwarz
    k = 16
    q_top = np.zeros(M)
    q_top[:k] = 1.0 / k
    _, H_top = e16.eval_distribution_rho_h(q_top, masses, tokens)
    assert H_top <= (k / M) + 1e-12


def test_igw_weights_simplex_and_floor():
    scores = np.array([0.1, 0.4, 0.9, 0.2, 0.5])
    eps = 0.2
    w = e16.igw_weights(scores, gamma=10.0, floor_eps=eps)
    assert math.isclose(float(w.sum()), 1.0, abs_tol=1e-12)
    assert np.all(w >= eps / len(scores) - 1e-12)
    assert int(np.argmax(w)) == int(np.argmax(scores))


def test_calibrated_pool_matches_table5_14b_targets():
    rng = np.random.default_rng(e16.SEED)
    pool = e16.build_calibrated_14b_pool(rng, n_per_quad=256)
    for q_idx, env in enumerate(e16.ENVS_14B):
        mask = pool["quad_ids"] == q_idx
        q_u = np.ones(mask.sum()) / mask.sum()
        rho_q, H_q = e16.eval_distribution_rho_h(q_u, pool["masses"][mask], pool["tokens"][mask])
        assert math.isclose(rho_q, e16.TABLE5_14B[env]["rho"], rel_tol=1e-3)
        assert math.isclose(H_q, e16.TABLE5_14B[env]["H"], abs_tol=1e-2)


def test_saved_receipts_and_gate_integrity():
    summary_path = RESULTS_DIR / "exp16_summary.json"
    assert summary_path.exists(), "Run scripts/exp16_run.py first"
    summary = json.loads(summary_path.read_text())

    # Part A: zero Hedge bound violations across all 600 linear & 600 mixable streams
    assert summary["part_a"]["total_linear_violations"] == 0
    assert summary["part_a"]["total_mixable_violations"] == 0
    assert summary["gate_verdicts"]["H1_verifier_hedge"] == "SUPPORTED"

    # Sanmi bracket monotonicity: floor <= ceiling on every system
    for row in summary["part_a"]["sanmi_bracket_primary"]:
        assert 0.0 <= row["violation_certified_floor"] <= row["violation_1_minus_conforming_ceiling"] <= 1.0
    for row in summary["part_a"]["sanmi_bracket_kernel_val"]:
        assert 0.0 <= row["certified_counterexample_floor"] <= row["one_minus_conforming_ceiling"] <= 1.0

    # Part B: coverage collapse & strict trust-region forecast-guided dominance
    assert summary["part_b"]["checks"]["pure_signal_collapses_H_below_25pct_uniform"] is True
    assert summary["part_b"]["checks"]["strict_trust_region_satisfied_all_budgets"] is True
    assert summary["part_b"]["checks"]["forecast_guided_U_beats_uniform_and_topk_all_budgets"] is True
    assert summary["part_b"]["checks"]["floored_IGW_U_beats_uniform_and_max_rho_14b_panel"] is True

    # Strict trust-region constraint (zero slack) & prompt-level paired CIs across all budgets
    cal = summary["part_b"]["calibrated_pool_14b"]
    rho_min = cal["rho_trust_region_min"]
    assert cal["n_boot_prompt_resamples"] == 1000
    assert cal["ci_method"] == "direct_prompt_level_percentile_ci"
    for b_key in ("8M", "16M", "24M"):
        fg = cal["by_budget"][b_key]["forecast_guided_U"]
        assert fg["rho_exact"] >= rho_min, f"{b_key}: rho_exact {fg['rho_exact']} < rho_min {rho_min}"
        assert fg["in_training_domain"] is True
        assert cal["by_budget"][b_key]["pure_signal_top64"]["in_training_domain"] is False
        assert cal["by_budget"][b_key]["pure_signal_top64"]["extrapolated_outside_domain"] is True
        assert cal["by_budget"][b_key]["pure_signal_top128"]["in_training_domain"] is False
        pdiffs = cal["paired_diffs_by_budget"][b_key]
        assert pdiffs["forecast_guided_U_minus_uniform"]["paired_ci_low_gt_0"] is True
        assert pdiffs["forecast_guided_U_minus_pure_signal_top64"]["paired_ci_low_gt_0"] is True
        assert pdiffs["forecast_guided_U_minus_uniform"]["diff_pp_boot"]["n"] == 1000

    # All required CSVs and figure exist
    for fname in [
        "exp16_part_a_hedge_streams.csv",
        "exp16_part_a_sanmi_bracket.csv",
        "exp16_part_a_exploit_transfer.csv",
        "exp16_part_b_panel_14b.csv",
        "exp16_part_b_sampler_comparison.csv",
        "exp16_verifier_hedge_and_sampler.png",
    ]:
        p = RESULTS_DIR / fname
        assert p.exists() and p.stat().st_size > 0, f"Missing or empty {fname}"


def test_strict_trust_region_optimizer_zero_slack():
    rng = np.random.default_rng(e16.SEED)
    pool = e16.build_calibrated_14b_pool(rng, n_per_quad=256)
    masses, tokens = pool["masses"], pool["tokens"]
    q_unif = np.full(len(masses), 1.0 / len(masses), dtype=float)
    rho_min, _ = e16.eval_distribution_rho_h(q_unif, masses, tokens)
    for budget in (8.0, 16.0, 24.0):
        q_opt = e16.optimize_forecast_guided_q(masses, tokens, budget=budget, rho_min=rho_min)
        rho_exact, _ = e16.eval_distribution_rho_h(q_opt, masses, tokens)
        assert rho_exact >= rho_min, f"Strict trust region violated at {budget}M: {rho_exact} < {rho_min}"


def test_plot_has_grid_on_all_subplots_and_no_private_references():
    src = (SCRIPTS_DIR / "exp16_run.py").read_text()
    assert src.count("ax.grid(True)") >= 4
    summary_txt = (RESULTS_DIR / "exp16_summary.json").read_text()
    for forbidden in ["veribench-6857-private-receipts", "vb-priv-bmg"]:
        assert forbidden not in src
        assert forbidden not in summary_txt
