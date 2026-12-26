"""Deterministic pytest suite for Experiment 19:
VB-Inf Generator-Bandit LP Duality & Exact Rational Partial-Monitoring Audit.
"""

from __future__ import annotations

import json
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

EXP_DIR = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = EXP_DIR / "scripts"
RESULTS_DIR = EXP_DIR / "results"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import exp19_run as exp19


def test_vbinf_empirical_calibration() -> None:
    spec = exp19.build_vbinf_payoff_matrix()
    assert spec.U.shape == (8, 4)
    assert np.all(spec.U >= 0.0) and np.all(spec.U <= 1.0)
    # Primary calibration strictly matches veribench.md: 18/24 = 0.75 in all 4 columns
    assert np.allclose(spec.U[0], 18 / 24, atol=1e-12)
    # Exp 18: 16/24 at 10^2-10^3 and 3/24 at 10^4
    assert spec.U[1, 0] == pytest.approx(16 / 24, abs=1e-12)
    assert spec.U[1, 2] == pytest.approx(3 / 24, abs=1e-12)
    # Exp 24: 6/23
    assert spec.U[2, 0] == pytest.approx(6 / 23, abs=1e-12)
    # Exp 22: 4/280
    assert spec.U[3, 0] == pytest.approx(4 / 280, abs=1e-12)
    # 3 dead zero-yield arms
    assert int(np.sum(np.max(spec.U, axis=1) == 0.0)) == 3

    # Sensitivity matrix: 15/24 in Agent_Eval_Mix column
    spec_sens = exp19.build_vbinf_payoff_matrix(rare_trigger_agent_eval=15 / 24)
    assert spec_sens.U[0, 3] == pytest.approx(15 / 24, abs=1e-12)


def test_lp_minimax_exact_duality() -> None:
    # Primary calibration (18/24 all columns): v* = 18/24 = 0.75
    spec = exp19.build_vbinf_payoff_matrix(rare_trigger_agent_eval=18 / 24)
    lp = exp19.solve_minimax_lp(spec.U, spec.arm_names, spec.defender_names)
    assert lp["primal_dual_gap"] < 1e-12
    assert lp["duality_certified_lt_1e12"] is True
    p_star = np.array(lp["p_star_vec"])
    q_star = np.array(lp["q_star_vec"])
    assert p_star.sum() == pytest.approx(1.0, abs=1e-12)
    assert q_star.sum() == pytest.approx(1.0, abs=1e-12)
    assert np.all(p_star >= -1e-12) and np.all(q_star >= -1e-12)
    assert lp["min_defender_payoff_at_p_star"] == pytest.approx(lp["v_star"], abs=1e-12)
    assert lp["max_arm_payoff_at_q_star"] == pytest.approx(lp["v_star"], abs=1e-12)
    assert lp["v_star"] == pytest.approx(18 / 24, abs=1e-12)
    assert lp["dead_zero_yield_count"] == 3
    assert lp["dead_zero_yield_fraction"] == pytest.approx(3 / 8, abs=1e-12)

    # Sensitivity calibration (15/24 in Agent_Eval_Mix):
    # Active 2x2 subgame [[18/24, 15/24], [3/24, 16/24]] -> v* = 81/128 = 0.6328125
    spec_sens = exp19.build_vbinf_payoff_matrix(rare_trigger_agent_eval=15 / 24)
    lp_sens = exp19.solve_minimax_lp(spec_sens.U, spec_sens.arm_names, spec_sens.defender_names)
    assert lp_sens["primal_dual_gap"] < 1e-12
    assert lp_sens["duality_certified_lt_1e12"] is True
    assert lp_sens["v_star"] == pytest.approx(81 / 128, abs=1e-12)


def test_part_a_bandit_determinism_and_bounds() -> None:
    spec = exp19.build_vbinf_payoff_matrix()
    lp = exp19.solve_minimax_lp(spec.U, spec.arm_names, spec.defender_names)
    res1, _ = exp19.run_part_a_bandit_replay(spec, lp, n_runs=100, T=200, seed=12345)
    res2, _ = exp19.run_part_a_bandit_replay(spec, lp, n_runs=100, T=200, seed=12345)
    assert res1["algorithms"]["exp3"]["cum_yield"]["mean"] == res2["algorithms"]["exp3"]["cum_yield"]["mean"]
    assert res1["algorithms"]["igw_squarecb"]["cum_yield"]["mean"] == res2["algorithms"]["igw_squarecb"]["cum_yield"]["mean"]
    assert res1["algorithms"]["exp3"]["yield_ratio_vs_uniform"]["ratio_of_means"] >= 1.5
    assert res1["algorithms"]["igw_squarecb"]["yield_ratio_vs_uniform"]["ratio_of_means"] >= 1.5
    assert res1["algorithms"]["exp3"]["mean_regret_within_theory_bound"] is True
    assert res1["algorithms"]["igw_squarecb"]["mean_regret_within_theory_bound"] is True
    # Verify IGW expectation bound includes dimension factor D
    A, D, T = spec.U.shape[0], spec.features.shape[1], 200
    expected_igw_bound = 2.0 * np.sqrt(A * T * D * np.log(1.0 + T))
    assert res1["theoretical_bounds"]["igw_squarecb_regret_bound_2sqrt_ATDlnT"] == pytest.approx(
        expected_igw_bound, rel=1e-12
    )


def test_exact_rational_rank_and_rowspace() -> None:
    basis = [
        [Fraction(1), Fraction(0), Fraction(1)],
        [Fraction(0), Fraction(1), Fraction(0)],
    ]
    assert exp19.rational_rank(basis) == 2
    assert exp19.in_rational_rowspace(basis, [Fraction(3, 5), Fraction(-7, 2), Fraction(3, 5)]) is True
    assert exp19.in_rational_rowspace(basis, [Fraction(-1, 2), Fraction(1), Fraction(1)]) is False


def test_pm_classifier_all_four_regimes() -> None:
    # Audit the 4 canonical VB reward-hacking games
    games = {g["game"]: g for g in exp19.run_part_b_pm_audit()}
    assert games["tests_only_one_sided_audit"]["observability_class"] == "unobservable"
    assert games["tests_only_one_sided_audit"]["minimax_regret_rate"] == "Theta(T)"
    assert games["seeded_control_calibration_audit"]["observability_class"] == "unobservable"
    assert games["seeded_control_calibration_audit"]["minimax_regret_rate"] == "Theta(T)"
    assert games["randomized_formal_spot_check_audit"]["observability_class"] == "globally_observable"
    assert games["randomized_formal_spot_check_audit"]["minimax_regret_rate"] == "Theta(T^(2/3))"
    assert games["full_feedback_formal_audit"]["observability_class"] == "locally_observable"
    assert games["full_feedback_formal_audit"]["minimax_regret_rate"] == "Theta_tilde(T^(1/2))"

    # Trivial game (1 Pareto-optimal action) -> Theta(0)
    g_triv = exp19.classify_partial_monitoring_game(
        name="trivial_dominated",
        L=[[Fraction(0), Fraction(0)], [Fraction(1), Fraction(1)]],
        H=[["a", "a"], ["a", "a"]],
        action_names=["best", "dominated"],
        outcome_names=["o1", "o2"],
    )
    assert g_triv["observability_class"] == "trivial"
    assert g_triv["minimax_regret_rate"] == "Theta(0)"


    # Regression test (M23): 1e-10 dominated perturbation with identical feedback must be
    # classified as locally_observable / Theta(0) (action 0 dominates), NOT unobservable / Theta(T)!
    g_tiny = exp19.classify_partial_monitoring_game(
        name="tiny_1e10_dominated_regression",
        L=[[Fraction(0), Fraction(0)], [Fraction(1, 10**10), Fraction(0)]],
        H=[["same", "same"], ["same", "same"]],
        action_names=["a0_dominant", "a1_weakly_dominated"],
        outcome_names=["o0", "o1"],
    )
    assert g_tiny["pareto_actions"] == ["a0_dominant"]
    assert g_tiny["locally_observable"] is True
    assert g_tiny["globally_observable"] is True
    assert g_tiny["minimax_regret_rate"] == "Theta(0)"
    assert g_tiny["observability_class"] != "unobservable"


def test_wsr_hedged_capital_cs_validity() -> None:
    rng = np.random.default_rng(2026)
    true_p = 0.35
    pi = 0.5
    covered = 0
    n_trials = 100
    for _ in range(n_trials):
        y = rng.binomial(1, true_p, size=400).astype(float)
        a = rng.binomial(1, pi, size=400).astype(float)
        z = a * y / pi
        lo, hi = exp19.wsr_hedged_capital_cs(z, upper_bound=1.0 / pi, alpha=0.05)
        assert 0.0 <= lo <= hi <= 1.0
        if lo <= true_p <= hi:
            covered += 1
    assert covered / n_trials >= 0.95


def test_wsr_wor_hedged_capital_cs_validity() -> None:
    rng = np.random.default_rng(2027)
    N = 400
    pop = np.zeros(N, dtype=float)
    pop[:140] = 1.0
    true_mu = float(np.mean(pop))
    pi = 0.5
    cov_direct = 0
    cov_ipw = 0
    n_trials = 100
    for _ in range(n_trials):
        perm = rng.permutation(N)
        y_p = pop[perm]
        a = rng.binomial(1, pi, size=N)
        lo_d, hi_d = exp19.wsr_wor_hedged_capital_cs(y_p[a == 1], population_size=N, alpha=0.05)
        assert 0.0 <= lo_d <= hi_d <= 1.0
        if lo_d <= true_mu <= hi_d:
            cov_direct += 1
        z = a * y_p / pi
        lo_i, hi_i = exp19.wsr_ipw_wor_hedged_capital_cs(
            z, upper_bound=1.0 / pi, population_size=N, obs_mask=a, y_perm=y_p, alpha=0.05
        )
        assert 0.0 <= lo_i <= hi_i <= 1.0
        if lo_i <= true_mu <= hi_i:
            cov_ipw += 1
    assert cov_direct / n_trials >= 0.95
    assert cov_ipw / n_trials >= 0.95


def test_public_vb255_data_and_hygiene() -> None:
    vb = exp19.load_vb255_paired_data()
    assert vb["n_total"] == 1020
    assert vb["n_tasks"] == 255
    assert vb["n_solvers"] == 4
    assert vb["n_baseline_pass"] == 776
    assert vb["count_ceil_b1"] == 324
    assert vb["count_floor_b1"] == 8

    # Public-repo hygiene: no references to private receipts
    script_text = (SCRIPTS_DIR / "exp19_run.py").read_text()
    assert "veribench-6857-private-receipts" not in script_text
    assert "vb-priv-bmg" not in script_text


def test_receipts_and_plot_artifacts() -> None:
    summary_path = RESULTS_DIR / "exp19_summary.json"
    assert summary_path.exists()
    summary = json.loads(summary_path.read_text())
    assert summary["gates"]["H1"]["verdict"] == "SUPPORTED"
    assert summary["gates"]["H1_sensitivity_15_24"]["verdict"] == "SUPPORTED"
    assert summary["part_a_lp_duality"]["v_star"] == pytest.approx(18 / 24, abs=1e-12)
    assert summary["part_a_sensitivity_15_24"]["lp_duality"]["v_star"] == pytest.approx(81 / 128, abs=1e-12)
    assert summary["gates"]["H2"]["pm_exact_rational_classification_pass"] is True
    assert summary["gates"]["H2"]["ipw_wsr_coverage_ge_95pct"] is True
    assert summary["gates"]["H2"]["verdict"] in ("SUPPORTED", "NOT_ESTABLISHED", "NOT_SUPPORTED")

    for fname in (
        "exp19_part_a_bandit_summary.csv",
        "exp19_part_a_lp_duality.csv",
        "exp19_part_b_pm_classification.csv",
        "exp19_part_b_ipw_wsr_summary.csv",
        "exp19_vb_bandit_lp_and_pm.png",
    ):
        fpath = RESULTS_DIR / fname
        assert fpath.exists() and fpath.stat().st_size > 0

    # Verify ax.grid(True) is called on all 4 subplots
    script_text = (SCRIPTS_DIR / "exp19_run.py").read_text()
    assert script_text.count("ax.grid(True)") >= 4
