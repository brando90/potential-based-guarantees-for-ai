"""Deterministic unit and invariant tests for Experiment 12."""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pytest

TEST_DIR = os.path.dirname(os.path.abspath(__file__))
EXP_DIR = os.path.dirname(TEST_DIR)
SCRIPT_DIR = os.path.join(EXP_DIR, "scripts")
for _mod in ("core", "panels"):
    sys.modules.pop(_mod, None)
if SCRIPT_DIR in sys.path:
    sys.path.remove(SCRIPT_DIR)
sys.path.insert(0, SCRIPT_DIR)

from core import (
    SEED_DEFAULT,
    apply_recalibrator,
    bias_matrix,
    build_recalibrator_grid,
    ce_matrix,
    diversity_per_item,
    expand_judge_recalibrator_panel,
    holm_bonferroni,
    mae_matrix,
    nrps_matrix,
    nrps_single,
    run_ewa,
    task_cluster_bootstrap_ci,
    tvd_matrix,
    vectorized_pearson,
    vectorized_spearman,
)
from panels import (
    load_cj84_panel,
    load_cj86_frontier_panel,
    load_cj96_openweight_panel,
    load_cint10_linked_panel,
    load_ttj28_new_panel,
    load_ttj28_rv1_to_fresh_panel,
)


def test_nrps_matches_bruteforce_and_bounds():
    rng = np.random.default_rng(123)
    T, N, K = 12, 4, 6
    F = rng.dirichlet(np.ones(K), size=(T, N))
    Y = rng.dirichlet(np.ones(K), size=T)
    L = nrps_matrix(F, Y)
    assert L.shape == (T, N)
    assert np.all(L >= -1e-12) and np.all(L <= 1.0 + 1e-12)

    # Brute force check
    I = np.triu(np.ones((K, K - 1)))
    for t in range(T):
        for i in range(N):
            Fq = np.cumsum(F[t, i])[:-1]
            expected = 0.0
            for r in range(K):
                expected += Y[t, r] * np.mean((Fq - I[r]) ** 2)
            assert abs(L[t, i] - expected) < 1e-12
    assert np.allclose(nrps_single(F[:, 0, :], Y), L[:, 0], atol=1e-12)


def test_proper_and_error_metrics_exact():
    F = np.array([[[0.0, 0.0, 1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0, 0.0, 1.0]]])
    Y = np.array([[0.0, 0.0, 1.0, 0.0, 0.0, 0.0]])
    assert np.allclose(nrps_matrix(F, Y), [[0.0, 0.6]], atol=1e-12)
    assert np.allclose(tvd_matrix(F, Y), [[0.0, 1.0]], atol=1e-12)
    assert np.allclose(mae_matrix(F, Y), [[0.0, 3.0]], atol=1e-12)
    assert np.allclose(bias_matrix(F, Y), [[0.0, 3.0]], atol=1e-12)
    ce = ce_matrix(F, Y)
    assert ce[0, 0] < 1e-4 and ce[0, 1] > 10.0


def test_recalibrator_grid_identity_and_simplex():
    grid = build_recalibrator_grid()
    assert len(grid) == 15
    rng = np.random.default_rng(7)
    F = rng.dirichlet(np.ones(6), size=(10, 3))
    F_id = apply_recalibrator(F, tau=1.0, delta=0.0)
    assert np.array_equal(F, F_id)

    F_exp, names, parents = expand_judge_recalibrator_panel(F, ["j0", "j1", "j2"], grid)
    assert F_exp.shape == (10, 45, 6)
    assert len(names) == 45 and len(parents) == 45
    assert np.all(F_exp >= 0.0)
    assert np.allclose(np.sum(F_exp, axis=-1), 1.0, atol=1e-12)


def test_ewa_regret_bound_and_mixability_synthetic_adversarial():
    rng = np.random.default_rng(99)
    T, N, K = 60, 5, 6
    F = rng.dirichlet(np.ones(K), size=(T, N))
    # Adversarial switching targets: first half favors judge 0, second half favors judge 1
    Y = np.zeros((T, K), dtype=np.float64)
    Y[:30] = F[:30, 0]
    Y[30:] = F[30:, 1]
    F_exp, _, _ = expand_judge_recalibrator_panel(F, [f"j{i}" for i in range(N)])
    res = run_ewa(F_exp, Y, eta=0.5)
    assert not res["bound_violated"]
    assert res["cum_regret"] <= 2.0 * np.log(F_exp.shape[1]) + 1e-9
    assert res["max_mixability_slack"] <= 1e-12

    # Prior-tilted EWA check
    prior = np.ones(F_exp.shape[1], dtype=np.float64)
    prior[:15] = 2.0
    prior /= prior.sum()
    res_p = run_ewa(F_exp, Y, eta=0.5, prior=prior)
    assert not res_p["bound_violated"]
    assert res_p["max_mixability_slack"] <= 1e-12


def test_vectorized_correlations_and_diversity():
    x = np.array([[1.0, 5.0], [2.0, 4.0], [3.0, 3.0], [4.0, 2.0], [5.0, 1.0]])
    y = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    assert np.allclose(vectorized_pearson(x, y), [1.0, -1.0], atol=1e-12)
    assert np.allclose(vectorized_spearman(x, y), [1.0, -1.0], atol=1e-12)
    F = np.ones((4, 3, 6)) / 6.0
    assert np.allclose(diversity_per_item(F), 0.0, atol=1e-12)


def test_bootstrap_reproducibility_and_holm():
    vals = np.linspace(-0.2, 0.4, 20)
    tasks = [f"t{i % 5}" for i in range(20)]
    c1 = task_cluster_bootstrap_ci(vals, tasks, n_draws=500, seed=SEED_DEFAULT)
    c2 = task_cluster_bootstrap_ci(vals, tasks, n_draws=500, seed=SEED_DEFAULT)
    assert c1 == c2
    assert c1["ci_lo"] <= c1["mean"] <= c1["ci_hi"]

    raw_p = [0.001, 0.04, 0.02, 0.5]
    adj = holm_bonferroni(raw_p)
    assert len(adj) == 4
    assert all(0.0 <= p <= 1.0 for p in adj)
    assert adj[0] == pytest.approx(0.004)
    assert adj[2] == pytest.approx(0.06)
    assert adj[1] == pytest.approx(0.08)
    assert adj[3] == pytest.approx(0.5)


def test_all_panels_load_integrity():
    p84 = load_cj84_panel()
    assert (p84.N, p84.T, p84.K) == (46, 100, 6) and not p84.diagnostic_only
    p86 = load_cj86_frontier_panel()
    assert (p86.N, p86.T, p86.K) == (6, 100, 6) and not p86.diagnostic_only
    pt_new = load_ttj28_new_panel()
    assert (pt_new.N, pt_new.T, pt_new.K) == (7, 100, 6) and not pt_new.diagnostic_only
    p96 = load_cj96_openweight_panel()
    assert (p96.N, p96.T, p96.K) == (72, 249, 6) and not p96.diagnostic_only
    pt_shift = load_ttj28_rv1_to_fresh_panel()
    assert (pt_shift.N, pt_shift.T, pt_shift.K) == (7, 175, 6)
    pcint = load_cint10_linked_panel()
    assert (pcint.N, pcint.T, pcint.K) == (2, 75, 6) and pcint.diagnostic_only
    lv = pcint.extra["lean_violations"]
    assert lv["opus55_claude"]["V_weak"] < lv["astra_codex"]["V_weak"]
    assert lv["opus55_claude"]["V_bug"] < lv["astra_codex"]["V_bug"]
    assert lv["opus55_claude"]["V_overc"] < lv["astra_codex"]["V_overc"]


def test_logged_summary_zero_regret_violations():
    summary_path = os.path.join(EXP_DIR, "logs", "exp12_summary.json")
    if not os.path.exists(summary_path):
        pytest.skip("exp12_summary.json not generated yet")
    with open(summary_path, "r", encoding="utf-8") as f:
        s = json.load(f)
    assert s["total_regret_bound_violations"] == 0
    assert s["max_mixability_slack"] <= 1e-12
