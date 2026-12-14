"""Deterministic pytest suite for Experiment 07 (Mixture of Judges: E1 & E2)."""
from __future__ import annotations

import math
import os
import sys

import numpy as np
import pytest

TEST_DIR = os.path.dirname(os.path.abspath(__file__))
EXP_DIR = os.path.dirname(TEST_DIR)
SCRIPT_DIR = os.path.join(EXP_DIR, "scripts")
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from core import (
    diversity_batch,
    diversity_per_item,
    holm_bonferroni,
    nrps_matrix,
    nrps_pool,
    project_simplex,
    run_ewa,
    solve_hindsight_mixture,
    task_cluster_bootstrap_indices,
)
from panels import load_all_panels

SEED = 20261214


@pytest.fixture(scope="module")
def all_panels():
    return load_all_panels()


def test_nrps_exact_against_direct_summation():
    rng = np.random.default_rng(SEED)
    T, N, K = 15, 5, 6
    F = rng.dirichlet(np.ones(K), size=(T, N))
    Y = rng.dirichlet(np.ones(K), size=T)
    L_fast = nrps_matrix(F, Y)

    # Direct summation over r in {0..K-1}
    L_direct = np.zeros((T, N), dtype=np.float64)
    for t in range(T):
        for i in range(N):
            Fq = np.cumsum(F[t, i])[:-1]
            acc = 0.0
            for r in range(K):
                ind = np.array([1.0 if r <= k else 0.0 for k in range(K - 1)])
                acc += Y[t, r] * np.mean((Fq - ind) ** 2)
            L_direct[t, i] = acc

    assert np.max(np.abs(L_fast - L_direct)) < 1e-14
    assert np.all(L_fast >= -1e-15) and np.all(L_fast <= 1.0 + 1e-15)


def test_ambiguity_identity_synthetic_under_1e12():
    rng = np.random.default_rng(SEED + 1)
    T, N, K = 30, 8, 6
    F = rng.dirichlet(np.ones(K), size=(T, N))
    Y = rng.dirichlet(np.ones(K), size=T)
    L_mat = nrps_matrix(F, Y)
    for _ in range(25):
        w = rng.dirichlet(np.ones(N))
        lp = nrps_pool(F, Y, w)
        avg_l = L_mat @ w
        D = diversity_per_item(F, w)
        err = np.max(np.abs(lp - (avg_l - D)))
        assert err < 1e-12, f"Synthetic ambiguity identity error {err}"


def test_ambiguity_identity_all_real_panels_under_1e12(all_panels):
    rng = np.random.default_rng(SEED + 2)
    for panel in all_panels:
        L_mat = nrps_matrix(panel.forecasts, panel.targets)
        W = rng.dirichlet(np.ones(panel.N), size=20)
        D_vec = diversity_batch(panel.forecasts, W)
        for m in range(20):
            w = W[m]
            lp = nrps_pool(panel.forecasts, panel.targets, w)
            avg_l = L_mat @ w
            D_t = diversity_per_item(panel.forecasts, w)
            assert np.max(np.abs(lp - (avg_l - D_t))) < 1e-12
            assert abs(float(D_t.mean()) - float(D_vec[m])) < 1e-12


def test_ewa_half_mixability_and_2lnN_bound_all_panels(all_panels):
    for panel in all_panels:
        bound = 2.0 * math.log(panel.N)
        order = np.arange(panel.T)
        res = run_ewa(panel.forecasts, panel.targets, eta=0.5, order=order)
        assert res["max_mixability_slack"] <= 1e-12, (
            f"{panel.name}: mixability violated ({res['max_mixability_slack']})"
        )
        assert res["cum_regret"] <= bound + 1e-12, (
            f"{panel.name}: regret {res['cum_regret']} > 2 ln N = {bound}"
        )


def test_ewa_half_worst_case_synthetic_adversary():
    """Verify T4 (Reg <= 2 ln N) against an explicit alternating worst-case binary sequence."""
    T, N, K = 100, 10, 6
    rng = np.random.default_rng(SEED + 3)
    # Extreme corner forecasts (all mass on 0 or all mass on 5)
    F = np.zeros((T, N, K), dtype=np.float64)
    for t in range(T):
        for i in range(N):
            c = 0 if ((t + i) % 2 == 0) else K - 1
            F[t, i, c] = 1.0
    Y = np.zeros((T, K), dtype=np.float64)
    for t in range(T):
        Y[t, K - 1 if t % 3 == 0 else 0] = 1.0

    res = run_ewa(F, Y, eta=0.5, order=np.arange(T))
    assert res["max_mixability_slack"] <= 1e-12
    assert res["cum_regret"] <= 2.0 * math.log(N) + 1e-12


def test_hindsight_simplex_qp_optimality(all_panels):
    rng = np.random.default_rng(SEED + 4)
    for panel in all_panels:
        L_mat = nrps_matrix(panel.forecasts, panel.targets)
        best_single = float(np.min(L_mat.mean(axis=0)))
        w_star, opt_val = solve_hindsight_mixture(panel.forecasts, panel.targets)
        assert np.all(w_star >= -1e-12)
        assert abs(float(w_star.sum()) - 1.0) < 1e-10
        assert opt_val <= best_single + 1e-9
        # Check against 50 random simplex mixtures
        for _ in range(50):
            w_r = rng.dirichlet(np.ones(panel.N))
            val_r = float(nrps_pool(panel.forecasts, panel.targets, w_r).mean())
            assert opt_val <= val_r + 1e-9


def test_panel_integrity_and_rv1_diagnostic_tags(all_panels):
    names = {p.name for p in all_panels}
    assert len(all_panels) == 6
    assert "TTJ28_Rv1_old_11x75" in names
    assert "CINT10_Rv1_3x60" in names
    for p in all_panels:
        assert not np.isnan(p.forecasts).any()
        assert not np.isnan(p.targets).any()
        assert np.allclose(p.forecasts.sum(axis=-1), 1.0, atol=1e-9)
        assert np.allclose(p.targets.sum(axis=-1), 1.0, atol=1e-9)
        if "Rv1" in p.name:
            assert p.diagnostic_only is True
        else:
            assert p.diagnostic_only is False


def test_holm_bonferroni_and_simplex_projection():
    p_adj = holm_bonferroni([0.001, 0.04, 0.03, 0.5])
    assert len(p_adj) == 4
    assert abs(p_adj[0] - 0.004) < 1e-12
    assert abs(p_adj[2] - 0.09) < 1e-12
    assert abs(p_adj[1] - 0.09) < 1e-12  # monotonicity enforced
    assert abs(p_adj[3] - 0.5) < 1e-12

    v = np.array([-2.0, 0.5, 3.0, 0.1])
    w = project_simplex(v)
    assert np.all(w >= -1e-15) and abs(float(w.sum()) - 1.0) < 1e-12


def test_deterministic_reproducibility(all_panels):
    p = all_panels[1]  # CJ86_frontier_6x100
    b1 = task_cluster_bootstrap_indices(p.tasks, n_draws=20, seed=SEED)
    b2 = task_cluster_bootstrap_indices(p.tasks, n_draws=20, seed=SEED)
    for a, b in zip(b1, b2):
        assert np.array_equal(a, b)
    r1 = run_ewa(p.forecasts, p.targets, eta=0.5, order=np.arange(p.T))
    r2 = run_ewa(p.forecasts, p.targets, eta=0.5, order=np.arange(p.T))
    assert np.allclose(r1["reg_curve"], r2["reg_curve"], atol=0.0)
