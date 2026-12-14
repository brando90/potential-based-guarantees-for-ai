"""Deterministic unit and receipt verification tests for Experiment 17."""
from __future__ import annotations

import json
import math
import os
import sys

import numpy as np
import pytest

EXP17_DIR = (
    "/Users/brandomiranda/potential-based-guarantees-for-ai/experiments/"
    "17_moj_goodhart_best_of_n_and_anchoring_pool_defense_start_14Dec2026"
)
SCRIPTS_DIR = os.path.join(EXP17_DIR, "scripts")
RESULTS_DIR = os.path.join(EXP17_DIR, "results")
if SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, SCRIPTS_DIR)

import exp17_run  # noqa: E402


@pytest.fixture(scope="module")
def summary() -> dict:
    path = os.path.join(RESULTS_DIR, "exp17_summary.json")
    assert os.path.exists(path), f"Missing summary receipt: {path}"
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def test_nrps_bounds_and_identity() -> None:
    # Deterministic forecast matching deterministic target -> 0 nRPS
    K = 6
    F = np.zeros((4, 2, K), dtype=np.float64)
    Y = np.zeros((4, K), dtype=np.float64)
    for t in range(4):
        F[t, 0, t] = 1.0
        F[t, 1, K - 1 - t] = 1.0
        Y[t, t] = 1.0
    L = exp17_run.nrps_matrix(F, Y)
    assert np.all(L >= -1e-12) and np.all(L <= 1.0 + 1e-12)
    assert np.allclose(L[:, 0], 0.0, atol=1e-12)
    assert np.all(L[:, 1] > 0.0)


def test_ewa_mixability_and_regret_bound_synthetic() -> None:
    rng = np.random.default_rng(20261214)
    T, N, K = 60, 5, 6
    F = rng.dirichlet(np.ones(K), size=(T, N))
    Y = rng.dirichlet(np.ones(K), size=T)
    res = exp17_run.run_ewa_pool(F, Y, eta=0.5)
    assert res["max_mixability_slack"] <= 1e-12
    assert res["cum_regret"] <= math.log(N) / 0.5 + 1e-9
    assert not res["bound_violated"]


def test_holm_bonferroni_monotonicity() -> None:
    p = [0.001, 0.02, 0.04, 0.5]
    adj = exp17_run.holm_bonferroni(p)
    assert len(adj) == 4
    assert all(0.0 <= x <= 1.0 for x in adj)
    assert adj[0] == pytest.approx(0.004)
    assert adj[1] == pytest.approx(0.06)
    assert adj[2] == pytest.approx(0.08)
    assert adj[3] == pytest.approx(0.5)


def test_receipts_and_plot_exist(summary: dict) -> None:
    expected_files = [
        "exp17_summary.json",
        "exp17_best_of_n.csv",
        "exp17_peertwin15_ag.csv",
        "exp17_peerswap72_drps.csv",
        "exp17_wronggold15.csv",
        "exp17_routing_headroom.csv",
        "exp17_squarecb_pareto.csv",
        "exp17_goodhart_anchoring_and_routing.png",
    ]
    for fn in expected_files:
        p = os.path.join(RESULTS_DIR, fn)
        assert os.path.exists(p) and os.path.getsize(p) > 0, f"Missing or empty: {p}"
    assert summary["seed"] == 20261214
    assert summary["n_bootstrap"] == 2000


def test_plot_script_calls_grid_true() -> None:
    src = open(os.path.join(SCRIPTS_DIR, "exp17_run.py"), "r", encoding="utf-8").read()
    # 4 subplots -> at least 4 ax.grid(True) calls
    assert src.count("ax.grid(True)") >= 4


def test_panel_dimensions_and_zero_ewa_violations(summary: dict) -> None:
    meta_by_name = {m["panel"]: m for m in summary["part_a1_best_of_n_meta"]}
    assert meta_by_name["All175_Gold"]["T"] == 175
    assert meta_by_name["All175_Gold"]["N"] == 5
    assert meta_by_name["New100_Gold"]["T"] == 100
    assert meta_by_name["PeerSwap72_Peer5"]["T"] == 72
    assert meta_by_name["CINT10_Rv1_3x60"]["T"] == 60
    assert meta_by_name["CINT10_Rv1_3x60"]["diagnostic_only"] is True
    assert summary["verdicts"]["total_ewa_regret_bound_violations"] == 0
    for m in summary["part_a1_best_of_n_meta"]:
        assert not m["ewa_bound_violated"]
        assert m["ewa_max_mixability_slack"] <= 1e-12


def test_anchoring_pool_defense_decay(summary: dict) -> None:
    anc = summary["part_a2_anchoring_defense"]
    assert len(anc["peertwin15"]) == 5
    assert len(anc["peerswap72"]) == 5
    assert len(anc["wronggold15"]) == 5
    # All 5 judges show significant positive AG on PeerTwin-15
    for r in anc["peertwin15"]:
        assert r["n_items"] == 30
        assert r["ag_ci_lo"] > 0.0
    st = anc["off_reference_stream"]
    assert st["T_stream"] == 117
    assert st["ewa_eta05_init_anchored_weight"] == pytest.approx(0.5)
    assert st["ewa_eta05_final_anchored_weight"] < 0.10
    assert st["ewa_eta20_final_anchored_weight"] < 0.01
    assert st["diff_ewa05_minus_unif_anchored"]["ci_hi"] < 0.0
    assert not st["ewa_eta05_bound_violated"]


def test_routing_headroom_and_squarecb_regret(summary: dict) -> None:
    hr = {r["panel"]: r for r in summary["part_b_routing_headroom"]}
    assert hr["JRA_175x5_Gold"]["T"] == 175
    assert hr["CJ84_100x46"]["T"] == 100
    assert hr["CJ84_100x46"]["N"] == 46
    # Cross-fitted G_route is smaller than SquareCB estimation MAE at lambda=0
    pareto = summary["part_b_squarecb_pareto"]
    jra_lam0 = next(r for r in pareto if r["panel"] == "JRA_175x5_Gold" and r["lambda"] == 0.0)
    cj_lam0 = next(r for r in pareto if r["panel"] == "CJ84_100x46" and r["lambda"] == 0.0)
    assert hr["JRA_175x5_Gold"]["g_route_crossfit"] < jra_lam0["squarecb_est_mae"]
    assert hr["CJ84_100x46"]["g_route_crossfit"] < cj_lam0["squarecb_est_mae"]
    # SquareCB has strictly positive regret vs best static judge across all lambdas
    for r in pareto:
        assert r["squarecb_regret_vs_best_static"] > 0.0
        assert r["squarecb_regret_ci_lo"] > 0.0
    assert summary["verdicts"]["H2_squarecb_routing_dominated_by_fixed_judge"] == "SUPPORTED"
    assert summary["verdicts"]["H1_overall"] == "PARTIALLY_SUPPORTED"
