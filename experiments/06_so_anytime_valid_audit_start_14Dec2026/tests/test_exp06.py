"""Deterministic pytest verification suite for Experiment 06."""

from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

EXP_DIR = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = EXP_DIR / "scripts"
LOGS_DIR = EXP_DIR / "logs"
FIGURES_DIR = EXP_DIR / "figures"

sys.path.insert(0, str(SCRIPTS_DIR))

import regression_exp02  # noqa: E402
import run_exp06  # noqa: E402


def test_step_a_exp02_regression_exact_match() -> None:
    res = regression_exp02.run_regression()
    assert res["status"] == "PASS"
    assert res["provenance_files_verified"] == 9
    assert res["ttj28_pooled_q91"]["majority_2of3"]["implied_1strike_fr_q91"] == 0.614374
    assert res["ttj28_pooled_q91"]["gpt-6-astra"]["implied_1strike_fr_q91"] == 0.979203
    assert res["ttj28_backtest_q91_eps30"]["majority_2of3"]["one_strike_fr_k"] == 966
    assert res["ttj28_backtest_q91_eps30"]["majority_2of3"]["one_strike_miss_k"] == 116
    assert res["vb200_backtest_exact_match"][80]["detect_sparse_refuted_codex_k"] == 4522


def test_betting_wealth_nonnegative_and_deterministic() -> None:
    rng = np.random.default_rng(12345)
    X = (rng.random((200, 100)) < 0.05).astype(np.float64)
    for wor in (False, True):
        for direction in ("upper", "lower"):
            K1 = run_exp06.compute_betting_wealth(X, 0.05, delta=0.05, wor=wor, N=100, direction=direction)
            K2 = run_exp06.compute_betting_wealth(X, 0.05, delta=0.05, wor=wor, N=100, direction=direction)
            assert np.array_equal(K1, K2)
            assert np.all(K1 >= 0.0)


def test_supermartingale_ville_property_wr_and_wor() -> None:
    rng = np.random.default_rng(20261214)
    # WR null: X ~ Ber(0.10), testing m_null = 0.10
    X_wr = (rng.random((5000, 120)) < 0.10).astype(np.float64)
    K_wr = run_exp06.compute_betting_wealth(X_wr, 0.10, delta=0.05, wor=False, N=120, direction="upper")
    # Mean wealth under null must be <= 1 (up to tiny MC noise)
    assert float(np.mean(K_wr[:, -1])) <= 1.08
    # Anytime Type-I <= 0.05 (up to MC margin)
    type1_wr = float(np.mean(np.max(K_wr, axis=1) >= 20.0))
    assert type1_wr <= 0.055

    # WoR null: finite population N=100 with exact B=10 defects (mu=0.10)
    base = np.zeros((5000, 100), dtype=np.float64)
    base[:, :10] = 1.0
    order = np.argsort(rng.random((5000, 100)), axis=1)
    X_wor = base[np.arange(5000)[:, None], order]
    K_wor = run_exp06.compute_betting_wealth(X_wor, 0.10, delta=0.05, wor=True, N=100, direction="upper")
    assert float(np.mean(K_wor[:, -1])) <= 1.08
    type1_wor = float(np.mean(np.max(K_wor, axis=1) >= 20.0))
    assert type1_wor <= 0.055


def test_wor_deterministic_certification_when_impossible() -> None:
    # N=20, m_null=0.25 (needs >= 5 ones). If all 16 observed are 0, only 4 remain -> impossible -> +inf
    X = np.zeros((1, 20), dtype=np.float64)
    K = run_exp06.compute_betting_wealth(X, 0.25, delta=0.05, wor=True, N=20, direction="upper")
    assert K[0, 15] > 1e6  # at t=16 (index 15), rem=5 -> m_t=5/5=1.0; huge finite wealth
    assert np.isinf(K[0, 16])  # at t=17 (index 16), rem=4 -> m_t=5/4=1.25 > 1.0 -> deterministic +inf


def test_batch_checkpoints_valid() -> None:
    for q_max in (175, 255):
        for sched in ("1", "2", "4", "8", "inf"):
            pts = run_exp06.make_batch_checkpoints(q_max, sched)
            assert pts == sorted(set(pts))
            assert pts[0] >= 1 and pts[-1] == q_max
            if sched == "inf":
                assert len(pts) == q_max
            else:
                assert len(pts) <= int(sched)


def test_information_theoretic_hypergeometric_floor() -> None:
    for N, eps_tol, delta in ((175, 0.05, 0.05), (255, 0.05, 0.05), (255, 0.30, 0.05)):
        lb = run_exp06.information_theoretic_lower_bounds(N, 1.0, 0.0, eps_tol, delta)
        q = lb["ideal_hypergeom_wor_min_q"]
        B = math.ceil(eps_tol * N)
        assert math.comb(N - B, q) / math.comb(N, q) <= delta
        assert math.comb(N - B, q - 1) / math.comb(N, q - 1) > delta


def test_saved_artifacts_and_coverage_gates() -> None:
    for p in (
        LOGS_DIR / "regression.txt",
        LOGS_DIR / "regression_summary.json",
        LOGS_DIR / "exp06_main_results.csv",
        LOGS_DIR / "exp06_summary.json",
        LOGS_DIR / "exp06_run.log",
        FIGURES_DIR / "exp06_auditor_comparison.png",
        FIGURES_DIR / "exp06_batches_and_regime_boundary.png",
    ):
        if p.suffix == ".log" and not p.exists():
            continue  # *.log is gitignored by root .gitignore in clean clones
        assert p.exists() and p.stat().st_size > 0, f"Missing or empty artifact: {p}"

    summary = json.loads((LOGS_DIR / "exp06_summary.json").read_text())
    assert summary["n_fleets_per_cell"] == 10_000
    assert summary["seed"] == 20261214
    assert summary["overall_primary_verdict_eps_tol_0.05"] == "NOT_SUPPORTED"

    rows = list(csv.DictReader(open(LOGS_DIR / "exp06_main_results.csv", newline="")))
    assert len(rows) == summary["total_rows_written"]

    # Check time-uniform CS coverage >= 0.95 on every continuously monitored row
    cov_rows = [r for r in rows if r["cs_twosided_cov"] != ""]
    assert len(cov_rows) > 0
    for r in cov_rows:
        assert float(r["cs_twosided_cov"]) >= 0.95
        assert float(r["cs_upper_cov"]) >= 0.95

    # Check Type-I <= 0.05 on all WR arms and all VB200 WoR arms at eps* >= eps_tol
    for r in rows:
        if float(r["eps_star"]) >= float(r["eps_tol"]):
            if r["auditor"] == "betting_cs_wr" or (r["dataset"] == "VB200" and r["auditor"] == "betting_cs_wor"):
                assert float(r["certify_rate"]) <= 0.05
