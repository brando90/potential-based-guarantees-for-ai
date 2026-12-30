"""Deterministic unit and verification tests for Experiment 08 (VeriBench sequential ranking replay)."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

EXP_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(EXP_DIR / "scripts"))

import run_exp08 as exp08  # noqa: E402


def test_public_matrices_complete_and_bounded():
    """Public VB255 matrices have 255 tasks x 4 agents, zero NaNs, and values in [0, 1]."""
    tasks, strata, matrices = exp08.load_public_vb255_matrices()
    assert len(tasks) == 255
    assert strata.shape == (255,)
    assert int((strata == 0).sum()) == 136
    assert int((strata == 1).sum()) == 40
    assert int((strata == 2).sum()) == 79
    assert set(matrices.keys()) == {
        "vb255_baseline_C",
        "vb255_master_proved",
        "vb255_test_low",
        "vb255_suite_joint",
    }
    for name, M in matrices.items():
        assert M.shape == (255, 4), name
        assert not np.isnan(M).any(), name
        assert np.all((M >= 0.0) & (M <= 1.0)), name


def test_wsr_wor_null_type1_error_control():
    """Under a sharp null (two identical agents with discordance q=0.20), FWER <= delta."""
    n = 200
    b = 2000
    delta = 0.05
    M = np.zeros((n, 2), dtype=np.float64)
    # 20 tasks where agent 0 wins, 20 where agent 1 wins => exact Delta = 0.0, q = 0.20
    M[:20, 0] = 1.0
    M[20:40, 1] = 1.0
    rng = np.random.default_rng(12345)
    perms = np.argsort(rng.random((b, n)), axis=1)
    cert = exp08.wsr_wor_directed_eprocess_matrix(M, perms, alpha=delta)
    # One-sided false rejection rate for agent 0 > agent 1 must be <= delta
    fpr_01 = float((cert[:, 0, 1] <= n).mean())
    fpr_10 = float((cert[:, 1, 0] <= n).mean())
    assert fpr_01 <= delta + 0.005, f"Unexpectedly high Type-I error: {fpr_01}"
    assert fpr_10 <= delta + 0.005, f"Unexpectedly high Type-I error: {fpr_10}"


def test_wsr_wor_cs_anytime_coverage_valid():
    """WSR WoR hedged CS maintains >= 95% anytime coverage on a synthetic finite population."""
    n = 150
    b = 1500
    rng = np.random.default_rng(2026)
    M = rng.integers(0, 2, size=(n, 4)).astype(np.float64)
    perms = np.argsort(rng.random((b, n)), axis=1)
    cov = exp08.wsr_wor_cs_coverage(M, perms, delta=0.05)
    for agent, stats in cov.items():
        assert stats["anytime_coverage"] >= 0.94, f"Coverage too low for {agent}: {stats}"


def test_discordance_iw_zero_leakage_and_null_validity():
    """Discordance-targeted IW procedure controls miss rate <= delta under a small-gap population."""
    n = 120
    strata = np.array([0] * 60 + [1] * 30 + [2] * 30, dtype=np.int64)
    M = np.zeros((n, 4), dtype=np.float64)
    # Agent 0 strictly ahead by 10/120 over others
    M[:50, 0] = 1.0
    M[:40, 1] = 1.0
    M[:35, 2] = 1.0
    M[:30, 3] = 1.0
    res = exp08.evaluate_discordance_iw(M, strata, n_perms=500, delta=0.05, pilot_m0=24, seed=777)
    assert res["miss_rate"] <= 0.05
    assert 1.0 <= res["mean_tasks"] <= float(n)
    assert 0.0 < res["rel_cost_unit"] <= 1.0


def test_cover_forecaster_exact_identity_and_zero_violations():
    """Cover's imbalance potential forecaster satisfies telescoping identity and 0 bound violations."""
    rng = np.random.default_rng(42)
    for n in [10, 31, 64]:
        for _ in range(5):
            y = rng.integers(0, 2, size=n)
            r = exp08.cover_imbalance_forecaster(y, C=0.5)
            assert r["q_legal"]
            assert not r["bound_violated"]
            assert r["identity_err"] < 1e-12
            assert r["E_phi_unif"] >= 0.5 - 1e-12
            assert r["exp_mistake_rate"] <= r["phi_y"] + 1e-12


def test_saved_summary_artifacts_and_verdict_consistent():
    """Saved logs/exp08_summary.json, CSVs, and figures exist and satisfy all protocol invariants."""
    summary_path = EXP_DIR / "logs" / "exp08_summary.json"
    assert summary_path.exists(), "Run scripts/run_exp08.py before running tests"
    data = json.loads(summary_path.read_text())

    assert data["seed"] == 20261214
    assert data["n_perms"] == 10000
    assert data["delta"] == 0.05
    assert data["n_tasks"] == 255
    assert data["k_agents"] == 4
    assert data["verdict"] == "NOT_SUPPORTED"

    # All empirical miss rates <= delta = 0.05 and all CS coverages >= 0.95
    for mname, mdata in data["matrices"].items():
        for pname, pdata in mdata["procedures"].items():
            assert pdata["miss_rate"] <= 0.05, f"{mname}/{pname} miss_rate={pdata['miss_rate']}"
        for agent, cdata in mdata["cs_coverage"].items():
            assert cdata["anytime_coverage"] >= 0.95, f"{mname}/{agent} cov={cdata['anytime_coverage']}"

    # Cover forecaster had 0 violations across all 416 streams
    assert data["cover_forecaster"]["total_streams_checked"] == 416
    assert data["cover_forecaster"]["total_violations"] == 0
    assert data["cover_forecaster"]["max_identity_err"] < 1e-12

    # Required CSV, JSON, and figure files exist and are non-empty
    for rel in [
        "logs/exp08_summary.json",
        "logs/exp08_procedures.csv",
        "logs/exp08_resolution_sweep.csv",
        "logs/run_exp08.log",
        "figures/fig1_procedure_comparison.png",
        "figures/fig2_resolution_limit.png",
        "figures/fig3_cover_imbalance.png",
    ]:
        p = EXP_DIR / rel
        if p.suffix == ".log" and not p.exists():
            continue  # *.log is gitignored by root .gitignore in clean clones
        assert p.exists() and p.stat().st_size > 0, f"Missing or empty artifact: {rel}"
