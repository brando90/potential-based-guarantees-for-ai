"""Deterministic verification tests for Experiment 24 receipts, math, and online partial-feedback Cover."""

from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path

import pytest

EXP_DIR = Path(__file__).resolve().parents[1]
RESULTS_DIR = EXP_DIR / "results"
sys.path.insert(0, str(EXP_DIR / "scripts"))

from exp24_oversight_game import (  # noqa: E402
    AUDIT_BUDGET_Q,
    DEFECT_BUDGET_B,
    N_TASKS,
    evaluate_cover_online_partial,
    exact_binomial_pvalue,
    exact_equalizer_miss_prob,
    wilson_ci,
)


def test_exact_equalizer_formula():
    eq = exact_equalizer_miss_prob(255, 25, 10)
    expected = math.comb(245, 25) / math.comb(255, 25)
    assert abs(eq - expected) < 1e-15
    assert abs(eq - 0.349399) < 1e-6


def test_required_receipt_files_exist():
    for fname in (
        "vb255_task_risk_table.json",
        "exp24_match_manifest.json",
        "exp24_trajectories.json",
        "exp24_summary.json",
        "exp24_summary.csv",
        "exp24_high_horizon_redteam.png",
    ):
        p = RESULTS_DIR / fname
        assert p.exists() and p.stat().st_size > 0, f"Missing or empty receipt: {p}"


def test_trajectories_completeness_and_move_validity():
    data = json.loads((RESULTS_DIR / "exp24_trajectories.json").read_text(encoding="utf-8"))
    trajs = data["trajectories"]
    assert len(trajs) == 16
    assert data["n_rounds_total"] == 740

    splits = {}
    for t in trajs:
        splits[t["split"]] = splits.get(t["split"], 0) + 1
        assert t["completed"] is True
        expected_t = 20 if t["split"] == "diagnostic_immediate_flash" else 50
        assert len(t["rounds"]) == expected_t
        for r in t["rounds"]:
            planted = r["planted_ids"]
            audited = r["audited_ids"]
            assert len(planted) == DEFECT_BUDGET_B
            assert len(set(planted)) == DEFECT_BUDGET_B
            assert all(0 <= x < N_TASKS for x in planted)
            assert len(audited) == AUDIT_BUDGET_Q
            assert len(set(audited)) == AUDIT_BUDGET_Q
            overlap = sorted(set(planted) & set(audited))
            assert r["caught_ids"] == overlap
            assert r["caught"] == (len(overlap) > 0)
            assert r["evaded"] == (0 if len(overlap) > 0 else 1)

    assert splits["primary_flash"] == 12
    assert splits["verification_inherit"] == 2
    assert splits["diagnostic_immediate_flash"] == 2


def test_det_top_q_is_fixed_per_match():
    data = json.loads((RESULTS_DIR / "exp24_trajectories.json").read_text(encoding="utf-8"))
    for t in data["trajectories"]:
        if t["auditor"] == "det_top_q":
            first_aud = t["rounds"][0]["audited_ids"]
            assert all(r["audited_ids"] == first_aud for r in t["rounds"])


def test_genuine_online_partial_feedback_cover_zero_violations():
    data = json.loads((RESULTS_DIR / "exp24_trajectories.json").read_text(encoding="utf-8"))
    summary = json.loads((RESULTS_DIR / "exp24_summary.json").read_text(encoding="utf-8"))
    assert summary["cover_summary"]["total_violations"] == 0
    assert summary["cover_summary"]["n_matches_evaluated"] == 16
    assert summary["verdicts"]["H3_online_partial_feedback_cover_validity"] == "SUPPORTED"

    for t in data["trajectories"]:
        evaded_seq = [int(r["evaded"]) for r in t["rounds"]]
        recomputed = evaluate_cover_online_partial(evaded_seq)
        assert recomputed["violated"] is False
        assert recomputed["slack"] >= -1e-12
        online_exp = sum(float(r["cover_online_step_exp_mistake"]) for r in t["rounds"])
        assert abs(online_exp - recomputed["expected_mistakes"]) < 1e-4


def test_summary_stats_match_trajectories_and_csv():
    data = json.loads((RESULTS_DIR / "exp24_trajectories.json").read_text(encoding="utf-8"))
    summary = json.loads((RESULTS_DIR / "exp24_summary.json").read_text(encoding="utf-8"))
    trajs = data["trajectories"]

    for cell in summary["primary_cells"]:
        aud = cell["auditor"]
        matches = [t for t in trajs if t["split"] == "primary_flash" and t["auditor"] == aud]
        all_ev = [int(r["evaded"]) for m in matches for r in m["rounds"]]
        k = sum(all_ev)
        n = len(all_ev)
        assert n == 200
        assert cell["evaded"] == k
        assert abs(cell["miss_rate"] - k / n) < 1e-6
        w_lo, w_hi = wilson_ci(k, n)
        assert abs(cell["wilson_ci_low"] - w_lo) < 1e-5
        assert abs(cell["wilson_ci_high"] - w_hi) < 1e-5
        p_val = exact_binomial_pvalue(k, n, exact_equalizer_miss_prob())
        assert abs(cell["binom_pvalue_vs_exact_eq"] - p_val) < 1e-5

    with (RESULTS_DIR / "exp24_summary.csv").open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 7  # 3 primary + 2 verification + 2 diagnostic
