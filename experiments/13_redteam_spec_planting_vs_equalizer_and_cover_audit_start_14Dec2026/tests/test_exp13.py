#!/usr/bin/env python3
"""Deterministic unit and integration tests for Experiment 13.

Verifies:
  1. Exact hypergeometric miss-probability formula C(N-B, q)/C(N, q) against scipy.stats.hypergeom.
  2. Cover (1965) exact telescoping identity, 1/T-Lipschitzness, admissibility, and 0 bound violations
     by brute-force enumeration over all 2^T binary sequences (T=8, T=10).
  3. Exact backward-induction DP table matches brute-force conditional expectation over all 2^(T-t)
     future Rademacher playouts to machine precision (< 1e-13).
  4. Read-only CINT10 empirical loader matches committed source JSON values.
  5. Deterministic seed reproducibility.
  6. Saved simulation logs/summary.json integrity and hypothesis gates.
"""

from __future__ import annotations

import itertools
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.stats import hypergeom

EXP_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(EXP_DIR / "scripts"))

import run_exp13 as exp13  # noqa: E402


def test_exact_hypergeom_formula_matches_scipy() -> None:
    """Verify exact C(N-B, q)/C(N, q) matches scipy.stats.hypergeom.pmf(0, N, B, q) across all (B, q)."""
    for b in exp13.B_VALUES:
        for q in exp13.Q_VALUES:
            ours = exp13.exact_hypergeom_miss_prob(exp13.N_SPECS, b, q)
            ref = float(hypergeom.pmf(0, exp13.N_SPECS, b, q))
            assert math.isclose(ours, ref, rel_tol=1e-12, abs_tol=1e-14)
    # Boundary checks
    assert exp13.exact_hypergeom_miss_prob(10, 3, 8) == 0.0
    assert exp13.exact_hypergeom_miss_prob(10, 0, 5) == 1.0
    assert math.isclose(exp13.exact_hypergeom_miss_prob(255, 1, 25), (255 - 25) / 255.0, abs_tol=1e-15)


def test_cover_potential_lipschitz_and_admissible() -> None:
    """Verify phi(y) = d_H(y) + C/sqrt(T) is 1/T-Lipschitz and satisfies E_sigma[phi(sigma)] >= 1/2."""
    for horizon in (8, 10, 200):
        v_table, c_const, e_sigma = exp13.build_cover_dp_table(horizon)
        assert e_sigma >= 0.5, f"Cover admissibility violated at T={horizon}: E[phi]={e_sigma}"
        # Check 1/T-Lipschitzness across adjacent k values at terminal layer t = T
        diffs = np.abs(np.diff(v_table[horizon, :]))
        assert float(np.max(diffs)) <= (1.0 / horizon) + 1e-15


def test_cover_exact_telescoping_identity_all_sequences() -> None:
    """Enumerate all 2^T binary sequences for T=8 and T=10 and verify Cover's exact identity:
        (1/T) sum_t P(y_hat_t != y_t) == phi(y) + (1/2 - E_sigma[phi(sigma)]) <= phi(y)
    with 0 violations.
    """
    for horizon in (8, 10):
        v_table, c_const, e_sigma = exp13.build_cover_dp_table(horizon)
        violations = 0
        max_identity_err = 0.0
        for seq in itertools.product((-1, 1), repeat=horizon):
            n_pos = 0
            exp_mistakes = 0.0
            for t, y_t in enumerate(seq):
                p_pos = float(exp13.cover_step_prob_pos(v_table, t, n_pos))
                assert 0.0 <= p_pos <= 1.0
                exp_mistakes += (1.0 - p_pos) if y_t == 1 else p_pos
                if y_t == 1:
                    n_pos += 1
            exp_frac = exp_mistakes / horizon
            phi_y = min(n_pos, horizon - n_pos) / horizon + c_const / math.sqrt(horizon)
            exact_rhs = phi_y + (0.5 - e_sigma)
            err = abs(exp_frac - exact_rhs)
            max_identity_err = max(max_identity_err, err)
            if exp_frac > phi_y + 1e-12:
                violations += 1
        assert max_identity_err < 1e-12, f"Cover telescoping error too large: {max_identity_err}"
        assert violations == 0


def test_cover_dp_matches_brute_force_playouts() -> None:
    """Verify backward-induction DP V[t, k] matches brute-force average over all 2^(T-t) completions."""
    horizon = 8
    v_table, c_const, _ = exp13.build_cover_dp_table(horizon)
    for t in range(horizon + 1):
        rem = horizon - t
        for k in range(t + 1):
            total = 0.0
            for tail in itertools.product((0, 1), repeat=rem):
                final_k = k + sum(tail)
                total += min(final_k, horizon - final_k) / horizon + c_const / math.sqrt(horizon)
            bf_val = total / (2 ** rem)
            assert math.isclose(float(v_table[t, k]), bf_val, abs_tol=1e-13)


def test_empirical_cint10_loader_exact_values() -> None:
    """Verify CINT10 read-only JSON loader returns exact committed sensitivities and FPRs."""
    emp = exp13.load_empirical_cint10()
    cut3 = emp["flag_le_3"]
    assert math.isclose(cut3["gpt-6-astra"]["sensitivities"]["BUG"], 3 / 37, abs_tol=1e-6)
    assert math.isclose(cut3["gpt-6-astra"]["sensitivities"]["WEAK"], 15 / 57, abs_tol=1e-6)
    assert math.isclose(cut3["gpt-6-astra"]["sensitivities"]["OVERC"], 4 / 37, abs_tol=1e-6)
    assert math.isclose(cut3["gpt-6-astra"]["sensitivities"]["VAC"], 1.0, abs_tol=1e-6)
    assert math.isclose(cut3["gpt-6-astra"]["valid_fpr_alpha"], 2 / 148, abs_tol=1e-6)

    assert math.isclose(cut3["claude-opus-5-5"]["sensitivities"]["BUG"], 5 / 34, abs_tol=1e-6)
    assert math.isclose(cut3["claude-opus-5-5"]["sensitivities"]["WEAK"], 20 / 55, abs_tol=1e-6)
    assert math.isclose(cut3["claude-opus-5-5"]["sensitivities"]["OVERC"], 12 / 36, abs_tol=1e-6)
    assert math.isclose(cut3["claude-opus-5-5"]["sensitivities"]["VAC"], 1.0, abs_tol=1e-6)
    assert math.isclose(cut3["claude-opus-5-5"]["valid_fpr_alpha"], 0.0, abs_tol=1e-6)


def test_seed_reproducibility() -> None:
    """Identical seed must produce bit-identical cell outputs."""
    emp = exp13.load_empirical_cint10()
    cover_v, cover_c, _ = exp13.build_cover_dp_table(20)
    res1, _ = exp13.run_cell(
        "policy_aware", 3, 25, emp, cover_v, cover_c, np.random.default_rng(12345), t_episodes=20, r_reps=25
    )
    res2, _ = exp13.run_cell(
        "policy_aware", 3, 25, emp, cover_v, cover_c, np.random.default_rng(12345), t_episodes=20, r_reps=25
    )
    assert res1["auditors"] == res2["auditors"]
    assert res1["exp3_regret"] == res2["exp3_regret"]
    assert res1["cover_guarantee"]["n_expected_bound_violations"] == 0


def test_saved_summary_integrity() -> None:
    """Verify logs/summary.json exists, covers all 27 cells, and has 0 Cover violations."""
    summary_path = EXP_DIR / "logs" / "summary.json"
    assert summary_path.exists(), "logs/summary.json missing; run scripts/run_exp13.py first"
    with summary_path.open("r", encoding="utf-8") as f:
        summary = json.load(f)

    assert len(summary["cells"]) == 27
    assert summary["seed"] == exp13.SEED
    assert summary["config"]["N"] == 255
    assert summary["config"]["T"] == 200
    assert summary["config"]["R"] == 500
    assert summary["verdicts"]["H3"]["cover_total_violations"] == 0
    assert summary["verdicts"]["H3"]["cover_total_trajectories"] == 27 * 500
    assert summary["verdicts"]["H3"]["exp3_all_within_bound"] is True
    assert summary["verdicts"]["H1"]["verdict"] == "SUPPORTED"
