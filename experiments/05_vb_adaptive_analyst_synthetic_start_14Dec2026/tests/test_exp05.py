#!/usr/bin/env python3
"""
Unit tests for Experiment 05: Adaptive-analyst attack and defense (synthetic).

Includes an exact hand-calculated verification of the Blum & Hardt (2015, Algorithm 1)
Ladder mechanism update rule, plus invariants for rounding, hard_cap, risk identities,
Blum & Hardt Thm 3.1 bounds, and deterministic reproducibility.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest

# Add scripts/ to import path
SCRIPTS_DIR = Path(__file__).resolve().parent.parent / "scripts"
sys.path.insert(0, str(SCRIPTS_DIR))

from sim_adaptive_analyst import (  # noqa: E402
    blum_hardt_thm31_bounds,
    emp_risk_vec,
    first_crossing,
    ladder_step,
    round_to_grid,
    simulate_boosting_trial,
    simulate_greedy_trial,
    true_risk_vec,
)


def test_ladder_hand_calculated_blum_hardt_algorithm1():
    """
    Exact hand-calculated trace of Blum & Hardt (2015, Algorithm 1) Ladder mechanism
    with step size eta = 0.10, initialized at R_0 = 1.00.

    Update rule:
      If emp_risk < R_{t-1} - eta:
          R_t = round_to_grid(emp_risk, eta)
      Else:
          R_t = R_{t-1}

    Hand trace (eta = 0.10):
      t=1: emp=0.52 -> 0.52 < 1.00 - 0.10 = 0.90 (TRUE)  -> round(0.52, 0.10) = 0.50, updated=True
      t=2: emp=0.45 -> 0.45 < 0.50 - 0.10 = 0.40 (FALSE) -> R_2 = 0.50, updated=False
      t=3: emp=0.40 -> 0.40 < 0.50 - 0.10 = 0.40 (FALSE, strict inequality) -> R_3 = 0.50, updated=False
      t=4: emp=0.39 -> 0.39 < 0.50 - 0.10 = 0.40 (TRUE)  -> round(0.39, 0.10) = 0.40, updated=True
      t=5: emp=0.31 -> 0.31 < 0.40 - 0.10 = 0.30 (FALSE) -> R_5 = 0.40, updated=False
      t=6: emp=0.24 -> 0.24 < 0.40 - 0.10 = 0.30 (TRUE)  -> round(0.24, 0.10) = 0.20, updated=True
      t=7: emp=0.12 -> 0.12 < 0.20 - 0.10 = 0.10 (FALSE) -> R_7 = 0.20, updated=False
      t=8: emp=0.04 -> 0.04 < 0.20 - 0.10 = 0.10 (TRUE)  -> round(0.04, 0.10) = 0.00, updated=True
    """
    eta = 0.10
    emp_sequence = [0.52, 0.45, 0.40, 0.39, 0.31, 0.24, 0.12, 0.04]
    expected_r = [0.50, 0.50, 0.50, 0.40, 0.40, 0.20, 0.20, 0.00]
    expected_upd = [True, False, False, True, False, True, False, True]

    r_prev = 1.0
    for t, (emp, exp_r, exp_u) in enumerate(zip(emp_sequence, expected_r, expected_upd), start=1):
        r_new, upd = ladder_step(r_prev, emp, eta)
        assert upd is exp_u, f"Step t={t}: expected updated={exp_u}, got {upd}"
        assert math.isclose(r_new, exp_r, abs_tol=1e-12), (
            f"Step t={t}: expected R_t={exp_r}, got {r_new}"
        )
        r_prev = r_new


@pytest.mark.parametrize("eta", [0.05, 0.10, 0.20])
def test_ladder_monotonicity_and_max_updates(eta: float):
    """
    Ladder output R_t must be monotonically non-increasing and can update at most
    floor(1 / eta) times across any adversarial sequence of empirical risks.
    """
    rng = np.random.default_rng(12345)
    # Worst-case slowly descending empirical risk from 1.0 down to 0.0
    emp_seq = np.linspace(1.0, 0.0, 2001)
    r_prev = 1.0
    updates = 0
    for emp in emp_seq:
        r_new, upd = ladder_step(r_prev, float(emp), eta)
        assert r_new <= r_prev + 1e-12
        if upd:
            assert r_new <= r_prev - eta + 1e-12
            updates += 1
        r_prev = r_new
    max_updates = int(math.floor(1.0 / eta + 1e-12))
    assert updates <= max_updates, f"eta={eta}: {updates} updates exceeded floor(1/eta)={max_updates}"

    # Also test random sequence
    r_prev = 1.0
    updates_rand = 0
    for emp in rng.uniform(0.0, 1.0, size=500):
        r_new, upd = ladder_step(r_prev, float(emp), eta)
        assert r_new <= r_prev + 1e-12
        if upd:
            updates_rand += 1
        r_prev = r_new
    assert updates_rand <= max_updates


def test_round_to_grid_exact():
    assert math.isclose(round_to_grid(0.474, 0.05), 0.45, abs_tol=1e-12)
    assert math.isclose(round_to_grid(0.476, 0.05), 0.50, abs_tol=1e-12)
    assert math.isclose(round_to_grid(0.314, 0.01), 0.31, abs_tol=1e-12)
    assert math.isclose(round_to_grid(0.316, 0.01), 0.32, abs_tol=1e-12)


def test_true_and_empirical_risk_identities():
    p = np.array([0.0, 0.25, 0.75, 1.0])
    y = np.array([0, 0, 1, 1], dtype=np.int8)
    f_exact = np.array([0, 0, 1, 1], dtype=np.int8)
    f_all_zero = np.zeros(4, dtype=np.int8)
    f_all_one = np.ones(4, dtype=np.int8)

    assert math.isclose(emp_risk_vec(f_exact, y), 0.0, abs_tol=1e-12)
    # True risk of f_exact: mean([0.0, 0.25, 0.25, 0.0]) = 0.125
    assert math.isclose(true_risk_vec(f_exact, p), 0.125, abs_tol=1e-12)
    # True risk of all-zero is mean(p) = 0.5; all-one is mean(1 - p) = 0.5
    assert math.isclose(true_risk_vec(f_all_zero, p), 0.5, abs_tol=1e-12)
    assert math.isclose(true_risk_vec(f_all_one, p), 0.5, abs_tol=1e-12)


def test_hard_cap_freezes_after_cap():
    rng = np.random.default_rng(77)
    n = 107
    p = rng.beta(2.0, 2.0, size=n)
    y = (rng.random(n) < p).astype(np.int8)
    k_cap = int(math.floor(0.10 * n))  # 10

    err_b, gain_b = simulate_boosting_trial(np.random.default_rng(11), p, y, "hard_cap", 40)
    assert np.allclose(err_b[k_cap - 1 :], err_b[k_cap - 1])
    assert np.allclose(gain_b[k_cap - 1 :], gain_b[k_cap - 1])

    err_g, gain_g = simulate_greedy_trial(np.random.default_rng(11), p, y, "hard_cap", 40)
    assert np.allclose(err_g[k_cap - 1 :], err_g[k_cap - 1])
    assert np.allclose(gain_g[k_cap - 1 :], gain_g[k_cap - 1])


def test_deterministic_reproducibility():
    p = np.full(50, 0.5)
    y = np.array([i % 2 for i in range(50)], dtype=np.int8)

    e1, g1 = simulate_boosting_trial(np.random.default_rng(42), p, y, "raw", 60)
    e2, g2 = simulate_boosting_trial(np.random.default_rng(42), p, y, "raw", 60)
    assert np.array_equal(e1, e2)
    assert np.array_equal(g1, g2)

    e3, g3 = simulate_greedy_trial(np.random.default_rng(42), p, y, "ladder_0.10", 60)
    e4, g4 = simulate_greedy_trial(np.random.default_rng(42), p, y, "ladder_0.10", 60)
    assert np.array_equal(e3, e4)
    assert np.array_equal(g3, g4)


def test_blum_hardt_thm31_bounds_vacuous_at_private_sizes():
    for n in (107, 214):
        b = blum_hardt_thm31_bounds(n=n, k=n, eta=0.10, delta=0.05)
        assert b["finite_sample_bound"] > 0.35
        assert b["asymp_2x_rate"] > 0.50


def test_first_crossing_helper():
    arr = np.array([0.02, 0.05, 0.10, 0.101, 0.20])
    assert first_crossing(arr, 0.10) == 4  # 1-based strict > 0.10
    assert first_crossing(arr, 0.50) == -1
