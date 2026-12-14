"""Deterministic pytest suite for Experiment 14: Putnam-AXIOM Cover Potentials."""

from __future__ import annotations

import itertools
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

EXP_DIR = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = EXP_DIR / "scripts"
LOGS_DIR = EXP_DIR / "logs"
FIGS_DIR = EXP_DIR / "figures"
sys.path.insert(0, str(SCRIPTS_DIR))

from cover_potentials import (
    TwoHypothesisCoverPotential,
    azuma_hoeffding_halfwidth,
    exact_rademacher_slack_2hyp,
    mc_estimate_expected_phi,
    run_ewa_aggregate,
    top_k_predictor,
)
from run_exp14 import SEED, build_potentials, generate_stream_orders


@pytest.mark.parametrize("n,d", [(4, 0), (4, 2), (4, 4), (6, 3), (8, 4), (8, 8)])
def test_exact_admissibility_exhaustive_small_n(n: int, d: int) -> None:
    """Verify E_{eps ~ Unif({-1,+1}^n)}[phi(eps)] == 0.5 exactly by 2^n enumeration."""
    h1 = np.full(n, -1, dtype=np.int8)
    h2 = np.full(n, -1, dtype=np.int8)
    h2[:d] = 1
    pot = TwoHypothesisCoverPotential("test", h1, h2)

    all_vals = []
    for bits in itertools.product((-1, 1), repeat=n):
        all_vals.append(pot.evaluate_phi(np.array(bits, dtype=np.int8)))

    exact_mean = float(np.mean(all_vals))
    assert abs(exact_mean - 0.5) < 1e-12
    assert abs(pot.expected_phi_uniform() - 0.5) < 1e-12


def test_admissibility_n200_closed_form_and_mc() -> None:
    """Verify E[phi(eps)] == 0.5 in closed form and within 4 SE via seeded MC on n=200."""
    lomo = np.linspace(0.0, 1.0, 100)
    tfa_o = np.linspace(0.6, 0.99, 100)
    tfa_v = np.linspace(0.5, 0.95, 100)
    pots = build_potentials(100, lomo, tfa_o, tfa_v)

    for pot in pots:
        assert abs(pot.expected_phi_uniform() - 0.5) < 1e-14
        mc_mean, mc_se = mc_estimate_expected_phi(pot, n_draws=4000, seed=SEED)
        assert abs(mc_mean - 0.5) < 4.0 * mc_se


def test_exact_one_over_n_stability() -> None:
    """Verify |phi(y) - phi(y^(i))| <= 1/n for every single-bit flip i in 0..n-1."""
    rng = np.random.default_rng(SEED)
    n = 200
    lomo = rng.random(100)
    tfa_o = rng.random(100)
    tfa_v = rng.random(100)
    pots = build_potentials(100, lomo, tfa_o, tfa_v)
    y = rng.choice(np.array([-1, 1], dtype=np.int8), size=n)

    for pot in pots:
        base_val = pot.evaluate_phi(y)
        for i in range(n):
            y_flip = y.copy()
            y_flip[i] = -y_flip[i]
            diff = abs(pot.evaluate_phi(y_flip) - base_val)
            assert diff <= (1.0 / n) + 1e-14


def test_cover_equalizer_exact_equality_and_l1_across_orders() -> None:
    """Verify mu_A(y) == L1_A(y) == phi(y) across canonical, random, and adversarial orders."""
    rng = np.random.default_rng(SEED)
    n = 200
    lomo = rng.random(100)
    tfa_o = rng.random(100)
    tfa_v = rng.random(100)
    pots = build_potentials(100, lomo, tfa_o, tfa_v)
    y = rng.choice(np.array([-1, 1], dtype=np.int8), size=n)
    orders = generate_stream_orders(y, n_random=5, seed=SEED)

    for _, ord_idx in orders:
        res_list = [p.run_equalizer(y, order=ord_idx) for p in pots]
        for r in res_list:
            assert r.max_bound_violation < 1e-12
            assert r.abs_equality_error < 1e-12
            assert abs(r.deterministic_l1_loss - r.expected_mistake_rate) < 1e-14
            assert np.all((r.probs_plus >= 0.0) & (r.probs_plus <= 1.0))

        ewa = run_ewa_aggregate(res_list, y, order=ord_idx)
        assert ewa.bound_violation < 1e-12
        assert abs(ewa.deterministic_l1_loss - ewa.expected_mistake_rate) < 1e-14
        assert abs(sum(ewa.final_weights.values()) - 1.0) < 1e-12


def test_complexity_matched_slacks_identical() -> None:
    """Verify phi_diff, phi_TFA, and phi_mem share identical exact Rademacher slack."""
    lomo = np.linspace(0.0, 1.0, 100)
    tfa_o = np.linspace(0.6, 0.99, 100)
    tfa_v = np.linspace(0.5, 0.95, 100)
    pots = {p.name: p for p in build_potentials(100, lomo, tfa_o, tfa_v)}

    assert pots["phi_diff"].d_disagree == 100
    assert pots["phi_TFA"].d_disagree == 100
    assert pots["phi_mem"].d_disagree == 100
    assert pots["phi_imb"].d_disagree == 200
    assert abs(pots["phi_diff"].slack - pots["phi_mem"].slack) < 1e-15
    assert abs(pots["phi_TFA"].slack - pots["phi_mem"].slack) < 1e-15
    assert pots["phi_imb"].slack > pots["phi_mem"].slack


def test_azuma_hoeffding_formula() -> None:
    """Verify Azuma-Hoeffding 95% half-width matches sqrt(ln(40)/(2n))."""
    hw = azuma_hoeffding_halfwidth(200, alpha=0.05, range_width=1.0)
    expected = math.sqrt(math.log(40.0) / 400.0)
    assert abs(hw - expected) < 1e-15


def test_saved_logs_and_verdicts_consistent() -> None:
    """Verify saved Experiment 14 logs, figures, and H1/H2/H3 metrics."""
    metrics_path = LOGS_DIR / "exp14_summary_metrics.json"
    ctrl_a_path = LOGS_DIR / "control_a_synthetic_memorizer.csv"
    ctrl_b_path = LOGS_DIR / "control_b_shuffled_pairs.csv"
    summary_path = LOGS_DIR / "real_data_cover_race_summary.csv"
    order_path = LOGS_DIR / "h2_order_verification_all.csv"

    for p in (metrics_path, ctrl_a_path, ctrl_b_path, summary_path, order_path):
        assert p.exists(), f"Missing artifact: {p}"

    for fig in (
        "fig1_controls_h1.png",
        "fig2_sft_trajectories_h3.png",
        "fig3_guarantee_and_correlation_h2_h3.png",
    ):
        assert (FIGS_DIR / fig).exists(), f"Missing figure: {fig}"

    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    assert metrics["H1"]["verdict"] == "SUPPORTED"
    assert metrics["H2"]["verdict"] == "SUPPORTED"
    assert metrics["H2"]["total_cover_violations"] == 0
    assert metrics["H2"]["total_ewa_violations"] == 0
    assert metrics["H2"]["total_cover_runs"] == 5253
    assert metrics["H3"]["verdict"] == "SUPPORTED"

    ctrl_a = pd.read_csv(ctrl_a_path)
    for regime in ("independent_baseline", "difficulty_structured_baseline"):
        vals = ctrl_a[ctrl_a["regime"] == regime].sort_values("k_pct")["delta_mean"].values
        assert np.all(np.diff(vals) > 0), f"Non-monotonic Control A in {regime}"

    ctrl_b = pd.read_csv(ctrl_b_path)
    base_b = ctrl_b[ctrl_b["dataset"] == "phase2_baseline"]
    assert len(base_b) == 20  # 10 models x 2 shuffle types
    assert base_b["ci95_contains_zero"].all()

    summary = pd.read_csv(summary_path)
    assert len(summary) == 26  # 10 baseline + 15 SFT + 1 Phase 1 Qwen-14B
    assert int(summary["n_cover_violations"].sum()) == 0
    assert int(summary["n_ewa_violations"].sum()) == 0
