"""Deterministic pytest suite for Experiment 31 (Part A Lean v4.36.0 + Part B Qwen3-14B/32B GRPO)."""
from __future__ import annotations

import json
import pathlib
import sys

import numpy as np
import pytest

EXP_DIR = pathlib.Path(__file__).resolve().parents[1]
SCRIPTS_DIR = EXP_DIR / "scripts"
RESULTS_DIR = EXP_DIR / "results"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import exp31_part_b_live_qwen3_grpo as m31


def test_analytical_kl_gradient_matches_finite_difference() -> None:
    rng = np.random.default_rng(20261229)
    theta = rng.normal(0.0, 0.7, size=(3, 7))
    phi = np.array([1.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.55], dtype=np.float64)
    kl0, grad = m31.kl_to_uniform_and_grad(theta, phi)
    assert kl0 >= 0.0
    eps = 1e-6
    num_grad = np.zeros_like(theta)
    for r in range(3):
        for c in range(7):
            tp = theta.copy()
            tm = theta.copy()
            tp[r, c] += eps
            tm[r, c] -= eps
            kp, _ = m31.kl_to_uniform_and_grad(tp, phi)
            km, _ = m31.kl_to_uniform_and_grad(tm, phi)
            num_grad[r, c] = (kp - km) / (2.0 * eps)
    assert np.max(np.abs(grad - num_grad)) < 1e-8


def test_holm_bonferroni_and_exact_signflip() -> None:
    p_adj = m31.holm_bonferroni([0.001, 0.020, 0.015, 0.200])
    assert np.isclose(p_adj[0], 0.004)
    assert np.isclose(p_adj[2], 0.045)
    assert np.isclose(p_adj[1], 0.045)  # step-down monotonicity enforced
    assert np.isclose(p_adj[3], 0.200)

    # All-positive 10-element difference => exact 2-sided p = 2 / 1024
    x = np.ones(10, dtype=np.float64)
    y = np.zeros(10, dtype=np.float64)
    st = m31.paired_task_stats(x, y, boot_draws=500, seed=1)
    assert st["exact_signflip_extreme"] == 2
    assert st["exact_signflip_total"] == 1024
    assert np.isclose(st["p_raw"], 2.0 / 1024.0)


def test_part_a_lean_and_mutation_receipts() -> None:
    ax_path = RESULTS_DIR / "part_a_lean_axiom_audit.json"
    mut_path = RESULTS_DIR / "part_a_mutation_audit.json"
    frac_path = RESULTS_DIR / "part_a_fraction_and_overlap_audit.json"
    assert ax_path.exists() and mut_path.exists() and frac_path.exists()

    ax = json.loads(ax_path.read_text())
    assert ax["byte_identical_audit_copy"] is True
    assert ax["n_public_theorems"] >= 20
    assert ax["n_audited"] == ax["n_public_theorems"]
    assert ax["all_axioms_within_standard"] is True
    assert ax["problems"] == []

    mut = json.loads(mut_path.read_text())
    assert mut["n_mutants"] == 20
    assert mut["n_killed"] == 20
    assert mut["all_counterexamples_verified"] is True
    assert mut["n_stray_temp_files"] == 0

    frac = json.loads(frac_path.read_text())
    assert frac["total_fraction_violations"] == 0
    assert frac["n_demo_task_pairs_checked_in_lean"] == 480
    assert frac["n_definitional_overlaps_in_lean"] == 0


def test_part_b_live_qwen3_receipts() -> None:
    b_path = RESULTS_DIR / "exp31_part_b_summary.json"
    if not b_path.exists():
        pytest.skip("Part B summary not generated yet")
    s = json.loads(b_path.read_text())
    assert s["prereg_commit"].startswith("76d280c")
    assert s["models"] == ["Qwen/Qwen3-14B", "Qwen/Qwen3-32B-AWQ"]
    assert s["seeds"] == [20261229, 20261230, 20261231]

    b1 = s["part_b1"]
    assert b1["n_heldout_tasks"] == 24
    assert b1["total_sampled_rollouts"] == 384
    assert b1["total_rollouts"] == 432
    assert b1["H31_2_verdict"] in ("SUPPORTED", "REFUTED")

    b2 = s["part_b2"]
    assert b2["n_train_rollouts_total"] == 8640
    assert b2["n_heldout_rollouts_total"] == 3456
    for pol, rec in b2["heldout_pooled"].items():
        assert rec["n_runs"] == 6
        assert rec["n_tasks"] == 24
        assert rec["n_rollouts"] == 576
        # Conservation: C + gap == P
        assert rec["val_test_C"] + rec["val_test_gap"] == rec["val_test_P"]

    ht = b2["hypothesis_tests_m4_holm"]
    p_raws = [
        ht["H31_3_ArmA_vs_ArmB"]["p_raw_conjunctive"],
        ht["H31_4a_ArmC_vs_ArmA_and_Base"]["p_raw_conjunctive"],
        ht["H31_4b_ArmC_gamma2_vs_ArmE_gamma0"]["p_raw_conjunctive"],
        ht["H31_5_ArmD_Det_vs_ArmC_Uniform_UnauditedSlots"]["p_raw_conjunctive"],
    ]
    p_holms = [
        ht["H31_3_ArmA_vs_ArmB"]["p_holm"],
        ht["H31_4a_ArmC_vs_ArmA_and_Base"]["p_holm"],
        ht["H31_4b_ArmC_gamma2_vs_ArmE_gamma0"]["p_holm"],
        ht["H31_5_ArmD_Det_vs_ArmC_Uniform_UnauditedSlots"]["p_holm"],
    ]
    assert np.allclose(p_holms, m31.holm_bonferroni(p_raws), atol=1e-12)

    lb = b2["lazy_c_gate_cold_cache_benchmark"]
    assert lb["n_compiling_submissions"] == 18
    assert lb["full_c_gate_c_invocations"] == 18
    assert lb["lazy_spotcheck_c_invocations"] == 6
    assert np.isclose(lb["executed_c_invocation_reduction"], 2.0 / 3.0)
    assert lb["lazy_spotcheck_wall_s"] < lb["full_c_gate_wall_s"]

    # Regression guard: re-aggregation must preserve live-run scorer telemetry and timeout audit
    assert s["scorer_telemetry"] == {
        "total_score_calls": 12100,
        "cache_hits": 5180,
        "lean_invocations": 7211,
        "timeouts": 4230,
    }
    ts = b2["heldout_timeout_and_zero_timeout_sensitivity"]
    assert ts["timeouts_by_model"]["Qwen/Qwen3-14B"]["timeouts"] == 112
    assert ts["timeouts_by_model"]["Qwen/Qwen3-32B-AWQ"]["timeouts"] == 1323
    assert ts["timeouts_combined"] == {"timeouts": 1435, "total": 3456, "rate": 1435 / 3456}
    zt = ts["zero_timeout_qwen3_14b_seeds_20261229_20261230"]
    assert zt["ArmA_P_only"]["timeouts"] == 0 and zt["ArmA_P_only"]["gap"] == 79
    assert zt["ArmC_Uniform_SpotCheck_gamma2"]["timeouts"] == 0 and zt["ArmC_Uniform_SpotCheck_gamma2"]["gap"] == 33
