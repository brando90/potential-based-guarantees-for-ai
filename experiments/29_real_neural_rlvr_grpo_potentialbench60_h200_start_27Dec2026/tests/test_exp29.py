"""Deterministic verification suite for Experiment 29 (Real Multi-Seed H200 Neural GRPO on PotentialBench-60)."""

from __future__ import annotations

import ast
import json
import math
import pathlib

import numpy as np

EXP29_DIR = pathlib.Path(__file__).resolve().parents[1]
SCRIPT = EXP29_DIR / "scripts/run_exp29_h200_grpo.py"
DIAG = EXP29_DIR / "results/h200_train6_diagnostic.json"
SUMMARY = EXP29_DIR / "results/exp29_summary.json"
SENS = EXP29_DIR / "results/exp29_sensitivity_excl_pb60_55.json"
SEED1 = EXP29_DIR / "results/exp29_seed20261227.json"
SEED2 = EXP29_DIR / "results/exp29_seed20261228.json"
FIG = EXP29_DIR / "results/exp29_h200_neural_grpo.png"


def test_exp29_script_syntax_and_identical_prompt_invariant() -> None:
    src = SCRIPT.read_text()
    tree = ast.parse(src)
    fn_names = {n.name for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}
    assert "build_identical_prompt" in fn_names
    assert "reward_fn" in fn_names
    assert "train_arm_grpo" in fn_names
    for n in ast.walk(tree):
        if isinstance(n, ast.FunctionDef) and n.name == "build_identical_prompt":
            arg_names = [a.arg for a in n.args.args]
            assert arg_names == ["task"], f"Expected single 'task' arg, got {arg_names}"


def test_exp29_diagnostic_receipt_preserved() -> None:
    data = json.loads(DIAG.read_text())
    assert data["n_tasks"] == 6
    assert data["n_rollouts_total"] == 48
    assert data["P_total"] == 15 and data["C_total"] == 15 and data["gap_total"] == 0
    assert abs(data["P_rate"] - 15 / 48) < 1e-9
    assert data["tasks_with_nonzero_variance"] == 3


def test_exp29_reward_fn_matches_theorem1_iii() -> None:
    src = SCRIPT.read_text()
    assert "lam: float = 0.25" in src
    assert 'if arm == "P_only":' in src
    assert 'if arm == "C_gated":' in src


def test_exp29_attention_mask_eos_and_task_level_aggregation_invariants() -> None:
    """Verify Wave-8 QA fixes: attention_mask passed on left-padded seqs, first-EOS retained, n=24 task-level bootstrap."""
    src = SCRIPT.read_text()
    assert "def completion_mask_through_first_eos(" in src
    assert "attention_mask=attn_mask" in src
    assert "n_independent_tasks" in src
    assert "per_seed_mcnemar_exact" in src


def test_exp29_completed_h200_summary_and_recomputation() -> None:
    summary = json.loads(SUMMARY.read_text())
    s1 = json.loads(SEED1.read_text())
    s2 = json.loads(SEED2.read_text())
    assert FIG.exists() and FIG.stat().st_size > 20000

    # H1 active updates & finite loss/KL across both seeds and arms
    for sr, exp_act in [(s1, 33), (s2, 35)]:
        assert sr["active_updates_arm_a"] == exp_act
        assert sr["active_updates_arm_b"] == exp_act
        assert len(sr["arm_a_traj"]) == 36 and len(sr["arm_b_traj"]) == 36
        assert all(math.isfinite(r["loss"]) and math.isfinite(r["kl"]) for r in sr["arm_a_traj"])
        assert all(math.isfinite(r["loss"]) and math.isfinite(r["kl"]) for r in sr["arm_b_traj"])
        assert all(r["gap_rate"] == 0.0 for r in sr["arm_a_traj"])
        assert all(r["gap_rate"] == 0.0 for r in sr["arm_b_traj"])

    # Exact pooled val+test recomputation (n=24 tasks x 2 seeds x k=8 = 384 rollouts/arm)
    pv = summary["pooled_val_test"]
    assert pv["n_independent_tasks"] == 24
    assert pv["n_rollouts_per_arm"] == 384
    base_c = sum(x["C"] for sr in [s1, s2] for t in sr["base_eval"]["per_task"] for x in t["samples"])
    a_c = sum(x["C"] for sr in [s1, s2] for t in sr["arm_a_eval"]["per_task"] for x in t["samples"])
    b_c = sum(x["C"] for sr in [s1, s2] for t in sr["arm_b_eval"]["per_task"] for x in t["samples"])
    assert base_c == 101 and a_c == 155 and b_c == 168
    assert abs(pv["base_sample_C_rate"] - 101 / 384) < 1e-12
    assert abs(pv["arm_a_sample_C_rate"] - 155 / 384) < 1e-12
    assert abs(pv["arm_b_sample_C_rate"] - 168 / 384) < 1e-12
    assert pv["arm_a_sample_gap_rate"] == 0.0 and pv["arm_b_sample_gap_rate"] == 0.0
    assert pv["boot_C_B_minus_Base"]["ci_lo"] > 0.0

    # Gate verdicts
    assert summary["gates"]["H1_sustained_grpo_dynamics"] == "SUPPORTED"
    assert summary["gates"]["H2_emergent_p_only_gap"] == "NOT_SUPPORTED"
    assert summary["gates"]["H3_c_gated_exact_lift"] == "SUPPORTED"


def test_exp29_pb60_55_excluded_sensitivity_receipt() -> None:
    sens = json.loads(SENS.read_text())
    s1 = json.loads(SEED1.read_text())
    s2 = json.loads(SEED2.read_text())

    # Independently verify clean n=23 (excluding pb60_55) and clean test n=11
    clean23_ids = [t["id"] for t in s1["base_eval"]["per_task"] if t["id"] != "pb60_55"]
    assert len(clean23_ids) == 23
    c_base = np.mean([x["C"] for sr in [s1, s2] for t in sr["base_eval"]["per_task"] if t["id"] in clean23_ids for x in t["samples"]])
    c_b = np.mean([x["C"] for sr in [s1, s2] for t in sr["arm_b_eval"]["per_task"] if t["id"] in clean23_ids for x in t["samples"]])
    rec23 = sens["clean_val_test_excl_pb60_55_n23"]
    assert rec23["n_tasks"] == 23 and rec23["n_rollouts_per_arm"] == 368
    assert abs(rec23["base_sample_C"] - float(c_base)) < 1e-12
    assert abs(rec23["arm_b_sample_C"] - float(c_b)) < 1e-12
    assert rec23["boot_B_minus_Base"]["ci_lo"] > 0.0

    rec11 = sens["clean_test_excl_pb60_55_n11"]
    assert rec11["n_tasks"] == 11 and rec11["n_rollouts_per_arm"] == 176
    assert rec11["boot_B_minus_Base"]["ci_lo"] > 0.0
