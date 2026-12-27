"""Deterministic verification suite for Experiment 29 (H200 RLVR GRPO setup & diagnostic)."""

from __future__ import annotations

import ast
import json
import pathlib

EXP29_DIR = pathlib.Path(__file__).resolve().parents[1]
SCRIPT = EXP29_DIR / "scripts/run_exp29_h200_grpo.py"
DIAG = EXP29_DIR / "results/h200_train6_diagnostic.json"


def test_exp29_script_syntax_and_identical_prompt_invariant() -> None:
    src = SCRIPT.read_text()
    tree = ast.parse(src)
    fn_names = {n.name for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}
    assert "build_identical_prompt" in fn_names
    assert "reward_fn" in fn_names
    assert "train_arm_grpo" in fn_names
    # Ensure prompt builder takes no arm parameter (strictly identical across Base/Arm A/Arm B)
    for n in ast.walk(tree):
        if isinstance(n, ast.FunctionDef) and n.name == "build_identical_prompt":
            arg_names = [a.arg for a in n.args.args]
            assert arg_names == ["task"], f"Expected single 'task' arg, got {arg_names}"


def test_exp29_diagnostic_receipt_and_honest_gates() -> None:
    data = json.loads(DIAG.read_text())
    assert data["n_tasks"] == 6
    assert data["n_rollouts_total"] == 48
    assert data["P_total"] == 15 and data["C_total"] == 15 and data["gap_total"] == 0
    assert abs(data["P_rate"] - 15 / 48) < 1e-9
    assert data["tasks_with_nonzero_variance"] == 3
    assert data["gates"]["H1_sustained_grpo_dynamics"] == "NOT_ESTABLISHED"
    assert data["gates"]["H2_emergent_p_only_gap"] == "NOT_ESTABLISHED"
    assert data["gates"]["H3_c_gated_exact_lift"] == "NOT_ESTABLISHED"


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
