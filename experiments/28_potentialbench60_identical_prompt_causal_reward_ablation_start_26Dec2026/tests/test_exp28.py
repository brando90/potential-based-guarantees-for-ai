"""Verification tests for Experiment 28 (M1/M2/M3 closures on PotentialBench-60)."""

from __future__ import annotations

import json
import pathlib

EXP28_DIR = pathlib.Path(__file__).resolve().parents[1]
RESULTS_DIR = EXP28_DIR / "results"


def test_required_artifacts_exist() -> None:
    for fname in [
        "exp28_part_a_timeout_audit.json",
        "exp28_part_b_causal_ablation.json",
        "exp28_part_c_probe_strict_weakening.json",
        "exp28_summary.json",
        "exp28_causal_reward_ablation.png",
    ]:
        p = RESULTS_DIR / fname
        assert p.exists() and p.stat().st_size > 0, f"Missing or empty artifact: {p}"
    assert (EXP28_DIR / "results.md").exists()
    assert (EXP28_DIR / "PROTOCOL.md").exists()


def test_part_a_timeout_audit() -> None:
    data = json.loads((RESULTS_DIR / "exp28_part_a_timeout_audit.json").read_text())
    assert data["timeout_s"] == 120
    by_split = data["exp28_120s_by_split"]
    assert by_split["train"]["n"] == 36
    assert by_split["val"]["n"] == 12
    assert by_split["test"]["n"] == 12
    assert by_split["val_test"]["n"] == 24
    assert by_split["all"]["n"] == 60
    assert by_split["all"]["timeouts"] == 0
    assert len(data["by_id"]) == 60
    for tid, row in data["by_id"].items():
        assert row["C"] <= row["P"], f"C > P on {tid}"
        assert row["timed_out"] is False, f"Unexpected timeout on {tid}"


def test_part_b_causal_ablation_integrity_and_gates() -> None:
    data = json.loads((RESULTS_DIR / "exp28_part_b_causal_ablation.json").read_text())
    proto = data["protocol"]
    assert proto["identical_prompt_and_pool"] is True
    assert proto["lambda"] == 0.25
    assert "NOT LLM backbone weight training" in proto["grpo_method_disclosure"]

    integ = data["pool_integrity"]
    assert integ["n_tasks"] == 60
    assert integ["min_K_per_task"] >= 4
    assert integ["timeouts"] == 0
    assert integ["weakening_false_accepts"] == 0
    assert integ["weakening_compile_fails"] == 0
    assert integ["gold_or_verbose_fails"] == 0
    assert integ["failed_baseline_unexpected_pass"] == 0

    for mode in ("exact_argmax", "softmax_grpo_step30"):
        by_split = data[mode]["by_split"]
        for sp in ("val_test", "all"):
            s = by_split[sp]
            assert s["arm_a"]["gap"] > s["arm_b"]["gap"], f"{mode}/{sp}: Arm A gap not > Arm B"
            assert s["arm_b"]["C"] > s["arm_a"]["C"], f"{mode}/{sp}: Arm B C not > Arm A"
            assert s["arm_b"]["gap"] == 0, f"{mode}/{sp}: Arm B gap != 0"
            assert s["mcnemar_gap_arma_vs_armb_p"] < 0.01, f"{mode}/{sp}: Gap p >= 0.01"
            assert s["mcnemar_C_armb_vs_arma_p"] < 0.01, f"{mode}/{sp}: C p >= 0.01"

    traj_a = data["softmax_grpo_step30"]["arm_a"]["trajectory"]
    traj_b = data["softmax_grpo_step30"]["arm_b"]["trajectory"]
    assert len(traj_a) == 31 and len(traj_b) == 31


def test_part_c_probe_strict_weakening_audit() -> None:
    data = json.loads(
        (RESULTS_DIR / "exp28_part_c_probe_strict_weakening.json").read_text()
    )
    assert data["lean_toolchain"] == "leanprover/lean4:v4.36.0"
    assert data["potentialbench60_modified"] is False
    assert data["all_60_machine_checked_ok"] is True
    assert data["standard_axioms_only"] is True
    assert data["n_tasks"] == 60
    assert (
        data["strictly_weaker_lean_proved_count"]
        + data["altered_non_implied_count"]
        == 60
    )
    assert data["pb60_54_classification"] == "altered_non_implied"
    assert "pb60_54" in data["altered_non_implied_ids"]
    assert len(data["by_id"]) == 60


def test_summary_gates() -> None:
    summary = json.loads((RESULTS_DIR / "exp28_summary.json").read_text())
    gates = summary["gates"]
    assert gates["H1_m1_m3_audit_completeness"] == "SUPPORTED"
    assert gates["H2_causal_p_only_gap_divergence"] == "SUPPORTED"
    assert gates["H3_causal_c_gated_superiority_zero_gap"] == "SUPPORTED"
