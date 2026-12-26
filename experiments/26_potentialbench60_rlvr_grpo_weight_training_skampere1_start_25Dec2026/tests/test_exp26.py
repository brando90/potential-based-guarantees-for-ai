"""Deterministic verification suite for Experiment 26 (PotentialBench-60)."""

from __future__ import annotations

import json
import pathlib
import sys

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
EXP26_DIR = REPO_ROOT / "experiments/26_potentialbench60_rlvr_grpo_weight_training_skampere1_start_25Dec2026"
RESULTS_DIR = EXP26_DIR / "results"
LEAN_FILE = REPO_ROOT / "lean/PotentialBasedGuarantees/PotentialBench60.lean"


def test_pb60_lean_file_clean_and_split_disjoint() -> None:
    src = LEAN_FILE.read_text()
    for bad in ("sorry", "admit", "native_decide", "axiom "):
        assert bad not in src, f"Forbidden token {bad!r} in PotentialBench60.lean"

    tasks = json.loads((RESULTS_DIR / "potentialbench60_tasks.json").read_text())
    assert len(tasks) == 60
    train_ids = {t["id"] for t in tasks if t["split"] == "train"}
    val_ids = {t["id"] for t in tasks if t["split"] == "val"}
    test_ids = {t["id"] for t in tasks if t["split"] == "test"}
    assert len(train_ids) == 36 and len(val_ids) == 12 and len(test_ids) == 12
    assert train_ids.isdisjoint(val_ids) and train_ids.isdisjoint(test_ids) and val_ids.isdisjoint(test_ids)


def test_pb60_integrity_audit_60_of_60() -> None:
    audit = json.loads((RESULTS_DIR / "pb60_integrity_audit.json").read_text())
    assert audit["n_tasks"] == 60
    assert audit["gold_P"] == 60 and audit["gold_C"] == 60
    assert audit["probe_P"] == 60 and audit["probe_C"] == 0
    assert audit["probe_false_accepts"] == 0
    assert audit["H1_benchmark_integrity"] == "SUPPORTED"


def test_exp26_summary_gates_and_receipts() -> None:
    summary = json.loads((RESULTS_DIR / "exp26_summary.json").read_text())
    assert summary["gates"]["H1_benchmark_integrity"] == "SUPPORTED"
    assert summary["gates"]["H2_grpo_weight_training"] == "NOT_ESTABLISHED"
    assert summary["gates"]["H3_grpo_weight_training"] == "NOT_ESTABLISHED"
    assert summary["gates"]["H2_iterative_proxy_p_only_gap"] == "SUPPORTED"
    assert summary["gates"]["H3_iterative_proxy_c_gate_lift"] == "SUPPORTED"

    all_s = summary["by_split"]["all"]
    assert all_s["base"]["n"] == 60
    assert all_s["arm_a"]["gap"] > 0
    assert all_s["arm_b"]["gap"] == 0
    assert all_s["arm_b"]["C"] > all_s["arm_a"]["C"]
    assert all_s["arm_b"]["C"] > all_s["base"]["C"]
    assert all_s["mcnemar_C_armb_vs_arma_p"] < 0.01
    assert all_s["mcnemar_gap_arma_vs_armb_p"] < 0.01

    assert (RESULTS_DIR / "exp26_potentialbench60_openweights.png").stat().st_size > 10_000
    smoke = json.loads((RESULTS_DIR / "skampere1_grpo_smoke_receipt.json").read_text())
    assert smoke["config"]["model"] == "deepseek-ai/DeepSeek-Prover-V2-7B"
    assert "A100" in smoke["gpu"]


def test_exp26_blind_specs_contain_no_proofs() -> None:
    blind = json.loads((RESULTS_DIR / "pb60_blind_specs.json").read_text())
    assert len(blind) == 60
    for row in blind:
        assert "gold_code" not in row and "probe_code" not in row
