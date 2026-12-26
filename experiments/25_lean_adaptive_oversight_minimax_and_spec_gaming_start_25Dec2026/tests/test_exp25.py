"""Deterministic verification test suite for Experiment 25:
Core-Lean Formalization of Adaptive Oversight Minimax Separation &
Specification-Gaming Collapse.
"""
from __future__ import annotations

import json
import math
import re
from fractions import Fraction
from pathlib import Path

import pytest

EXP_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = EXP_DIR.parents[1]
LEAN_SRC = REPO_ROOT / "lean" / "PotentialBasedGuarantees" / "AdaptiveOversightMinimax.lean"
AUDIT_COPY = EXP_DIR / "lean" / "audit_copies" / "AdaptiveOversightMinimax.lean"
RESULTS_DIR = EXP_DIR / "results"

CORE_AXIOMS = {"propext", "Classical.choice", "Quot.sound"}


def test_lean_source_hygiene_and_sync() -> None:
    """Zero sorry/admit/native_decide/unnamed example; audit copy is byte-identical; no stray files."""
    assert LEAN_SRC.exists(), f"Missing Lean source: {LEAN_SRC}"
    assert AUDIT_COPY.exists(), f"Missing audit copy: {AUDIT_COPY}"
    assert LEAN_SRC.read_bytes() == AUDIT_COPY.read_bytes(), "Audit copy diverged from Lean source"

    text = LEAN_SRC.read_text()
    assert not re.search(r"\bsorry\b|\badmit\b|sorryAx|native_decide|warn\.sorry|guard_msgs", text)
    assert not re.search(r"(?m)^\s*(@\[[^\]]*\]\s*)*example\b", text)

    leftovers = list((REPO_ROOT / "lean" / "PotentialBasedGuarantees").glob(".proofcheck_*.lean"))
    leftovers += list((EXP_DIR / "lean").rglob(".proofcheck_*.lean"))
    leftovers += list((EXP_DIR / "lean").rglob(".mutant_*.lean"))
    leftovers += list((EXP_DIR / "lean").rglob(".audit_axioms_*.lean"))
    assert leftovers == [], f"Found temporary Lean files: {leftovers}"


def test_lean_check_audit_receipt() -> None:
    """Kernel Lean.collectAxioms audit passed with all target theorems and standard axioms only."""
    audit_path = RESULTS_DIR / "lean_check_audit.json"
    assert audit_path.exists()
    data = json.loads(audit_path.read_text())
    assert data["outcome"] == "passed"
    assert data["exit_code"] == 0
    assert data["byte_identical"] is True
    assert data["toolchain_pin"] == "leanprover/lean4:v4.36.0"
    assert data["decl_count"] >= 40
    assert data["problems"] == []

    ns = "PotentialBasedGuarantees.AdaptiveOversightMinimax"
    required_decls = [
        f"{ns}.kSubsets_length",
        f"{ns}.disjointCount_kSubset",
        f"{ns}.det_audit_collapse",
        f"{ns}.uniform_equalizer_exact",
        f"{ns}.choose_mul_choose_symm",
        f"{ns}.avg_miss_eq_pStar",
        f"{ns}.minimax_converse_lower_bound",
        f"{ns}.pStar_lt_one",
        f"{ns}.uniformEscapeProb_eq",
        f"{ns}.multi_round_adaptive_escape_bound",
        f"{ns}.det_adaptive_escape_collapse",
        f"{ns}.partial_feedback_cover_composition",
        f"{ns}.p_only_reward_gaming_collapse",
        f"{ns}.c_gate_zero_gap_guarantee",
        f"{ns}.witness_minimax_n5_b2_q2",
        f"{ns}.witness_spec_gaming_vs_c_gate",
    ]
    for decl in required_decls:
        assert decl in data["axioms"], f"Missing audited declaration: {decl}"
        assert set(data["axioms"][decl]).issubset(CORE_AXIOMS), (
            f"Non-core axiom in {decl}: {data['axioms'][decl]}"
        )


def test_mutation_audit_receipt() -> None:
    """20/20 (100%) counterexample-certified semantically false mutants killed with 0 survivors."""
    mut_path = RESULTS_DIR / "mutation_audit.json"
    assert mut_path.exists()
    data = json.loads(mut_path.read_text())
    assert data["total_mutants"] >= 20
    assert data["killed"] == data["total_mutants"]
    assert data["survivors"] == 0
    assert data["kill_rate"] == pytest.approx(1.0)
    assert data["all_semantically_false_counterexample_backed"] is True
    for pillar in ["Pillar1", "Pillar2", "Pillar3", "Pillar4"]:
        assert data["per_pillar"][pillar]["total"] == 5
        assert data["per_pillar"][pillar]["killed"] == 5
    for row in data["mutants"]:
        assert row["killed"] is True
        assert isinstance(row.get("counterexample"), str) and len(row["counterexample"]) > 0
        assert row.get("counterexample_verified") is True


def test_mutation_counterexamples_semantically_false() -> None:
    """Programmatically verify exact finite counterexamples for all 20/20 mutants."""
    import sys
    sys.path.insert(0, str(EXP_DIR / "scripts"))
    import exp25_verify_and_mutate as mod

    checks = mod.verify_all_counterexamples()
    assert len(checks) == 20
    assert all(checks.values())


def test_exact_fraction_crosscheck_and_plot() -> None:
    """190-grid + 1,000-distribution exact-Fraction cross-check has 0 violations and plot exists."""
    summary_path = RESULTS_DIR / "exp25_summary.json"
    plot_path = RESULTS_DIR / "exp25_minimax_separation.png"
    assert summary_path.exists()
    assert plot_path.exists() and plot_path.stat().st_size > 10_000

    data = json.loads(summary_path.read_text())
    assert data["seed"] == 20261225
    assert data["grid_cases"] == 190
    assert data["total_random_distributions"] == 1000
    assert data["total_violations"] == 0
    assert data["equalizer_violations"] == 0
    assert data["det_collapse_violations"] == 0
    assert data["avg_identity_violations"] == 0
    assert data["minimax_converse_violations"] == 0
    assert data["escape_bound_violations"] == 0


def test_witness_minimax_n5_b2_q2_exact_replay() -> None:
    """Exact Fraction replay matches Lean witness_minimax_n5_b2_q2."""
    import sys
    sys.path.insert(0, str(EXP_DIR / "scripts"))
    import exp25_verify_and_mutate as mod

    assert math.comb(5, 2) == 10
    assert math.comb(3, 2) == 3
    ps = mod.p_star(5, 2, 2)
    assert ps == Fraction(3, 10)
    assert ps ** 3 == Fraction(27, 1000)
    for d in mod.k_subsets(5, 2):
        assert mod.uniform_miss_prob(5, 2, d) == ps


def test_spec_gaming_vs_c_gate_witness_replay() -> None:
    """Exact Fraction replay matches Lean witness_spec_gaming_vs_c_gate."""
    pool = [0, 1, 2]
    P = {0: 0, 1: 1, 2: 1}
    C = {0: 0, 1: 0, 2: 1}
    length = {0: 0, 1: 2, 2: 10}
    lam = Fraction(1, 20)

    r_p = {x: Fraction(P[x]) - lam * length[x] for x in pool}
    r_c = {x: Fraction(C[x]) - lam * length[x] for x in pool}

    p_max = max(pool, key=lambda x: r_p[x])
    c_max = max(pool, key=lambda x: r_c[x])
    assert p_max == 1
    assert P[p_max] - C[p_max] == 1
    assert c_max == 2
    assert r_c[c_max] > 0
    assert P[c_max] - C[c_max] == 0
