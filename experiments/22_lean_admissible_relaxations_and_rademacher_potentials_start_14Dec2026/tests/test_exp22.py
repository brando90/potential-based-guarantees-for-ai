"""Deterministic verification test suite for Experiment 22:
Core-Lean Formalization of Admissible Relaxations, Minimax Optimality,
and Sequential Rademacher Potentials.
"""
from __future__ import annotations

import json
import re
from fractions import Fraction
from pathlib import Path

import pytest

EXP_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = EXP_DIR.parents[1]
LEAN_SRC = REPO_ROOT / "lean" / "PotentialBasedGuarantees" / "AdmissibleRelaxations.lean"
AUDIT_COPY = EXP_DIR / "lean" / "audit_copies" / "AdmissibleRelaxations.lean"
RESULTS_DIR = EXP_DIR / "results"

CORE_AXIOMS = {"propext", "Classical.choice", "Quot.sound"}


def test_lean_source_hygiene_and_sync() -> None:
    """Zero sorry/admit/native_decide/unnamed example; audit copy is byte-identical."""
    assert LEAN_SRC.exists(), f"Missing Lean source: {LEAN_SRC}"
    assert AUDIT_COPY.exists(), f"Missing audit copy: {AUDIT_COPY}"
    assert LEAN_SRC.read_bytes() == AUDIT_COPY.read_bytes(), "Audit copy diverged from Lean source"

    text = LEAN_SRC.read_text()
    assert not re.search(r"\bsorry\b|\badmit\b|sorryAx|native_decide|warn\.sorry|guard_msgs", text)
    assert not re.search(r"(?m)^\s*(@\[[^\]]*\]\s*)*example\b", text)

    # Confirm no leftover temporary .proofcheck_*.lean files exist
    leftovers = list((REPO_ROOT / "lean" / "PotentialBasedGuarantees").glob(".proofcheck_*.lean"))
    leftovers += list((EXP_DIR / "lean").rglob(".proofcheck_*.lean"))
    assert leftovers == [], f"Found temporary proofcheck files: {leftovers}"


def test_lean_check_audit_receipt() -> None:
    """lean_check.py passed with >= 24 declarations and standard axioms only."""
    audit_path = RESULTS_DIR / "lean_check_audit.json"
    assert audit_path.exists()
    data = json.loads(audit_path.read_text())
    assert data["outcome"] == "passed"
    assert data["exit_code"] == 0
    assert data["byte_identical"] is True
    assert data["toolchain_pin"] == "leanprover/lean4:v4.36.0"
    assert data["decl_count"] >= 24
    assert data["problems"] == []

    required_decls = [
        "PotentialBasedGuarantees.AdmissibleRelaxations.admissible_certifies_bound",
        "PotentialBasedGuarantees.AdmissibleRelaxations.minimaxVal_admissible",
        "PotentialBasedGuarantees.AdmissibleRelaxations.minimaxVal_le_of_admissible",
        "PotentialBasedGuarantees.AdmissibleRelaxations.minimaxVal_le_any_strategy",
        "PotentialBasedGuarantees.AdmissibleRelaxations.seqRadRel_terminal",
        "PotentialBasedGuarantees.AdmissibleRelaxations.seqRadRel_admissible",
        "PotentialBasedGuarantees.AdmissibleRelaxations.minimaxVal_le_seqRadRel",
        "PotentialBasedGuarantees.AdmissibleRelaxations.seqRadRel_le_seqRadUpperRel",
        "PotentialBasedGuarantees.AdmissibleRelaxations.potential_telescoping_bound",
        "PotentialBasedGuarantees.AdmissibleRelaxations.two_expert_regret_cert",
        "PotentialBasedGuarantees.AdmissibleRelaxations.witness_admissible_constant_relaxation",
        "PotentialBasedGuarantees.AdmissibleRelaxations.witness_minimax_optimality",
        "PotentialBasedGuarantees.AdmissibleRelaxations.witness_seqRadRel_admissible",
        "PotentialBasedGuarantees.AdmissibleRelaxations.witness_telescoping_and_two_expert",
    ]
    for decl in required_decls:
        assert decl in data["axioms"], f"Missing audited declaration: {decl}"
        assert set(data["axioms"][decl]).issubset(CORE_AXIOMS), (
            f"Non-core axiom in {decl}: {data['axioms'][decl]}"
        )


def test_mutation_audit_receipt() -> None:
    """20/20 (100%) semantically false, counterexample-backed mutants killed with 0 survivors."""
    mut_path = RESULTS_DIR / "mutation_audit.json"
    assert mut_path.exists()
    data = json.loads(mut_path.read_text())
    assert data["total_mutants"] == 20
    assert data["killed"] == 20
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
    import exp22_verify_and_mutate as mod

    checks = mod.verify_all_counterexamples()
    assert len(checks) == 20
    assert all(checks.values())


def test_python_tree_crosscheck_receipt_and_plot() -> None:
    """1,000-tree exact-Fraction check has 0 violations and plot artifact exists."""
    summary_path = RESULTS_DIR / "exp22_summary.json"
    plot_path = RESULTS_DIR / "exp22_relaxation_tightness.png"
    assert summary_path.exists()
    assert plot_path.exists() and plot_path.stat().st_size > 10_000

    data = json.loads(summary_path.read_text())
    assert data["seed"] == 20261214
    assert data["total_trees"] == 1000
    assert data["horizons"] == [2, 3, 4, 5, 6]
    assert data["total_violations"] == 0
    assert data["minimax_le_seqrad_violations"] == 0
    assert data["seqrad_le_upper_violations"] == 0
    assert data["regret_bound_violations"] == 0
    assert data["mid_node_violations"] == 0


def test_exact_two_constant_experts_n4_matches_lean_witness() -> None:
    """Exact Fraction replay of [constFalse, constTrue] at n=4 matches Lean witness 3/4."""
    import sys
    sys.path.insert(0, str(EXP_DIR / "scripts"))
    import exp22_verify_and_mutate as mod

    experts = [[0, 0, 0, 0], [1, 1, 1, 1]]
    mm_table = mod.exact_minimax_table(experts, 4)
    sr0 = mod.seq_rad_rel(experts, 4, ())
    assert sr0 == Fraction(3, 4)
    assert mm_table[()] == Fraction(3, 4)
    assert mm_table[()] <= sr0


def test_exact_admissible_relaxation_replay_all_sequences() -> None:
    """For 3 experts on n=4, induced strategy satisfies regret <= seqRadRel on all 16 sequences."""
    import sys
    sys.path.insert(0, str(EXP_DIR / "scripts"))
    import exp22_verify_and_mutate as mod

    experts = [
        [0, 0, 0, 0],
        [1, 1, 1, 1],
        [0, 1, 0, 1],
    ]
    n = 4
    sr_table = {}
    for length in range(n + 1):
        for mask in range(1 << length):
            h = tuple((mask >> (length - 1 - i)) & 1 for i in range(length)) if length > 0 else ()
            sr_table[h] = mod.seq_rad_rel(experts, n, h)

    for mask in range(1 << n):
        seq = tuple((mask >> (n - 1 - i)) & 1 for i in range(n))
        cum = Fraction(0)
        for t in range(n):
            h = seq[:t]
            q = mod.opt_q(sr_table[h + (0,)], sr_table[h + (1,)])
            assert Fraction(0) <= q <= Fraction(1)
            cum += mod.bin_loss(q, seq[t])
        best_exp = Fraction(min(mod.expert_losses_on_seq(experts, seq)))
        assert cum - best_exp <= sr_table[()]
