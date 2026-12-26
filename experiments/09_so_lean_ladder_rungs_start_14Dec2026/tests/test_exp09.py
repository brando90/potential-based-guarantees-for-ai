"""Deterministic verification tests for Experiment 09 (OversightLadder Lean 4.36.0)."""
from __future__ import annotations

import json
import math
import random
import re
from fractions import Fraction
from pathlib import Path

EXP_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = Path(__file__).resolve().parents[3]
LEAN_FILE = REPO_ROOT / "lean" / "PotentialBasedGuarantees" / "OversightLadder.lean"
LOGS_DIR = EXP_DIR / "logs"

CORE_AXIOMS = {"propext", "Classical.choice", "Quot.sound"}


def test_lean_source_hygiene() -> None:
    src = LEAN_FILE.read_text()
    assert "import Mathlib" not in src, "OversightLadder.lean must have zero Mathlib imports"
    assert not re.search(r"\bsorry\b|\badmit\b|native_decide|warn\.sorry|guard_msgs|sorryAx", src)
    assert not re.search(r"(?m)^\s*(@\[[^\]]*\]\s*)*example\b", src)
    for struct_name in (
        "structure Rung0_Ideal",
        "structure Rung1_OneSided",
        "structure Rung2_TwoSided",
        "structure Rung4_Correlated",
        "structure Rung7_MinimaxAdversary",
        "structure CoverStructure",
    ):
        assert struct_name in src
    for spec_name in (
        "theorem rung1_specializes_to_rung0",
        "theorem rung2_specializes_to_rung1",
        "theorem rung4_specializes_to_independent",
    ):
        assert spec_name in src


def test_lake_build_log_clean() -> None:
    log = (LOGS_DIR / "lake_build.txt").read_text()
    assert "Build completed successfully" in log
    assert "Built PotentialBasedGuarantees.OversightLadder" in log
    assert "error:" not in log


def test_lean_check_audit_passed() -> None:
    report = json.loads((LOGS_DIR / "lean_check.txt").read_text())
    assert report["outcome"] == "passed"
    assert report["problems"] == []
    assert report["toolchain_pin"] == "leanprover/lean4:v4.36.0"
    assert len(report["declarations"]) == 28
    assert len(report["axioms"]) == 28
    for decl, axioms in report["axioms"].items():
        extra = set(axioms) - CORE_AXIOMS
        assert not extra, f"{decl} uses non-core axioms: {extra}"


def test_mutation_suite_zero_survivors() -> None:
    summary = json.loads((LOGS_DIR / "mutations.json").read_text())
    assert summary["total_mutants"] == 30
    assert summary["survived"] == 0
    assert summary["killed"] == 30
    assert summary["kill_rate_pct"] == 100.0
    assert summary["all_semantically_false_counterexample_backed"] is True
    rungs = {}
    for row in summary["results"]:
        assert row["status"] == "KILLED"
        assert isinstance(row.get("counterexample"), str) and len(row["counterexample"]) > 0
        assert row.get("counterexample_verified") is True
        rungs[row["rung"]] = rungs.get(row["rung"], 0) + 1
    for r in ("Rung0", "Rung1", "Rung2", "Rung4", "Rung7", "Cover"):
        assert rungs[r] == 5


def test_mutation_counterexamples_semantically_false() -> None:
    import sys
    sys.path.insert(0, str(EXP_DIR / "scripts"))
    import run_mutations as mod

    checks = mod.verify_all_counterexamples()
    assert len(checks) == 30
    assert all(checks.values())


def test_exact_rational_numerical_crosschecks() -> None:
    rng = random.Random(20261214)

    # Rung 0 & Rung 1 exact miss bounds
    for _ in range(50):
        N = rng.randint(5, 200)
        B = rng.randint(1, N)
        D = rng.randint(2, 50)
        s = rng.randint(1, D)
        m = math.ceil((D * N) / (s * B))
        t = rng.randint(1, 5)
        miss1 = (Fraction(1) - Fraction(s, D) * Fraction(B, N)) ** (t * m)
        assert miss1 <= Fraction(1, 2 ** t)

    # Rung 2 Chebyshev ceiling and gap monotonicity
    for _ in range(50):
        N = rng.randint(5, 50)
        B = rng.randint(1, N)
        D = rng.randint(10, 100)
        alpha = rng.randint(0, D - 2)
        s1 = rng.randint(alpha + 1, D - 1)
        s2 = rng.randint(s1, D)
        q = rng.randint(1, 40)
        denom = D * N
        gap1 = B * (s1 - alpha)
        gap2 = B * (s2 - alpha)
        c1 = Fraction(denom * denom, q * gap1 * gap1)
        c2 = Fraction(denom * denom, q * gap2 * gap2)
        assert c2 <= c1

    # Rung 4 variance factor floor and K_eff ceiling
    for _ in range(50):
        K = rng.randint(1, 50)
        rho = Fraction(rng.randint(1, 100), 100)
        deff = 1 + (K - 1) * rho
        var_factor = deff / K
        k_eff = Fraction(K) / deff
        assert var_factor >= rho
        assert k_eff <= Fraction(1) / rho
        assert k_eff <= K

    # Rung 7 falling-factorial equalizer symmetry and without-replacement <= iid
    def falling_fact(n: int, k: int) -> int:
        res = 1
        for i in range(k):
            res *= (n - i)
        return res

    for _ in range(50):
        N = rng.randint(4, 30)
        B = rng.randint(1, N - 1)
        q = rng.randint(1, N - B)
        assert falling_fact(N - B, q) * falling_fact(N, B) == falling_fact(N - q, B) * falling_fact(N, q)
        assert falling_fact(N - B, q) * (N ** q) <= ((N - B) ** q) * falling_fact(N, q)
