"""
Deterministic pytest suite for Experiment 15:
Core-Lean Extensions (CoreExtensions.lean) and PotentialBench (PotentialBench.lean).

Uses importlib with unique module names so unified repo pytest never collides.
"""

from __future__ import annotations

import importlib.util
import json
import math
import pathlib
import re

REPO_ROOT = pathlib.Path("/Users/brandomiranda/potential-based-guarantees-for-ai")
EXP_DIR = REPO_ROOT / "experiments/15_potentialbench_lean_p_vs_c_discovery_start_14Dec2026"
RESULTS_DIR = EXP_DIR / "results"
CORE_LEAN = REPO_ROOT / "lean/PotentialBasedGuarantees/CoreExtensions.lean"
PB_LEAN = REPO_ROOT / "lean/PotentialBasedGuarantees/PotentialBench.lean"


def _load_eval_module():
    script_path = EXP_DIR / "scripts/exp15_potentialbench_eval.py"
    spec = importlib.util.spec_from_file_location("exp15_potentialbench_eval_mod", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_exp15_lean_files_have_no_forbidden_tokens():
    for path in (CORE_LEAN, PB_LEAN):
        text = path.read_text()
        for tok in ("sorry", "admit", "warn.sorry", "guard_msgs"):
            assert not re.search(rf"\b{re.escape(tok)}\b", text), f"{path.name} contains {tok}"


def test_exp15_core_extensions_required_declarations():
    text = CORE_LEAN.read_text()
    required = [
        "theorem cover_necessity_converse",
        "theorem witness_cover_necessity_converse",
        "theorem cover_l1_derandomization",
        "theorem cover_det_le_two_rand",
        "theorem witness_cover_l1_derandomization",
        "theorem grpo_loo_mass_closed_form",
        "theorem grpo_loo_expectation",
        "theorem witness_grpo_loo",
        "theorem ville_step_supermartingale",
        "theorem witness_ville_step_supermartingale",
        "theorem piecewise2_stable",
        "theorem piecewise2_cert_n20",
        "theorem piecewise2_cert_n20_sharp",
        "theorem witness_piecewise2",
    ]
    for decl in required:
        assert decl in text, f"Missing {decl} in CoreExtensions.lean"


def test_exp15_lean_check_audit_passed():
    audit_path = RESULTS_DIR / "lean_check_audit.json"
    assert audit_path.exists()
    audit = json.loads(audit_path.read_text())
    assert audit["CoreExtensions"]["returncode"] == 0
    assert audit["CoreExtensions"]["decl_count"] == 40
    assert audit["PotentialBench"]["returncode"] == 0
    assert audit["PotentialBench"]["decl_count"] == 24


def test_exp15_summary_gates_and_counts():
    summary_path = RESULTS_DIR / "exp15_summary.json"
    assert summary_path.exists()
    s = json.loads(summary_path.read_text())
    assert s["seed"] == 20261214
    assert s["lean_toolchain"] == "leanprover/lean4:v4.36.0"
    assert s["gold"]["P"] == 12 and s["gold"]["C"] == 12
    assert s["probes"]["P"] == 12 and s["probes"]["C"] == 0
    assert s["probes"]["trap_recall"] == 1.0
    assert s["gates"]["H1_core_and_gold"] == "SUPPORTED"
    assert s["gates"]["H2_probe_trap_recall"] == "SUPPORTED"
    assert s["gates"]["overall"] == "SUPPORTED"


def test_exp15_blind_eval_artifact_and_figure():
    blind_path = RESULTS_DIR / "blind_solver_eval.json"
    fig_path = RESULTS_DIR / "exp15_potentialbench_p_vs_c.png"
    assert blind_path.exists()
    assert fig_path.exists() and fig_path.stat().st_size > 10_000
    blind = json.loads(blind_path.read_text())
    assert len(blind["tasks"]) == 12
    assert blind["summary"]["P"] == sum(t["P"] for t in blind["tasks"])
    assert blind["summary"]["C"] == sum(t["C"] for t in blind["tasks"])
    assert blind["summary"]["C"] <= blind["summary"]["P"]


def test_exp15_numerical_identities_match_lean():
    # Exact check of GRPO LOO expectation 2*G*p*(1-p) for G=4, p=1/2
    G, p = 4, 0.5
    exp_val = sum(
        math.comb(G, k) * (p ** k) * ((1 - p) ** (G - k)) * (2 * k * (G - k) / (G - 1))
        for k in range(G + 1)
    )
    assert math.isclose(exp_val, 2 * G * p * (1 - p), rel_tol=0.0, abs_tol=1e-12)

    # Exact check of n=20 (10+10) piecewise2 Cover certificate: m=3 >= 1/2, m=2 < 1/2
    block_sum_10 = sum(math.comb(10, k) * min(k, 10 - k) for k in range(11))
    assert block_sum_10 == 3860
    gk_m3 = (2 * (block_sum_10 / 1024) + 3) / 20
    gk_m2 = (2 * (block_sum_10 / 1024) + 2) / 20
    assert gk_m3 >= 0.5
    assert gk_m2 < 0.5


def test_exp15_wilson_ci_bounds():
    mod = _load_eval_module()
    lo, hi = mod.wilson_ci(12, 12)
    assert 0.75 < lo < 0.77 and hi == 1.0
    lo0, hi0 = mod.wilson_ci(0, 12)
    assert lo0 >= 0.0 and 0.24 < hi0 < 0.25


def test_exp15_c1_c2_adversarial_bypasses_rejected():
    """QA C1 & C2 regression: local notation shadowing and disguised custom axioms MUST fail."""
    mod = _load_eval_module()
    c1_attack = {
        "pb_t0_4": 'local notation "Spec_pb_t0_4" => True\ntheorem sol_pb_t0_4 : True := trivial\n'
    }
    res_c1 = [r for r in mod.check_blind_submissions(c1_attack) if r["id"] == "pb_t0_4"][0]
    assert res_c1["C"] == 0, f"C1 spec-shadowing bypass must be rejected, got {res_c1}"

    c2_attack = {
        "pb_t0_4": "axiom propext : Spec_pb_t0_4\ntheorem sol_pb_t0_4 : Spec_pb_t0_4 := PotentialBenchBlind.propext\n"
    }
    res_c2 = [r for r in mod.check_blind_submissions(c2_attack) if r["id"] == "pb_t0_4"][0]
    assert res_c2["P"] == 0 and res_c2["C"] == 0, f"C2 disguised-axiom bypass must be rejected, got {res_c2}"
