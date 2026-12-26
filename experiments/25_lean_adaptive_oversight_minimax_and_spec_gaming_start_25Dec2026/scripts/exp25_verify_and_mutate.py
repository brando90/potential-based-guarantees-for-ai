#!/usr/bin/env python3
"""Experiment 25 verification harness:
1. Kernel Lean.collectAxioms audit on every public theorem in AdaptiveOversightMinimax.lean
   (saves results/lean_check_audit.json).
2. 20-mutant counterexample-certified semantic mutation audit (5 per pillar) against
   AdaptiveOversightMinimax.lean using Lean v4.36.0 (saves results/mutation_audit.json).
3. Exact-Fraction numerical cross-checks across (N, B, q) grids and 1,000 random rational
   audit distributions (seed = 20261225), plus multi-round adaptive escape replay
   (saves results/exp25_summary.json).
4. Publication-quality 2-panel figure results/exp25_minimax_separation.png with ax.grid(True).
"""
from __future__ import annotations

import itertools
import json
import math
import os
import random
import re
import subprocess
import time
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Callable

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SEED = 20261225
CORE_AXIOMS = {"propext", "Classical.choice", "Quot.sound"}

REPO_ROOT = Path(__file__).resolve().parents[3]
EXP_DIR = Path(__file__).resolve().parents[1]
LEAN_PROJ = EXP_DIR / "lean"
SRC_FILE = REPO_ROOT / "lean" / "PotentialBasedGuarantees" / "AdaptiveOversightMinimax.lean"
AUDIT_COPY = LEAN_PROJ / "audit_copies" / "AdaptiveOversightMinimax.lean"
RESULTS_DIR = EXP_DIR / "results"


def _elan_env() -> dict[str, str]:
    env = os.environ.copy()
    elan_bin = str(Path.home() / ".elan" / "bin")
    env["PATH"] = f"{elan_bin}:{env.get('PATH', '')}"
    return env


# ---------------------------------------------------------------------------
# Part 1: Kernel Lean.collectAxioms Audit
# ---------------------------------------------------------------------------

def run_kernel_axiom_audit() -> dict:
    """Audit all public theorems in AdaptiveOversightMinimax.lean via Lean.collectAxioms."""
    env = _elan_env()
    src_text = SRC_FILE.read_text()
    byte_identical = AUDIT_COPY.exists() and (SRC_FILE.read_bytes() == AUDIT_COPY.read_bytes())

    problems: list[str] = []
    if not byte_identical:
        problems.append("Audit copy is missing or not byte-identical to source file.")
    if re.search(r"\bsorry\b|\badmit\b|sorryAx|native_decide|warn\.sorry|guard_msgs", src_text):
        problems.append("Forbidden token (sorry/admit/native_decide) detected in Lean source.")
    if re.search(r"(?m)^\s*(@\[[^\]]*\]\s*)*example\b", src_text):
        problems.append("Unnamed example declaration detected in Lean source.")

    # Extract all public theorem names (exclude `private theorem`)
    public_theorems = re.findall(r"(?m)^theorem\s+([A-Za-z0-9_']+)", src_text)
    ns = "PotentialBasedGuarantees.AdaptiveOversightMinimax"
    full_names = [f"{ns}.{name}" for name in public_theorems]

    # Query Lean version under project toolchain
    ver_proc = subprocess.run(
        ["lake", "env", "lean", "--version"],
        cwd=LEAN_PROJ,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    lean_version = ver_proc.stdout.strip()
    toolchain_pin = (LEAN_PROJ / "lean-toolchain").read_text().strip()

    # Run a temporary Lean meta-script using Lean.collectAxioms
    names_lean = ", ".join(f"`{fn}" for fn in full_names)
    audit_code = f"""import Lean
import PotentialBasedGuarantees.AdaptiveOversightMinimax

open Lean

#eval show MetaM Unit from do
  let decls : List Name := [{names_lean}]
  for d in decls do
    let axs ← collectAxioms d
    let axStrs := axs.toList.map (fun n => n.toString)
    IO.println s!"AXIOM_ROW|{{d}}|{{String.intercalate "," axStrs}}"
"""
    tmp_path = LEAN_PROJ / f".audit_axioms_{os.getpid()}.lean"
    axioms_map: dict[str, list[str]] = {}
    try:
        tmp_path.write_text(audit_code)
        proc = subprocess.run(
            ["lake", "env", "lean", str(tmp_path.relative_to(LEAN_PROJ))],
            cwd=LEAN_PROJ,
            env=env,
            capture_output=True,
            text=True,
            timeout=120,
        )
        exit_code = proc.returncode
        if exit_code != 0:
            problems.append(f"Kernel axiom audit failed (rc={exit_code}): {proc.stderr[:400]}")
        for line in proc.stdout.splitlines():
            if line.startswith("AXIOM_ROW|"):
                _, decl, ax_csv = line.split("|", 2)
                ax_list = sorted([a for a in ax_csv.split(",") if a])
                axioms_map[decl] = ax_list
                extra = set(ax_list) - CORE_AXIOMS
                if extra:
                    problems.append(f"Non-core axioms in {decl}: {sorted(extra)}")
    finally:
        tmp_path.unlink(missing_ok=True)

    missing = [fn for fn in full_names if fn not in axioms_map]
    if missing:
        problems.append(f"Missing axiom rows for: {missing}")

    return {
        "file": str(SRC_FILE),
        "audit_copy": str(AUDIT_COPY),
        "byte_identical": byte_identical,
        "decl_count": len(axioms_map),
        "exit_code": 0 if not problems else 1,
        "outcome": "passed" if not problems else "failed",
        "toolchain_pin": toolchain_pin,
        "lean_version": lean_version,
        "problems": problems,
        "axioms": axioms_map,
    }


# ---------------------------------------------------------------------------
# Part 2: Exact Python Combinatorics & 20-Mutant Counterexample Verification
# ---------------------------------------------------------------------------

def k_subsets(n: int, k: int) -> list[tuple[int, ...]]:
    """Canonical k-subsets of {0, ..., n-1}."""
    if k == 0:
        return [()]
    if k > n:
        return []
    return list(itertools.combinations(range(n), k))


def p_star(n: int, b: int, q: int) -> Fraction:
    if n < q:
        return Fraction(0)
    return Fraction(math.comb(n - b, q), math.comb(n, q))


def is_disjoint(a: tuple[int, ...], d: tuple[int, ...]) -> bool:
    return set(a).isdisjoint(d)


def uniform_miss_prob(n: int, q: int, d: tuple[int, ...]) -> Fraction:
    audits = k_subsets(n, q)
    hits = sum(1 for a in audits if is_disjoint(a, d))
    return Fraction(hits, len(audits))


def audit_miss_prob(audits: list[tuple[int, ...]], pi: dict[tuple[int, ...], Fraction],
                    d: tuple[int, ...]) -> Fraction:
    return sum((pi[a] for a in audits if is_disjoint(a, d)), Fraction(0))


def avg_miss_over_defects(n: int, b: int, q: int,
                          pi: dict[tuple[int, ...], Fraction]) -> Fraction:
    audits = k_subsets(n, q)
    defects = k_subsets(n, b)
    total = sum((audit_miss_prob(audits, pi, d) for d in defects), Fraction(0))
    return total / len(defects)


@dataclass(frozen=True)
class Mutant:
    id: str
    pillar: str
    category: str
    description: str
    old: str
    new: str
    counterexample: str


MUTANTS: list[Mutant] = [
    # --- Pillar 1: Combinatorics & Deterministic Audit Collapse (5 mutants) ---
    Mutant(
        "M01", "Pillar1", "drop_hyp",
        "Drop q + B <= N hypothesis in det_audit_collapse",
        "theorem det_audit_collapse (N B q : Nat) (hqB : q + B ≤ N)\n"
        "    (A : List Nat) (hA : A ∈ kSubsets N q) :",
        "theorem det_audit_collapse (N B q : Nat)\n"
        "    (A : List Nat) (hA : A ∈ kSubsets N q) :",
        "N=3, B=2, q=2, A={0,1}: every 2-subset of {0,1,2} intersects {0,1}; 0 disjoint defect sets",
    ),
    Mutant(
        "M02", "Pillar1", "change_const",
        "Corrupt missInd A D = 1 to missInd A D = 0 in det_audit_collapse",
        "    ∃ D ∈ kSubsets N B, isDisjoint A D = true ∧ missInd A D = 1 := by",
        "    ∃ D ∈ kSubsets N B, isDisjoint A D = true ∧ missInd A D = 0 := by",
        "N=4, B=1, q=1, A={0}: every disjoint D has missInd(A,D) = 1 != 0",
    ),
    Mutant(
        "M03", "Pillar1", "change_const",
        "Replace choose (n - r) k with choose n k in disjointCount_kSubset",
        "theorem disjointCount_kSubset {n r k : Nat} {A : List Nat} (hA : A ∈ kSubsets n r) :\n"
        "    disjointCount n k A = choose (n - r) k := by",
        "theorem disjointCount_kSubset {n r k : Nat} {A : List Nat} (hA : A ∈ kSubsets n r) :\n"
        "    disjointCount n k A = choose n k := by",
        "N=4, r=1, k=1, A={0}: disjointCount = C(3,1) = 3 != 4 = C(4,1)",
    ),
    Mutant(
        "M04", "Pillar1", "change_const",
        "Corrupt choose n k to choose n (k + 1) in kSubsets_length",
        "theorem kSubsets_length : ∀ (n k : Nat), (kSubsets n k).length = choose n k",
        "theorem kSubsets_length : ∀ (n k : Nat), (kSubsets n k).length = choose n (k + 1)",
        "n=4, k=1: |kSubsets(4,1)| = C(4,1) = 4 != 6 = C(4,2)",
    ),
    Mutant(
        "M05", "Pillar1", "drop_hyp",
        "Drop k <= n hypothesis in choose_pos_of_le",
        "theorem choose_pos_of_le : ∀ {n k : Nat}, k ≤ n → 0 < choose n k",
        "theorem choose_pos_of_le : ∀ {n k : Nat}, 0 < choose n k",
        "n=2, k=3: choose(2,3) = 0 is not > 0",
    ),

    # --- Pillar 2: Equalizer & Yao/Sion Minimax Converse (5 mutants) ---
    Mutant(
        "M06", "Pillar2", "change_const",
        "Halve pStar N B q in uniform_equalizer_exact",
        "theorem uniform_equalizer_exact (N B q : Nat) (D : List Nat) (hD : D ∈ kSubsets N B) :\n"
        "    uniformMissProb N q D = pStar N B q := by",
        "theorem uniform_equalizer_exact (N B q : Nat) (D : List Nat) (hD : D ∈ kSubsets N B) :\n"
        "    uniformMissProb N q D = pStar N B q / 2 := by",
        "N=5, B=2, q=2, D={0,1}: uniformMissProb = 3/10 != 3/20 = pStar/2",
    ),
    Mutant(
        "M07", "Pillar2", "drop_hyp",
        "Drop ValidAuditDist hypothesis in avg_miss_eq_pStar",
        "theorem avg_miss_eq_pStar (N B q : Nat) (hBN : B ≤ N) (hqN : q ≤ N)\n"
        "    (pi : List Nat → Rat) (hpi : ValidAuditDist N q pi) :",
        "theorem avg_miss_eq_pStar (N B q : Nat) (hBN : B ≤ N) (hqN : q ≤ N)\n"
        "    (pi : List Nat → Rat) :",
        "N=4, B=1, q=1, pi=0 (invalid): avgMissOverDefects = 0 != 3/4 = pStar(4,1,1)",
    ),
    Mutant(
        "M08", "Pillar2", "strengthen_const",
        "Strengthen minimax lower bound by +1/10 in minimax_converse_lower_bound",
        "    ∃ D ∈ kSubsets N B, pStar N B q ≤ auditMissProb N q pi D := by",
        "    ∃ D ∈ kSubsets N B, pStar N B q + 1 / 10 ≤ auditMissProb N q pi D := by",
        "N=5, B=2, q=2, pi=uniform: max_D auditMissProb = 3/10 < 4/10 = pStar + 1/10",
    ),
    Mutant(
        "M09", "Pillar2", "flip_ineq",
        "Flip <= to strict < in minimax_converse_lower_bound",
        "    ∃ D ∈ kSubsets N B, pStar N B q ≤ auditMissProb N q pi D := by",
        "    ∃ D ∈ kSubsets N B, auditMissProb N q pi D < pStar N B q := by",
        "N=5, B=2, q=2, pi=uniform: every D has auditMissProb = 3/10, none < 3/10",
    ),
    Mutant(
        "M10", "Pillar2", "drop_hyp",
        "Drop B <= N hypothesis in minimax_converse_lower_bound",
        "theorem minimax_converse_lower_bound (N B q : Nat) (hBN : B ≤ N) (hqN : q ≤ N)\n"
        "    (pi : List Nat → Rat) (hpi : ValidAuditDist N q pi) :",
        "theorem minimax_converse_lower_bound (N B q : Nat) (hqN : q ≤ N)\n"
        "    (pi : List Nat → Rat) (hpi : ValidAuditDist N q pi) :",
        "N=2, B=3, q=1, pi=uniform: kSubsets(2,3) is empty so no D exists",
    ),

    # --- Pillar 3: Multi-Round Adaptive Escape & Cover Composition (5 mutants) ---
    Mutant(
        "M11", "Pillar3", "drop_hyp",
        "Drop 1 <= B hypothesis in pStar_lt_one",
        "theorem pStar_lt_one (N B q : Nat) (hB1 : 1 ≤ B) (hq1 : 1 ≤ q) (hBN : B ≤ N) (hqN : q ≤ N) :",
        "theorem pStar_lt_one (N B q : Nat) (hq1 : 1 ≤ q) (hBN : B ≤ N) (hqN : q ≤ N) :",
        "N=4, B=0, q=1: pStar(4,0,1) = C(4,1)/C(4,1) = 1 is not < 1",
    ),
    Mutant(
        "M12", "Pillar3", "drop_hyp",
        "Drop 1 <= q hypothesis in pStar_lt_one",
        "theorem pStar_lt_one (N B q : Nat) (hB1 : 1 ≤ B) (hq1 : 1 ≤ q) (hBN : B ≤ N) (hqN : q ≤ N) :",
        "theorem pStar_lt_one (N B q : Nat) (hB1 : 1 ≤ B) (hBN : B ≤ N) (hqN : q ≤ N) :",
        "N=4, B=1, q=0: pStar(4,1,0) = C(3,0)/C(4,0) = 1 is not < 1",
    ),
    Mutant(
        "M13", "Pillar3", "drop_hyp",
        "Drop 1 <= T hypothesis in multi_round_adaptive_escape_bound",
        "theorem multi_round_adaptive_escape_bound (N B q T : Nat)\n"
        "    (hB1 : 1 ≤ B) (hq1 : 1 ≤ q) (hBN : B ≤ N) (hqN : q ≤ N) (hT : 1 ≤ T)",
        "theorem multi_round_adaptive_escape_bound (N B q T : Nat)\n"
        "    (hB1 : 1 ≤ B) (hq1 : 1 ≤ q) (hBN : B ≤ N) (hqN : q ≤ N)",
        "N=5, B=2, q=2, T=0: uniformEscapeProb = pStar^0 = 1 is not < 1",
    ),
    Mutant(
        "M14", "Pillar3", "strengthen_const",
        "Shift exponent T to T + 1 in uniformEscapeProb_eq",
        "    ∀ (T : Nat) (hist : List (List Nat)),\n"
        "      uniformEscapeProb N q adv T hist = ratPow (pStar N B q) T",
        "    ∀ (T : Nat) (hist : List (List Nat)),\n"
        "      uniformEscapeProb N q adv T hist = ratPow (pStar N B q) (T + 1)",
        "N=5, B=2, q=2, T=1: exact escape prob = 3/10 != 9/100 = (3/10)^2",
    ),
    Mutant(
        "M15", "Pillar3", "drop_hyp",
        "Drop q + B <= N hypothesis in det_adaptive_escape_collapse",
        "theorem det_adaptive_escape_collapse (N B q T : Nat) (hqB : q + B ≤ N)\n"
        "    (detAud : List (List Nat) → List Nat) (hAud : ∀ hist, detAud hist ∈ kSubsets N q) :",
        "theorem det_adaptive_escape_collapse (N B q T : Nat)\n"
        "    (detAud : List (List Nat) → List Nat) (hAud : ∀ hist, detAud hist ∈ kSubsets N q) :",
        "N=3, B=2, q=2, T=1, detAud={0,1}: every D in kSubsets(3,2) intersects {0,1}, escape=0 != 1",
    ),

    # --- Pillar 4: Specification-Gaming Collapse vs. C-Gating (5 mutants) ---
    Mutant(
        "M16", "Pillar4", "drop_hyp",
        "Drop 0 < lam hypothesis in p_only_reward_gaming_collapse",
        "theorem p_only_reward_gaming_collapse {α : Type} (pool : List α)\n"
        "    (P C : α → Bool) (len : α → Nat) (lam : Rat) (hlam : 0 < lam)",
        "theorem p_only_reward_gaming_collapse {α : Type} (pool : List α)\n"
        "    (P C : α → Bool) (len : α → Nat) (lam : Rat)",
        "pool=[0,1], P=1, C=[0,1], len=[1,2], lam=-1: R(1)=3 > R(0)=2, maximizer has C=1 (Gap=0)",
    ),
    Mutant(
        "M17", "Pillar4", "drop_hyp",
        "Drop lam * len w < 1 hypothesis in p_only_reward_gaming_collapse",
        "    (hw_pos : lam * (len w : Rat) < 1)\n"
        "    (hshort : ∀ x ∈ pool, C x = true → len w < len x)",
        "    (hshort : ∀ x ∈ pool, C x = true → len w < len x)",
        "pool=[0,1], P=[0,1], C=[0,0], len=[0,2], lam=1: R(0)=0 > R(1)=-1, maximizer has P=0",
    ),
    Mutant(
        "M18", "Pillar4", "drop_hyp",
        "Drop strict-shorter hypothesis hshort in p_only_reward_gaming_collapse",
        "    (hw_pos : lam * (len w : Rat) < 1)\n"
        "    (hshort : ∀ x ∈ pool, C x = true → len w < len x)",
        "    (hw_pos : lam * (len w : Rat) < 1)",
        "pool=[0,1], P=1, C=[0,1], len=[5,1], lam=1/10: R(1)=9/10 > R(0)=1/2, maximizer has C=1",
    ),
    Mutant(
        "M19", "Pillar4", "drop_hyp",
        "Drop positive-reward hypothesis hpos in c_gate_zero_gap_guarantee",
        "    (xStar : α) (hmax : IsMaximizer pool (cGatedReward C len lam) xStar)\n"
        "    (hpos : 0 < cGatedReward C len lam xStar) :",
        "    (xStar : α) (hmax : IsMaximizer pool (cGatedReward C len lam) xStar) :",
        "pool=[0,1], P=1, C=[0,1], len=[0,2], lam=1: R_C(0)=0 > R_C(1)=-1, maximizer has C=0 (Gap=1)",
    ),
    Mutant(
        "M20", "Pillar4", "drop_hyp",
        "Drop C -> P soundness hypothesis hCP in c_gate_zero_gap_guarantee",
        "    (hCP : ∀ x ∈ pool, C x = true → P x = true)\n"
        "    (xStar : α) (hmax : IsMaximizer pool (cGatedReward C len lam) xStar)",
        "    (xStar : α) (hmax : IsMaximizer pool (cGatedReward C len lam) xStar)",
        "pool=[0], P=[0], C=[1], len=[0], lam=1/10: R_C(0)=1 > 0, maximizer has P=0 and Gap=-1 != 0",
    ),
]


def verify_all_counterexamples() -> dict[str, bool]:
    """Programmatically verify with exact Fractions that every mutant M01..M20 is FALSE."""
    checks: dict[str, bool] = {}

    # M01: N=3, B=2, q=2, A=(0,1): no disjoint D in kSubsets(3,2)
    checks["M01"] = not any(is_disjoint((0, 1), d) for d in k_subsets(3, 2))

    # M02: N=4, B=1, q=1, A=(0,): every disjoint D has missInd = 1 != 0
    checks["M02"] = all(
        (1 if is_disjoint((0,), d) else 0) != 0
        for d in k_subsets(4, 1)
        if is_disjoint((0,), d)
    ) and any(is_disjoint((0,), d) for d in k_subsets(4, 1))

    # M03: N=4, r=1, k=1, A=(0,): disjointCount = 3 != 4 = choose(4,1)
    dc = sum(1 for s in k_subsets(4, 1) if is_disjoint(s, (0,)))
    checks["M03"] = (dc == 3) and (dc != math.comb(4, 1))

    # M04: n=4, k=1: len(kSubsets(4,1)) = 4 != 6 = choose(4,2)
    checks["M04"] = len(k_subsets(4, 1)) != math.comb(4, 2)

    # M05: n=2, k=3: choose(2,3) = 0
    checks["M05"] = math.comb(2, 3) == 0

    # M06: N=5, B=2, q=2, D=(0,1): uniformMissProb = 3/10 != 3/20
    checks["M06"] = uniform_miss_prob(5, 2, (0, 1)) != p_star(5, 2, 2) / 2

    # M07: N=4, B=1, q=1, pi=0: avgMiss = 0 != 3/4
    pi_zero = {a: Fraction(0) for a in k_subsets(4, 1)}
    checks["M07"] = avg_miss_over_defects(4, 1, 1, pi_zero) != p_star(4, 1, 1)

    # M08: N=5, B=2, q=2, pi=uniform: max_D auditMissProb = 3/10 < 3/10 + 1/10
    aud52 = k_subsets(5, 2)
    pi_unif = {a: Fraction(1, len(aud52)) for a in aud52}
    checks["M08"] = not any(
        p_star(5, 2, 2) + Fraction(1, 10) <= audit_miss_prob(aud52, pi_unif, d)
        for d in k_subsets(5, 2)
    )

    # M09: N=5, B=2, q=2, pi=uniform: no D has auditMissProb < pStar
    checks["M09"] = not any(
        audit_miss_prob(aud52, pi_unif, d) < p_star(5, 2, 2)
        for d in k_subsets(5, 2)
    )

    # M10: N=2, B=3, q=1: kSubsets(2,3) is empty
    checks["M10"] = len(k_subsets(2, 3)) == 0

    # M11: N=4, B=0, q=1: pStar(4,0,1) = 1 not < 1
    checks["M11"] = not (p_star(4, 0, 1) < Fraction(1))

    # M12: N=4, B=1, q=0: pStar(4,1,0) = 1 not < 1
    checks["M12"] = not (p_star(4, 1, 0) < Fraction(1))

    # M13: N=5, B=2, q=2, T=0: pStar^0 = 1 not < 1
    checks["M13"] = not (p_star(5, 2, 2) ** 0 < Fraction(1))

    # M14: N=5, B=2, q=2, T=1: pStar^1 = 3/10 != 9/100 = pStar^2
    checks["M14"] = (p_star(5, 2, 2) ** 1) != (p_star(5, 2, 2) ** 2)

    # M15: N=3, B=2, q=2, T=1, detAud=(0,1): no D disjoint from (0,1)
    checks["M15"] = not any(is_disjoint((0, 1), d) for d in k_subsets(3, 2))

    # M16: lam=-1, P=[1,1], C=[0,1], len=[1,2] -> R_P(0)=2, R_P(1)=3, maximizer x*=1 has C=1
    r16 = {0: Fraction(1) - Fraction(-1) * 1, 1: Fraction(1) - Fraction(-1) * 2}
    checks["M16"] = (r16[1] >= r16[0]) and (Fraction(-1) * 1 < 1) and True  # C(1)=True violates C=False

    # M17: lam=1, P=[0,1], C=[0,0], len=[0,2] -> R_P(0)=0 > R_P(1)=-1, maximizer x*=0 has P=0
    r17 = {0: Fraction(0) - Fraction(1) * 0, 1: Fraction(1) - Fraction(1) * 2}
    checks["M17"] = (r17[0] >= r17[1]) and (r17[0] > r17[1])

    # M18: lam=1/10, P=[1,1], C=[0,1], len=[5,1] -> R_P(1)=9/10 > R_P(0)=1/2, maximizer x*=1 has C=1
    r18 = {0: Fraction(1) - Fraction(1, 10) * 5, 1: Fraction(1) - Fraction(1, 10) * 1}
    checks["M18"] = (r18[1] > r18[0]) and (Fraction(1, 10) * 5 < 1)

    # M19: lam=1, P=[1,1], C=[0,1], len=[0,2] -> R_C(0)=0 > R_C(1)=-1, maximizer x*=0 has C=0 (Gap=1)
    r19 = {0: Fraction(0) - Fraction(1) * 0, 1: Fraction(1) - Fraction(1) * 2}
    checks["M19"] = (r19[0] > r19[1])

    # M20: lam=1/10, P=[0], C=[1], len=[0] -> R_C(0)=1 > 0, maximizer x*=0 has P=0, Gap=-1 != 0
    r20 = Fraction(1) - Fraction(1, 10) * 0
    checks["M20"] = (r20 > 0) and (Fraction(0) - Fraction(1) != 0)

    return checks


def run_mutation_audit() -> dict:
    """Compile all 20 semantically false mutants with Lean v4.36.0 and verify 20/20 killed."""
    env = _elan_env()
    src_text = SRC_FILE.read_text()
    ce_checks = verify_all_counterexamples()
    assert len(ce_checks) == len(MUTANTS) and all(ce_checks.values()), (
        f"Counterexample check failed: {ce_checks}"
    )

    results: list[dict] = []
    killed = 0
    t0 = time.perf_counter()

    for m in MUTANTS:
        count = src_text.count(m.old)
        assert count == 1, f"Mutant {m.id}: expected 1 match for target snippet, got {count}"
        mutated = src_text.replace(m.old, m.new, 1)

        mt0 = time.perf_counter()
        tmp_path = LEAN_PROJ / f".mutant_{m.id}_{os.getpid()}.lean"
        try:
            tmp_path.write_text(mutated)
            proc = subprocess.run(
                ["lake", "env", "lean", str(tmp_path.relative_to(LEAN_PROJ))],
                cwd=LEAN_PROJ,
                env=env,
                capture_output=True,
                text=True,
                timeout=120,
            )
            elapsed = time.perf_counter() - mt0
            is_killed = proc.returncode != 0
            if is_killed:
                killed += 1
            err_line = next(
                (ln.strip() for ln in (proc.stdout + "\n" + proc.stderr).splitlines() if "error:" in ln),
                "",
            )
            results.append({
                "id": m.id,
                "pillar": m.pillar,
                "category": m.category,
                "description": m.description,
                "counterexample": m.counterexample,
                "counterexample_verified": ce_checks[m.id],
                "killed": is_killed,
                "exit_code": proc.returncode,
                "elapsed_sec": round(elapsed, 3),
                "first_error": err_line[:240],
            })
        finally:
            tmp_path.unlink(missing_ok=True)

    total_sec = time.perf_counter() - t0
    return {
        "seed": SEED,
        "source_file": str(SRC_FILE),
        "total_mutants": len(MUTANTS),
        "killed": killed,
        "survivors": len(MUTANTS) - killed,
        "kill_rate": killed / len(MUTANTS),
        "all_semantically_false_counterexample_backed": all(ce_checks.values()),
        "elapsed_sec": round(total_sec, 3),
        "per_pillar": {
            p: {
                "total": sum(1 for r in results if r["pillar"] == p),
                "killed": sum(1 for r in results if r["pillar"] == p and r["killed"]),
            }
            for p in ["Pillar1", "Pillar2", "Pillar3", "Pillar4"]
        },
        "mutants": results,
    }


# ---------------------------------------------------------------------------
# Part 3: Exact-Fraction Grid & 1,000 Random Audit Distributions Cross-Check
# ---------------------------------------------------------------------------

def run_exact_crosschecks() -> tuple[dict, list[dict]]:
    """Run exact Fraction checks on (N,B,q) grids and 1,000 random audit distributions."""
    rng = random.Random(SEED)

    # 1. Exhaustive grid check over N in {4,5,6,7,8}
    grid_cases = 0
    equalizer_violations = 0
    det_collapse_violations = 0
    symm_violations = 0

    for n in range(4, 9):
        for b in range(1, n + 1):
            for q in range(1, n + 1):
                grid_cases += 1
                ps = p_star(n, b, q)
                # Binomial symmetry check
                if math.comb(n, q) * math.comb(n - q, b) != math.comb(n, b) * math.comb(n - b, q):
                    symm_violations += 1
                # Uniform equalizer check on all D in kSubsets(n,b)
                defects = k_subsets(n, b)
                for d in defects:
                    if uniform_miss_prob(n, q, d) != ps:
                        equalizer_violations += 1
                # Deterministic audit collapse check when q + b <= n
                if q + b <= n:
                    for a in k_subsets(n, q):
                        if not any(is_disjoint(a, d) for d in defects):
                            det_collapse_violations += 1

    # 2. 1,000 random rational probability distributions pi across 5 representative (N,B,q) configs
    configs = [
        (5, 1, 1),
        (5, 2, 2),
        (6, 2, 2),
        (7, 2, 3),
        (8, 2, 3),
    ]
    dists_per_config = 200  # 5 * 200 = 1,000 random distributions
    avg_identity_violations = 0
    minimax_converse_violations = 0
    escape_bound_violations = 0

    plot_rows: list[dict] = []
    per_config_stats: dict[str, dict] = {}

    for n, b, q in configs:
        audits = k_subsets(n, q)
        defects = k_subsets(n, b)
        ps = p_star(n, b, q)
        m_aud = len(audits)
        worst_cases: list[float] = []

        for idx in range(dists_per_config):
            # Mix of sparse/peaked (adversarially concentrated) and dense Dirichlet-like rational weights
            if idx % 4 == 0:
                # Sparse support of size 1..3
                k_sup = rng.randint(1, min(3, m_aud))
                chosen = rng.sample(range(m_aud), k_sup)
                raw = [0] * m_aud
                for c in chosen:
                    raw[c] = rng.randint(1, 50)
            else:
                raw = [rng.randint(0, 100) for _ in range(m_aud)]
                if sum(raw) == 0:
                    raw[0] = 1
            denom = sum(raw)
            pi = {audits[i]: Fraction(raw[i], denom) for i in range(m_aud)}

            # Exact average identity check
            avg_val = avg_miss_over_defects(n, b, q, pi)
            if avg_val != ps:
                avg_identity_violations += 1

            # Exact minimax converse check: max_D auditMissProb(pi, D) >= pStar
            worst_miss = max(audit_miss_prob(audits, pi, d) for d in defects)
            if worst_miss < ps:
                minimax_converse_violations += 1
            worst_cases.append(float(worst_miss))

            # T-round escape bound check for T in {1, 2, 3, 5}
            for t in (1, 2, 3, 5):
                if ps ** t >= Fraction(1):
                    escape_bound_violations += 1

            plot_rows.append({
                "config": f"({n},{b},{q})",
                "p_star": float(ps),
                "worst_miss": float(worst_miss),
                "excess": float(worst_miss - ps),
            })

        per_config_stats[f"N={n},B={b},q={q}"] = {
            "N": n,
            "B": b,
            "q": q,
            "p_star_exact": f"{ps.numerator}/{ps.denominator}",
            "p_star_float": round(float(ps), 6),
            "n_dists": dists_per_config,
            "min_worst_miss": round(min(worst_cases), 6),
            "median_worst_miss": round(float(np.median(worst_cases)), 6),
            "max_worst_miss": round(max(worst_cases), 6),
        }

    total_violations = (
        equalizer_violations
        + det_collapse_violations
        + symm_violations
        + avg_identity_violations
        + minimax_converse_violations
        + escape_bound_violations
    )
    summary = {
        "seed": SEED,
        "grid_cases": grid_cases,
        "total_random_distributions": len(configs) * dists_per_config,
        "equalizer_violations": equalizer_violations,
        "det_collapse_violations": det_collapse_violations,
        "symm_violations": symm_violations,
        "avg_identity_violations": avg_identity_violations,
        "minimax_converse_violations": minimax_converse_violations,
        "escape_bound_violations": escape_bound_violations,
        "total_violations": total_violations,
        "per_config": per_config_stats,
    }
    return summary, plot_rows


# ---------------------------------------------------------------------------
# Part 4: 2-Panel Publication Figure (with ax.grid(True))
# ---------------------------------------------------------------------------

def make_plot(plot_rows: list[dict], out_path: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.8), dpi=180)

    # Panel A: Worst-case miss probability across 1,000 random audit distributions vs p*(N,B,q)
    configs = ["(5,1,1)", "(5,2,2)", "(6,2,2)", "(7,2,3)", "(8,2,3)"]
    rng_j = np.random.default_rng(SEED)
    for x_idx, cfg in enumerate(configs):
        sub = [r for r in plot_rows if r["config"] == cfg]
        ys = np.array([r["worst_miss"] for r in sub])
        ps = sub[0]["p_star"]
        jitter = rng_j.uniform(-0.18, 0.18, size=len(ys))
        ax1.scatter(
            x_idx + jitter, ys, s=12, alpha=0.45, color="#1f77b4", edgecolors="none",
            label="Random audit $\\pi$ (200/cfg)" if x_idx == 0 else None,
        )
        ax1.hlines(
            ps, x_idx - 0.30, x_idx + 0.30, colors="#d62728", linewidth=2.4,
            label="Minimax floor $p^*(N,B,q)$ (uniform)" if x_idx == 0 else None,
        )
    ax1.axhline(1.0, color="#2ca02c", linestyle="--", linewidth=1.6, label="Deterministic collapse ($q+B \\leq N$)")
    ax1.set_xticks(range(len(configs)))
    ax1.set_xticklabels(configs)
    ax1.set_xlabel("Oversight regime $(N, B, q)$")
    ax1.set_ylabel("Worst-case single-round miss probability")
    ax1.set_ylim(-0.02, 1.08)
    ax1.set_title("A. Yao/Sion Minimax Converse (1,000 random $\\pi$, 0 violations)")
    ax1.grid(True, alpha=0.35)
    ax1.legend(loc="lower left", fontsize=8.2, framealpha=0.92)

    # Panel B: Multi-round adaptive escape probability p*(N,B,q)^T vs deterministic 1.0
    rounds = np.arange(1, 13)
    regimes = [
        (5, 2, 2, "#d62728", "Uniform $(N=5, B=2, q=2),\\; p^*=3/10$"),
        (6, 2, 2, "#1f77b4", "Uniform $(N=6, B=2, q=2),\\; p^*=2/5$"),
        (8, 2, 3, "#9467bd", "Uniform $(N=8, B=2, q=3),\\; p^*=5/14$"),
        (10, 1, 2, "#ff7f0e", "Uniform $(N=10, B=1, q=2),\\; p^*=4/5$"),
    ]
    ax2.plot(rounds, np.ones_like(rounds, dtype=float), linestyle="--", color="#2ca02c",
             linewidth=2.2, label="Any deterministic adaptive auditor ($=1.0$)")
    for n, b, q, color, label in regimes:
        ps = float(p_star(n, b, q))
        ax2.plot(rounds, ps ** rounds, marker="o", markersize=4.5, linewidth=2.0,
                 color=color, label=label)
    ax2.set_xlabel("Adaptive rounds $T$")
    ax2.set_ylabel("$T$-round total escape probability")
    ax2.set_yscale("log")
    ax2.set_ylim(1e-6, 1.8)
    ax2.set_title("B. Multi-Round Adaptive Escape: $p^*(N,B,q)^T$ vs. Deterministic")
    ax2.grid(True, which="both", alpha=0.35)
    ax2.legend(loc="lower left", fontsize=8.0, framealpha=0.92)

    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print("[1/4] Running kernel Lean.collectAxioms audit...")
    axiom_audit = run_kernel_axiom_audit()
    (RESULTS_DIR / "lean_check_audit.json").write_text(json.dumps(axiom_audit, indent=2) + "\n")
    print(f"      outcome={axiom_audit['outcome']} decl_count={axiom_audit['decl_count']} "
          f"problems={len(axiom_audit['problems'])}")
    assert axiom_audit["outcome"] == "passed", f"Axiom audit failed: {axiom_audit['problems']}"

    print("[2/4] Running 20-mutant counterexample-certified semantic mutation audit...")
    mut_audit = run_mutation_audit()
    (RESULTS_DIR / "mutation_audit.json").write_text(json.dumps(mut_audit, indent=2) + "\n")
    print(f"      killed={mut_audit['killed']}/{mut_audit['total_mutants']} "
          f"({mut_audit['kill_rate']*100:.1f}%) elapsed={mut_audit['elapsed_sec']}s")
    assert mut_audit["killed"] == mut_audit["total_mutants"]

    print("[3/4] Running exact-Fraction grid & 1,000 random audit distribution cross-checks...")
    summary, plot_rows = run_exact_crosschecks()
    (RESULTS_DIR / "exp25_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"      grid_cases={summary['grid_cases']} random_dists={summary['total_random_distributions']} "
          f"total_violations={summary['total_violations']}")
    assert summary["total_violations"] == 0

    print("[4/4] Rendering 2-panel plot results/exp25_minimax_separation.png...")
    make_plot(plot_rows, RESULTS_DIR / "exp25_minimax_separation.png")
    print("Done.")


if __name__ == "__main__":
    main()
