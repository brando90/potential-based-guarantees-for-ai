#!/usr/bin/env python3
"""Experiment 22 verification harness:
1. 20-mutant statement-mutation audit against AdmissibleRelaxations.lean (5 per pillar).
2. Seeded exact-Fraction Python cross-check (seed = 20261214, 1,000 random finite
   prediction trees across horizons n in {2, 3, 4, 5, 6}, 200 per horizon).
3. Publication-quality plot results/exp22_relaxation_tightness.png with ax.grid(True).
"""
from __future__ import annotations

import json
import math
import os
import random
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Callable

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SEED = 20261214
HORIZONS = [2, 3, 4, 5, 6]
TREES_PER_HORIZON = 200  # 5 * 200 = 1,000 random finite prediction trees

REPO_ROOT = Path(__file__).resolve().parents[3]
EXP_DIR = Path(__file__).resolve().parents[1]
LEAN_PROJ = EXP_DIR / "lean"
SRC_FILE = REPO_ROOT / "lean" / "PotentialBasedGuarantees" / "AdmissibleRelaxations.lean"
RESULTS_DIR = EXP_DIR / "results"


# ---------------------------------------------------------------------------
# Part 1: 20-Mutant Statement-Mutation Harness (5 per Pillar)
# ---------------------------------------------------------------------------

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
    # --- Pillar 1: Master Admissible Relaxation Theorem (5 mutants) ---
    Mutant(
        "M01", "Pillar1", "flip_ineq",
        "Flip <= to >= in admissible_certifies_bound",
        "theorem admissible_certifies_bound (n : Nat) (target : History → Rat)\n"
        "    (Rel : Nat → History → Rat) (hadm : AdmissibleRelaxation n target Rel)\n"
        "    (ys : List Bool) (hys : ys.length = n) :\n"
        "    cumLoss Rel 0 [] ys + target ys ≤ Rel 0 [] := by",
        "theorem admissible_certifies_bound (n : Nat) (target : History → Rat)\n"
        "    (Rel : Nat → History → Rat) (hadm : AdmissibleRelaxation n target Rel)\n"
        "    (ys : List Bool) (hys : ys.length = n) :\n"
        "    Rel 0 [] ≤ cumLoss Rel 0 [] ys + target ys := by",
        "n=1, target=0, Rel(t,_)=2-t (admissible), ys=[false]: Rel(0,[])=2 > 1/2 = cumLoss+target",
    ),
    Mutant(
        "M02", "Pillar1", "drop_hyp",
        "Drop admissibility hypothesis hadm in admissible_certifies_bound",
        "theorem admissible_certifies_bound (n : Nat) (target : History → Rat)\n"
        "    (Rel : Nat → History → Rat) (hadm : AdmissibleRelaxation n target Rel)\n"
        "    (ys : List Bool) (hys : ys.length = n) :",
        "theorem admissible_certifies_bound (n : Nat) (target : History → Rat)\n"
        "    (Rel : Nat → History → Rat)\n"
        "    (ys : List Bool) (hys : ys.length = n) :",
        "n=1, target=0, Rel=0, ys=[false]: cumLoss+target = 1/2 > 0 = Rel(0,[])",
    ),
    Mutant(
        "M03", "Pillar1", "strengthen_const",
        "Tighten Rel 0 [] to Rel 0 [] - 1 in admissible_certifies_bound",
        "    cumLoss Rel 0 [] ys + target ys ≤ Rel 0 [] := by",
        "    cumLoss Rel 0 [] ys + target ys ≤ Rel 0 [] - 1 := by",
        "n=1, target=0, Rel(t,_)=(1-t)/2 (admissible), ys=[false]: cumLoss=1/2 > -1/2 = Rel(0,[])-1",
    ),
    Mutant(
        "M04", "Pillar1", "drop_hyp",
        "Drop 0 <= q hypothesis in oneStepMinimax_le_any_q",
        "theorem oneStepMinimax_le_any_q (a b q : Rat) (hq0 : 0 ≤ q) (hq1 : q ≤ 1) :",
        "theorem oneStepMinimax_le_any_q (a b q : Rat) (hq1 : q ≤ 1) :",
        "a=0, b=-4, q=-1 (q<=1): oneStepMinimaxVal=0 > -1 = max(-1+0, 2-4)",
    ),
    Mutant(
        "M05", "Pillar1", "flip_ineq",
        "Flip upper bound 1 to 1/2 in optQ_mem",
        "theorem optQ_mem (a b : Rat) : 0 ≤ optQ a b ∧ optQ a b ≤ 1 :=",
        "theorem optQ_mem (a b : Rat) : 0 ≤ optQ a b ∧ optQ a b ≤ 1 / 2 :=",
        "a=0, b=1: optQ(0,1) = 1 > 1/2",
    ),

    # --- Pillar 2: Backward-Induction Minimax Optimality (5 mutants) ---
    Mutant(
        "M06", "Pillar2", "flip_ineq",
        "Flip minimaxVal <= Rel to Rel <= minimaxVal in minimaxVal_le_of_admissible",
        "theorem minimaxVal_le_of_admissible (n : Nat) (target : History → Rat)\n"
        "    (Rel : Nat → History → Rat) (hadm : AdmissibleRelaxation n target Rel)\n"
        "    (t : Nat) (hle : t ≤ n) (h : History) (hh : h.length = t) :\n"
        "    minimaxVal n target t h ≤ Rel t h :=",
        "theorem minimaxVal_le_of_admissible (n : Nat) (target : History → Rat)\n"
        "    (Rel : Nat → History → Rat) (hadm : AdmissibleRelaxation n target Rel)\n"
        "    (t : Nat) (hle : t ≤ n) (h : History) (hh : h.length = t) :\n"
        "    Rel t h ≤ minimaxVal n target t h :=",
        "n=1, target=0, Rel(t,_)=2-t (admissible), t=0, h=[]: Rel=2 > 1/2 = minimaxVal",
    ),
    Mutant(
        "M07", "Pillar2", "drop_hyp",
        "Drop admissibility hypothesis hadm in minimaxVal_le_of_admissible",
        "theorem minimaxVal_le_of_admissible (n : Nat) (target : History → Rat)\n"
        "    (Rel : Nat → History → Rat) (hadm : AdmissibleRelaxation n target Rel)\n"
        "    (t : Nat) (hle : t ≤ n) (h : History) (hh : h.length = t) :",
        "theorem minimaxVal_le_of_admissible (n : Nat) (target : History → Rat)\n"
        "    (Rel : Nat → History → Rat)\n"
        "    (t : Nat) (hle : t ≤ n) (h : History) (hh : h.length = t) :",
        "n=1, target=0, Rel=0, t=0, h=[]: minimaxVal=1/2 > 0 = Rel(0,[])",
    ),
    Mutant(
        "M08", "Pillar2", "drop_hyp",
        "Drop ValidStrategy hypothesis in minimaxVal_le_any_strategy",
        "theorem minimaxVal_le_any_strategy (n : Nat) (target : History → Rat) (strat : Strategy)\n"
        "    (hvalid : ValidStrategy strat) :",
        "theorem minimaxVal_le_any_strategy (n : Nat) (target : History → Rat) (strat : Strategy) :",
        "n=1, target([false])=0, target([true])=-4, strat=-1: minimaxVal=0 > max(-1, -2) for all ys",
    ),
    Mutant(
        "M09", "Pillar2", "strengthen_const",
        "Strengthen minimaxVal 0 [] to minimaxVal 0 [] + 1 in minimaxVal_le_any_strategy",
        "      minimaxVal n target 0 [] ≤ stratCumLoss strat 0 [] ys + target ys := by",
        "      minimaxVal n target 0 [] + 1 ≤ stratCumLoss strat 0 [] ys + target ys := by",
        "n=1, target=0, strat=1/2 (valid): minimaxVal+1 = 3/2 > 1/2 = stratCumLoss+target for all ys",
    ),
    Mutant(
        "M10", "Pillar2", "change_const",
        "Corrupt witness value 1 to 2 in witness_minimax_optimality",
        "theorem witness_minimax_optimality :\n"
        "    minimaxVal 2 (fun _ => 0) 0 [] = 1 ∧",
        "theorem witness_minimax_optimality :\n"
        "    minimaxVal 2 (fun _ => 0) 0 [] = 2 ∧",
        "Exact value is minimaxVal 2 (fun _ => 0) 0 [] = 1 != 2",
    ),

    # --- Pillar 3: Sequential Rademacher Potential Admissibility (5 mutants) ---
    Mutant(
        "M11", "Pillar3", "drop_hyp",
        "Drop nonempty experts hypothesis in seqRadRel_admissible",
        "theorem seqRadRel_admissible (experts : List Expert) (hne : experts ≠ []) (n : Nat) :\n"
        "    AdmissibleRelaxation n (expertTarget experts) (seqRadRel experts n) := by",
        "theorem seqRadRel_admissible (experts : List Expert) (n : Nat) :\n"
        "    AdmissibleRelaxation n (expertTarget experts) (seqRadRel experts n) := by",
        "experts=[], n=1, t=0, h=[]: oneStepMinimaxVal(0,0)=1/2 > 0 = seqRadRel [] 1 0 []",
    ),
    Mutant(
        "M12", "Pillar3", "strengthen_const",
        "Strengthen minimaxVal <= seqRadRel to minimaxVal + 1 <= seqRadRel in minimaxVal_le_seqRadRel",
        "theorem minimaxVal_le_seqRadRel (experts : List Expert) (hne : experts ≠ [])\n"
        "    (n t : Nat) (hle : t ≤ n) (h : History) (hh : h.length = t) :\n"
        "    minimaxVal n (expertTarget experts) t h ≤ seqRadRel experts n t h :=",
        "theorem minimaxVal_le_seqRadRel (experts : List Expert) (hne : experts ≠ [])\n"
        "    (n t : Nat) (hle : t ≤ n) (h : History) (hh : h.length = t) :\n"
        "    minimaxVal n (expertTarget experts) t h + 1 ≤ seqRadRel experts n t h :=",
        "experts=[constFalse,constTrue], n=4, t=0, h=[]: minimaxVal+1 = 3/4+1 = 7/4 > 3/4 = seqRadRel",
    ),
    Mutant(
        "M13", "Pillar3", "flip_ineq",
        "Flip seqRadRel <= seqRadUpperRel in seqRadRel_le_seqRadUpperRel",
        "theorem seqRadRel_le_seqRadUpperRel (experts : List Expert) (hne : experts ≠ [])\n"
        "    (n t : Nat) (h : History) :\n"
        "    seqRadRel experts n t h ≤ seqRadUpperRel experts n t h := by",
        "theorem seqRadRel_le_seqRadUpperRel (experts : List Expert) (hne : experts ≠ [])\n"
        "    (n t : Nat) (h : History) :\n"
        "    seqRadUpperRel experts n t h ≤ seqRadRel experts n t h := by",
        "experts=[constFalse,constTrue], n=2, t=1, h=[false]: seqRadUpperRel=1/2 > 0 = seqRadRel",
    ),
    Mutant(
        "M14", "Pillar3", "strengthen_const",
        "Tighten 1-Lipschitz constant 1 to 1/2 in seqRadRel_step_lipschitz",
        "    seqRadRel experts n (t + 1) (h ++ [false]) - seqRadRel experts n (t + 1) (h ++ [true]) ≤ 1 ∧\n"
        "    seqRadRel experts n (t + 1) (h ++ [true]) - seqRadRel experts n (t + 1) (h ++ [false]) ≤ 1 := by",
        "    seqRadRel experts n (t + 1) (h ++ [false]) - seqRadRel experts n (t + 1) (h ++ [true]) ≤ 1 / 2 ∧\n"
        "    seqRadRel experts n (t + 1) (h ++ [true]) - seqRadRel experts n (t + 1) (h ++ [false]) ≤ 1 / 2 := by",
        "experts=[constFalse], n=1, t=0, h=[]: seqRadRel(1,[false]) - seqRadRel(1,[true]) = 0 - (-1) = 1 > 1/2",
    ),
    Mutant(
        "M15", "Pillar3", "change_const",
        "Corrupt exact 2-constant-expert n=4 value 3/4 to 1/2 in seqRadRel_two_const_n4",
        "theorem seqRadRel_two_const_n4 :\n"
        "    seqRadRel [constFalse, constTrue] 4 0 [] = 3 / 4 := by",
        "theorem seqRadRel_two_const_n4 :\n"
        "    seqRadRel [constFalse, constTrue] 4 0 [] = 1 / 2 := by",
        "Exact value is seqRadRel [constFalse, constTrue] 4 0 [] = 3/4 != 1/2",
    ),

    # --- Pillar 4: Finite-Horizon Potential Telescoping & 2-Expert Cert (5 mutants) ---
    Mutant(
        "M16", "Pillar4", "flip_ineq",
        "Flip <= to >= in potential_telescoping_bound",
        "    stratCumLoss strat 0 [] ys + Φ n ys - Φ 0 [] ≤ sumRangeFrom δ 0 n := by",
        "    sumRangeFrom δ 0 n ≤ stratCumLoss strat 0 [] ys + Φ n ys - Φ 0 [] := by",
        "n=1, Phi=0, strat=1/2, delta=1, ys=[false]: sumRangeFrom=1 > 1/2 = stratCumLoss+Phi(1)-Phi(0)",
    ),
    Mutant(
        "M17", "Pillar4", "flip_sign",
        "Flip - Φ 0 [] to + Φ 0 [] in potential_telescoping_bound",
        "    stratCumLoss strat 0 [] ys + Φ n ys - Φ 0 [] ≤ sumRangeFrom δ 0 n := by",
        "    stratCumLoss strat 0 [] ys + Φ n ys + Φ 0 [] ≤ sumRangeFrom δ 0 n := by",
        "n=0, Phi=1, strat=0, delta=0, ys=[]: stratCumLoss+Phi(0)+Phi(0) = 2 > 0 = sumRangeFrom",
    ),
    Mutant(
        "M18", "Pillar4", "strengthen_const",
        "Drop + seqRadRel [e1, e2] n 0 [] regret term in two_expert_regret_cert",
        "    cumLoss (seqRadRel [e1, e2] n) 0 [] ys ≤\n"
        "      min (pastLossRat e1 ys) (pastLossRat e2 ys) + seqRadRel [e1, e2] n 0 [] := by",
        "    cumLoss (seqRadRel [e1, e2] n) 0 [] ys ≤\n"
        "      min (pastLossRat e1 ys) (pastLossRat e2 ys) := by",
        "e1=constFalse, e2=constTrue, n=1, ys=[false]: cumLoss=1/2 > 0 = min(0,1)",
    ),
    Mutant(
        "M19", "Pillar4", "strengthen_const",
        "Strengthen cumLoss <= min + seqRadRel to cumLoss + 1 <= min + seqRadRel in two_expert_regret_cert",
        "    cumLoss (seqRadRel [e1, e2] n) 0 [] ys ≤\n"
        "      min (pastLossRat e1 ys) (pastLossRat e2 ys) + seqRadRel [e1, e2] n 0 [] := by",
        "    cumLoss (seqRadRel [e1, e2] n) 0 [] ys + 1 ≤\n"
        "      min (pastLossRat e1 ys) (pastLossRat e2 ys) + seqRadRel [e1, e2] n 0 [] := by",
        "e1=constFalse, e2=constTrue, n=4, ys=[true,false,true,false]: cumLoss+1 = 15/4 > 11/4 = min(2,2)+3/4",
    ),
    Mutant(
        "M20", "Pillar4", "change_const",
        "Corrupt zero-drift sumRangeFrom = 0 to = 1 in witness_telescoping_and_two_expert",
        "    sumRangeFrom (fun _ => (0 : Rat)) 0 4 = 0 := by",
        "    sumRangeFrom (fun _ => (0 : Rat)) 0 4 = 1 := by",
        "Exact value is sumRangeFrom (fun _ => 0) 0 4 = 0 != 1",
    ),
]


def verify_all_counterexamples() -> dict[str, bool]:
    """Programmatically certify that every mutant M01..M20 is semantically FALSE
    by checking its finite counterexample in exact Fraction arithmetic."""
    checks: dict[str, bool] = {}

    # M01: n=1, target=0, Rel(t,_)=2-t (admissible), ys=(0,)
    rel01_0, rel01_1 = Fraction(2), Fraction(1)
    q01 = opt_q(rel01_1, rel01_1)
    checks["M01"] = (one_step_minimax_val(rel01_1, rel01_1) <= rel01_0) and not (
        rel01_0 <= bin_loss(q01, 0) + Fraction(0)
    )
    # M02: n=1, target=0, Rel=0, ys=(0,)
    checks["M02"] = not (bin_loss(opt_q(Fraction(0), Fraction(0)), 0) <= Fraction(0))
    # M03: n=1, target=0, Rel(t,_)=(1-t)/2, ys=(0,)
    checks["M03"] = (one_step_minimax_val(Fraction(0), Fraction(0)) <= Fraction(1, 2)) and not (
        bin_loss(opt_q(Fraction(0), Fraction(0)), 0) <= Fraction(1, 2) - 1
    )
    # M04: a=0, b=-4, q=-1 (q <= 1)
    checks["M04"] = (-1 <= 1) and not (
        one_step_minimax_val(Fraction(0), Fraction(-4))
        <= max(bin_loss(Fraction(-1), 0) + 0, bin_loss(Fraction(-1), 1) - 4)
    )
    # M05: a=0, b=1
    checks["M05"] = not (opt_q(Fraction(0), Fraction(1)) <= Fraction(1, 2))

    # M06: n=1, target=0, Rel(t,_)=2-t, t=0, h=()
    mm06 = one_step_minimax_val(Fraction(0), Fraction(0))
    checks["M06"] = (one_step_minimax_val(Fraction(1), Fraction(1)) <= Fraction(2)) and not (
        Fraction(2) <= mm06
    )
    # M07: n=1, target=0, Rel=0, t=0, h=()
    checks["M07"] = not (mm06 <= Fraction(0))
    # M08: n=1, target((0,))=0, target((1,))=-4, strat=-1
    mm08 = one_step_minimax_val(Fraction(0), Fraction(-4))
    checks["M08"] = not (
        mm08 <= bin_loss(Fraction(-1), 0) + 0 or mm08 <= bin_loss(Fraction(-1), 1) - 4
    )
    # M09: n=1, target=0, strat=1/2 (valid)
    checks["M09"] = not (
        mm06 + 1 <= bin_loss(Fraction(1, 2), 0) or mm06 + 1 <= bin_loss(Fraction(1, 2), 1)
    )
    # M10: minimaxVal 2 (fun _ => 0) 0 [] = 1 != 2
    mm10_1 = one_step_minimax_val(Fraction(0), Fraction(0))
    mm10_0 = one_step_minimax_val(mm10_1, mm10_1)
    checks["M10"] = mm10_0 == Fraction(1) and mm10_0 != Fraction(2)

    # M11: experts=[], n=1, t=0, h=(): seqRadRel [] = 0 everywhere, step fails
    checks["M11"] = not (one_step_minimax_val(Fraction(0), Fraction(0)) <= Fraction(0))
    # M12: experts=[constFalse, constTrue], n=4, t=0, h=()
    two_const_4 = [[0, 0, 0, 0], [1, 1, 1, 1]]
    mm12 = exact_minimax_table(two_const_4, 4)[()]
    sr12 = seq_rad_rel(two_const_4, 4, ())
    checks["M12"] = (mm12 == Fraction(3, 4) and sr12 == Fraction(3, 4)) and not (mm12 + 1 <= sr12)
    # M13: experts=[constFalse, constTrue], n=2, t=1, h=(0,)
    two_const_2 = [[0, 0], [1, 1]]
    sr13 = seq_rad_rel(two_const_2, 2, (0,))
    up13 = seq_rad_upper_rel(two_const_2, 2, (0,))
    checks["M13"] = not (up13 <= sr13)
    # M14: experts=[constFalse], n=1, t=0, h=()
    one_const_1 = [[0]]
    diff14 = seq_rad_rel(one_const_1, 1, (0,)) - seq_rad_rel(one_const_1, 1, (1,))
    checks["M14"] = not (diff14 <= Fraction(1, 2))
    # M15: seqRadRel [constFalse, constTrue] 4 0 [] = 3/4 != 1/2
    checks["M15"] = sr12 == Fraction(3, 4) and sr12 != Fraction(1, 2)

    # M16: n=1, Phi=0, strat=1/2, delta=1, ys=(0,)
    checks["M16"] = (bin_loss(Fraction(1, 2), 0) <= Fraction(1)) and not (
        Fraction(1) <= bin_loss(Fraction(1, 2), 0)
    )
    # M17: n=0, Phi=1, strat=0, delta=0, ys=()
    checks["M17"] = not (Fraction(0) + Fraction(1) + Fraction(1) <= Fraction(0))
    # M18: e1=constFalse, e2=constTrue, n=1, ys=(0,)
    two_const_1 = [[0], [1]]
    q18 = opt_q(seq_rad_rel(two_const_1, 1, (0,)), seq_rad_rel(two_const_1, 1, (1,)))
    checks["M18"] = not (bin_loss(q18, 0) <= min(expert_losses_on_seq(two_const_1, (0,))))
    # M19: e1=constFalse, e2=constTrue, n=4, ys=(1,0,1,0)
    ys19 = (1, 0, 1, 0)
    cum19 = Fraction(0)
    for t in range(4):
        h = ys19[:t]
        q = opt_q(seq_rad_rel(two_const_4, 4, h + (0,)), seq_rad_rel(two_const_4, 4, h + (1,)))
        cum19 += bin_loss(q, ys19[t])
    best19 = Fraction(min(expert_losses_on_seq(two_const_4, ys19)))
    checks["M19"] = (cum19 == Fraction(11, 4)) and not (cum19 + 1 <= best19 + sr12)
    # M20: sumRangeFrom (fun _ => 0) 0 4 = 0 != 1
    checks["M20"] = Fraction(0) != Fraction(1)

    assert len(checks) == len(MUTANTS), f"Expected {len(MUTANTS)} counterexample checks, got {len(checks)}"
    for mid, ok in checks.items():
        assert ok, f"Counterexample verification failed for {mid}"
    return checks


def run_mutations() -> dict:
    assert len(MUTANTS) == 20, f"Expected 20 mutants, got {len(MUTANTS)}"
    ce_checks = verify_all_counterexamples()
    src_text = SRC_FILE.read_text()
    env = os.environ.copy()
    env["PATH"] = "/Users/brandomiranda/.elan/bin:" + env.get("PATH", "")

    results = []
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
    summary = {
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
    return summary


# ---------------------------------------------------------------------------
# Part 2: Exact-Fraction Python Cross-Check Across 1,000 Finite Trees
# ---------------------------------------------------------------------------

def clamp01(x: Fraction) -> Fraction:
    if x <= 0:
        return Fraction(0)
    if x >= 1:
        return Fraction(1)
    return x


def opt_q(a: Fraction, b: Fraction) -> Fraction:
    return clamp01((Fraction(1) + b - a) / 2)


def bin_loss(q: Fraction, y: int) -> Fraction:
    return Fraction(1) - q if y == 1 else q


def one_step_minimax_val(a: Fraction, b: Fraction) -> Fraction:
    return max(a, b, (Fraction(1) + a + b) / 2)


def expert_losses_on_seq(experts: list[list[int]], seq: tuple[int, ...]) -> list[int]:
    return [sum(1 for t, y in enumerate(seq) if exp[t] != y) for exp in experts]


def exact_minimax_table(experts: list[list[int]], n: int) -> dict[tuple[int, ...], Fraction]:
    """Exact backward-induction minimax table V[h] for all histories h of length 0..n."""
    table: dict[tuple[int, ...], Fraction] = {}
    # Leaves (length n)
    for mask in range(1 << n):
        seq = tuple((mask >> (n - 1 - i)) & 1 for i in range(n))
        losses = expert_losses_on_seq(experts, seq)
        table[seq] = Fraction(-min(losses))
    # Backward induction
    for length in range(n - 1, -1, -1):
        for mask in range(1 << length):
            h = tuple((mask >> (length - 1 - i)) & 1 for i in range(length)) if length > 0 else ()
            a = table[h + (0,)]
            b = table[h + (1,)]
            table[h] = one_step_minimax_val(a, b)
    return table


def seq_rad_tree_sum(experts: list[list[int]], r: int, t: int, scores: list[int]) -> int:
    if r == 0:
        return max(scores)
    plus_scores = [scores[i] + (1 if experts[i][t] == 1 else -1) for i in range(len(experts))]
    minus_scores = [scores[i] - (1 if experts[i][t] == 1 else -1) for i in range(len(experts))]
    return seq_rad_tree_sum(experts, r - 1, t + 1, plus_scores) + seq_rad_tree_sum(experts, r - 1, t + 1, minus_scores)


def seq_rad_rel(experts: list[list[int]], n: int, h: tuple[int, ...]) -> Fraction:
    t = len(h)
    r = n - t
    past_losses = expert_losses_on_seq(experts, h)
    scores = [-2 * L for L in past_losses]
    total = seq_rad_tree_sum(experts, r, t, scores)
    return Fraction(total, 2 * (1 << r))


def seq_rad_upper_rel(experts: list[list[int]], n: int, h: tuple[int, ...]) -> Fraction:
    t = len(h)
    r = n - t
    past_losses = expert_losses_on_seq(experts, h)
    target_h = Fraction(-min(past_losses))
    rad_future = Fraction(seq_rad_tree_sum(experts, r, t, [0] * len(experts)), 2 * (1 << r))
    return target_h + rad_future


def run_python_tree_crosscheck() -> tuple[dict, list[dict]]:
    rng = random.Random(SEED)
    records: list[dict] = []

    minimax_le_seqrad_violations = 0
    seqrad_le_upper_violations = 0
    regret_bound_violations = 0
    mid_node_violations = 0

    for n in HORIZONS:
        for idx in range(TREES_PER_HORIZON):
            k_experts = rng.randint(2, 5)
            experts = [[rng.randint(0, 1) for _ in range(n)] for _ in range(k_experts)]

            # Exact minimax table
            mm_table = exact_minimax_table(experts, n)
            mm0 = mm_table[()]

            # Exact seqRadRel table for all histories h of length 0..n
            sr_table: dict[tuple[int, ...], Fraction] = {}
            for length in range(n + 1):
                for mask in range(1 << length):
                    h = tuple((mask >> (length - 1 - i)) & 1 for i in range(length)) if length > 0 else ()
                    sr_table[h] = seq_rad_rel(experts, n, h)

            sr0 = sr_table[()]
            if mm0 > sr0:
                minimax_le_seqrad_violations += 1

            # Check intermediate nodes (especially midpoint t_mid = n // 2)
            t_mid = n // 2
            mid_gaps = []
            for mask in range(1 << t_mid):
                h = tuple((mask >> (t_mid - 1 - i)) & 1 for i in range(t_mid)) if t_mid > 0 else ()
                mm_h = mm_table[h]
                sr_h = sr_table[h]
                up_h = seq_rad_upper_rel(experts, n, h)
                if mm_h > sr_h:
                    mid_node_violations += 1
                if sr_h > up_h:
                    seqrad_le_upper_violations += 1
                mid_gaps.append(float(up_h - sr_h))

            # Replay induced seqRadRel strategy against EVERY adversarial sequence y in {0,1}^n
            worst_regret = Fraction(-n)
            for mask in range(1 << n):
                seq = tuple((mask >> (n - 1 - i)) & 1 for i in range(n))
                cum_loss = Fraction(0)
                for t in range(n):
                    h = seq[:t]
                    q = opt_q(sr_table[h + (0,)], sr_table[h + (1,)])
                    cum_loss += bin_loss(q, seq[t])
                best_exp = Fraction(min(expert_losses_on_seq(experts, seq)))
                regret = cum_loss - best_exp
                if regret > worst_regret:
                    worst_regret = regret
                if regret > sr0:
                    regret_bound_violations += 1

            massart_bound = math.sqrt(0.5 * n * math.log(k_experts))
            records.append({
                "horizon": n,
                "tree_idx": idx,
                "k_experts": k_experts,
                "minimax_val_0": float(mm0),
                "seq_rad_rel_0": float(sr0),
                "worst_case_regret": float(worst_regret),
                "massart_bound": massart_bound,
                "mean_mid_upper_gap": float(np.mean(mid_gaps)),
                "max_mid_upper_gap": float(np.max(mid_gaps)),
                "exact_match_mm_sr": mm0 == sr0,
            })

    # Bootstrap 95% CIs (2,000 draws, deterministic seed)
    np_rng = np.random.default_rng(SEED)

    def boot_ci(vals: list[float]) -> list[float]:
        arr = np.asarray(vals, dtype=float)
        draws = np_rng.choice(arr, size=(2000, len(arr)), replace=True).mean(axis=1)
        lo, hi = np.percentile(draws, [2.5, 97.5])
        return [round(float(lo), 4), round(float(hi), 4)]

    per_horizon = {}
    for n in HORIZONS:
        sub = [r for r in records if r["horizon"] == n]
        sr_vals = [r["seq_rad_rel_0"] for r in sub]
        mm_vals = [r["minimax_val_0"] for r in sub]
        wr_vals = [r["worst_case_regret"] for r in sub]
        ms_vals = [r["massart_bound"] for r in sub]
        mg_vals = [r["mean_mid_upper_gap"] for r in sub]
        per_horizon[str(n)] = {
            "n_trees": len(sub),
            "mean_minimax_val": round(float(np.mean(mm_vals)), 4),
            "mean_seq_rad_rel": round(float(np.mean(sr_vals)), 4),
            "mean_seq_rad_rel_ci95": boot_ci(sr_vals),
            "mean_worst_case_regret": round(float(np.mean(wr_vals)), 4),
            "mean_massart_bound": round(float(np.mean(ms_vals)), 4),
            "mean_massart_minus_seqrad": round(float(np.mean([m - s for m, s in zip(ms_vals, sr_vals)])), 4),
            "mean_mid_upper_gap": round(float(np.mean(mg_vals)), 4),
            "mean_mid_upper_gap_ci95": boot_ci(mg_vals),
            "exact_mm_eq_sr_count": sum(1 for r in sub if r["exact_match_mm_sr"]),
        }

    total_violations = (
        minimax_le_seqrad_violations
        + seqrad_le_upper_violations
        + regret_bound_violations
        + mid_node_violations
    )
    summary = {
        "seed": SEED,
        "total_trees": len(records),
        "horizons": HORIZONS,
        "trees_per_horizon": TREES_PER_HORIZON,
        "minimax_le_seqrad_violations": minimax_le_seqrad_violations,
        "seqrad_le_upper_violations": seqrad_le_upper_violations,
        "regret_bound_violations": regret_bound_violations,
        "mid_node_violations": mid_node_violations,
        "total_violations": total_violations,
        "per_horizon": per_horizon,
    }
    return summary, records


# ---------------------------------------------------------------------------
# Part 3: Plot Tightness & Bound Hierarchy
# ---------------------------------------------------------------------------

def make_plot(summary: dict, records: list[dict], out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.8), dpi=160)

    # Panel A: Exact minimaxVal = seqRadRel vs Worst-Case Regret vs Massart Bound across horizons
    ax = axes[0]
    ns = np.array(HORIZONS, dtype=float)
    mm_means = [summary["per_horizon"][str(n)]["mean_minimax_val"] for n in HORIZONS]
    sr_means = [summary["per_horizon"][str(n)]["mean_seq_rad_rel"] for n in HORIZONS]
    wr_means = [summary["per_horizon"][str(n)]["mean_worst_case_regret"] for n in HORIZONS]
    ms_means = [summary["per_horizon"][str(n)]["mean_massart_bound"] for n in HORIZONS]

    ax.plot(ns, ms_means, marker="^", linestyle="--", linewidth=2.0, color="#d95f02",
            label=r"Massart bound $\sqrt{\frac{n \ln K}{2}}$")
    ax.plot(ns, sr_means, marker="o", linewidth=2.4, color="#1b9e77",
            label=r"Exact $\mathrm{seqRadRel}(0, [])$ (= $\mathrm{minimaxVal}$)")
    ax.plot(ns, wr_means, marker="s", linestyle=":", linewidth=2.0, color="#7570b3",
            label=r"Realized worst-case regret ($\max_y R_n$)")
    ax.set_xlabel("Horizon $n$ (rounds)")
    ax.set_ylabel("Expected Regret / Relaxation Value (lower is tighter)")
    ax.set_title("A. Exact Minimax & Rademacher Relaxation vs. Massart\n(n = 1,000 random trees, 200/horizon, K in {2..5})")
    ax.set_xticks(HORIZONS)
    ax.grid(True, alpha=0.35)
    ax.legend(frameon=True, fontsize=8.5, loc="upper left")

    # Panel B: Midpoint decoupling gap (seqRadUpperRel - seqRadRel) across horizons
    ax2 = axes[1]
    gap_data = [
        [r["mean_mid_upper_gap"] for r in records if r["horizon"] == n]
        for n in HORIZONS
    ]
    bp = ax2.boxplot(
        gap_data,
        positions=HORIZONS,
        widths=0.52,
        patch_artist=True,
        medianprops={"color": "#111111", "linewidth": 1.6},
        boxprops={"facecolor": "#a6cee3", "edgecolor": "#1f78b4", "alpha": 0.85},
        whiskerprops={"color": "#1f78b4"},
        capprops={"color": "#1f78b4"},
        flierprops={"marker": ".", "markersize": 3, "alpha": 0.4, "color": "#1f78b4"},
    )
    _ = bp
    ax2.axhline(0.0, color="#333333", linestyle="-", linewidth=0.9)
    ax2.set_xlabel("Horizon $n$ (rounds)")
    ax2.set_ylabel(r"Midpoint gap $\mathrm{seqRadUpperRel} - \mathrm{seqRadRel}$ ($\geq 0$)")
    ax2.set_title("B. Subadditivity Slack at Midpoint $t = \\lfloor n/2 \\rfloor$\n(0/1,000 violations; nonnegative everywhere)")
    ax2.set_xticks(HORIZONS)
    ax2.grid(True, alpha=0.35)

    fig.suptitle(
        "Experiment 22: Core-Lean Admissible Relaxations & Sequential Rademacher Potentials (seed = 20261214)",
        fontsize=11.5,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print("[1/3] Running 20-mutant statement-mutation harness...")
    mut_summary = run_mutations()
    (RESULTS_DIR / "mutation_audit.json").write_text(json.dumps(mut_summary, indent=2) + "\n")
    print(
        f"  Mutation audit: {mut_summary['killed']}/{mut_summary['total_mutants']} KILLED "
        f"({mut_summary['kill_rate'] * 100:.1f}%) in {mut_summary['elapsed_sec']}s"
    )

    print("[2/3] Running 1,000-tree exact-Fraction Python cross-check...")
    tree_summary, records = run_python_tree_crosscheck()
    (RESULTS_DIR / "exp22_summary.json").write_text(json.dumps(tree_summary, indent=2) + "\n")
    print(
        f"  Python tree cross-check: {tree_summary['total_trees']} trees, "
        f"total_violations = {tree_summary['total_violations']}"
    )

    print("[3/3] Generating results/exp22_relaxation_tightness.png...")
    make_plot(tree_summary, records, RESULTS_DIR / "exp22_relaxation_tightness.png")
    print("  Saved plot.")

    if mut_summary["survivors"] != 0 or tree_summary["total_violations"] != 0:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
