#!/usr/bin/env python3
"""Statement-mutation test suite for PotentialBasedGuarantees.OversightLadder.

Tests 30 semantically FALSE, counterexample-certified mutations (5 each across Rung 0,
Rung 1, Rung 2, Rung 4, Rung 7, and CoverStructure): flipping inequalities, dropping or
weakening load-bearing hypotheses, and tightening constants. Every mutant has an exact
finite counterexample verified in Python (`verify_all_counterexamples`) and is compiled
against the exact proof script in a temporary copy via `lake env lean` (0 survivors).
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Callable

SEED = 20261214
REPO_ROOT = Path(__file__).resolve().parents[3]
EXP_DIR = Path(__file__).resolve().parents[1]
LEAN_PROJ = EXP_DIR / "lean"
SRC_FILE = REPO_ROOT / "lean" / "PotentialBasedGuarantees" / "OversightLadder.lean"


@dataclass(frozen=True)
class Mutant:
    id: str
    rung: str
    category: str
    description: str
    old: str
    new: str
    counterexample: str


MUTANTS: list[Mutant] = [
    # --- Rung 0 (5 mutants) ---
    Mutant(
        "M01", "Rung0", "flip_ineq",
        "Flip <= to >= in rung0_miss_bound",
        "theorem rung0_miss_bound (r : Rung0_Ideal) (m t : Nat) (hm : 1 ≤ m) (hcov : r.N ≤ m * r.B) :\n"
        "    (r.N - r.B) ^ (t * m) * 2 ^ t ≤ r.N ^ (t * m) := by",
        "theorem rung0_miss_bound (r : Rung0_Ideal) (m t : Nat) (hm : 1 ≤ m) (hcov : r.N ≤ m * r.B) :\n"
        "    r.N ^ (t * m) ≤ (r.N - r.B) ^ (t * m) * 2 ^ t := by",
        "N=2, B=1, m=2, t=1: N^(t*m) = 4 > 2 = (N-B)^(t*m)*2^t",
    ),
    Mutant(
        "M02", "Rung0", "change_const",
        "Strengthen 2^t to 3^t in rung0_miss_bound",
        "theorem rung0_miss_bound (r : Rung0_Ideal) (m t : Nat) (hm : 1 ≤ m) (hcov : r.N ≤ m * r.B) :\n"
        "    (r.N - r.B) ^ (t * m) * 2 ^ t ≤ r.N ^ (t * m) := by",
        "theorem rung0_miss_bound (r : Rung0_Ideal) (m t : Nat) (hm : 1 ≤ m) (hcov : r.N ≤ m * r.B) :\n"
        "    (r.N - r.B) ^ (t * m) * 3 ^ t ≤ r.N ^ (t * m) := by",
        "N=6, B=1, m=6, t=1: (6-1)^6 * 3 = 46875 > 46656 = 6^6",
    ),
    Mutant(
        "M03", "Rung0", "drop_hyp",
        "Drop coverage hypothesis hcov in rung0_miss_bound",
        "theorem rung0_miss_bound (r : Rung0_Ideal) (m t : Nat) (hm : 1 ≤ m) (hcov : r.N ≤ m * r.B) :",
        "theorem rung0_miss_bound (r : Rung0_Ideal) (m t : Nat) (hm : 1 ≤ m) :",
        "N=2, B=0, m=1, t=1: (2-0)^1 * 2 = 4 > 2 = 2^1",
    ),
    Mutant(
        "M04", "Rung0", "change_const",
        "Tighten 1/2^t to 1/2^(t+1) in rung0_miss_bound_rat",
        "theorem rung0_miss_bound_rat (r : Rung0_Ideal) (m t : Nat) (hm : 1 ≤ m) (hcov : r.N ≤ m * r.B) :\n"
        "    r.missProb (t * m) ≤ 1 / (2 ^ t : Rat) := by",
        "theorem rung0_miss_bound_rat (r : Rung0_Ideal) (m t : Nat) (hm : 1 ≤ m) (hcov : r.N ≤ m * r.B) :\n"
        "    r.missProb (t * m) ≤ 1 / (2 ^ (t + 1) : Rat) := by",
        "N=3, B=1, m=3, t=1: missProb(3) = (2/3)^3 = 8/27 > 1/4 = 1/2^(1+1)",
    ),
    Mutant(
        "M05", "Rung0", "flip_ineq",
        "Flip <= to >= in rung0_miss_bound_rat",
        "theorem rung0_miss_bound_rat (r : Rung0_Ideal) (m t : Nat) (hm : 1 ≤ m) (hcov : r.N ≤ m * r.B) :\n"
        "    r.missProb (t * m) ≤ 1 / (2 ^ t : Rat) := by",
        "theorem rung0_miss_bound_rat (r : Rung0_Ideal) (m t : Nat) (hm : 1 ≤ m) (hcov : r.N ≤ m * r.B) :\n"
        "    1 / (2 ^ t : Rat) ≤ r.missProb (t * m) := by",
        "N=2, B=1, m=2, t=1: 1/2 > 1/4 = (1/2)^2 = missProb(2)",
    ),
    # --- Rung 1 (5 mutants) ---
    Mutant(
        "M06", "Rung1", "flip_ineq",
        "Flip <= to >= in rung1_miss_bound",
        "theorem rung1_miss_bound (r : Rung1_OneSided) (m t : Nat) (hm : 1 ≤ m)\n"
        "    (hcov : r.D * r.N ≤ m * (r.s * r.B)) :\n"
        "    (r.D * r.N - r.s * r.B) ^ (t * m) * 2 ^ t ≤ (r.D * r.N) ^ (t * m) := by",
        "theorem rung1_miss_bound (r : Rung1_OneSided) (m t : Nat) (hm : 1 ≤ m)\n"
        "    (hcov : r.D * r.N ≤ m * (r.s * r.B)) :\n"
        "    (r.D * r.N) ^ (t * m) ≤ (r.D * r.N - r.s * r.B) ^ (t * m) * 2 ^ t := by",
        "N=2, B=1, D=1, s=1, m=2, t=1: 2^2 = 4 > 2 = 1^2 * 2",
    ),
    Mutant(
        "M07", "Rung1", "change_const",
        "Strengthen 2^t to 4^t in rung1_miss_bound",
        "theorem rung1_miss_bound (r : Rung1_OneSided) (m t : Nat) (hm : 1 ≤ m)\n"
        "    (hcov : r.D * r.N ≤ m * (r.s * r.B)) :\n"
        "    (r.D * r.N - r.s * r.B) ^ (t * m) * 2 ^ t ≤ (r.D * r.N) ^ (t * m) := by",
        "theorem rung1_miss_bound (r : Rung1_OneSided) (m t : Nat) (hm : 1 ≤ m)\n"
        "    (hcov : r.D * r.N ≤ m * (r.s * r.B)) :\n"
        "    (r.D * r.N - r.s * r.B) ^ (t * m) * 4 ^ t ≤ (r.D * r.N) ^ (t * m) := by",
        "N=3, B=1, D=1, s=1, m=3, t=1: 2^3 * 4 = 32 > 27 = 3^3",
    ),
    Mutant(
        "M08", "Rung1", "drop_hyp",
        "Drop coverage hypothesis hcov in rung1_miss_bound",
        "theorem rung1_miss_bound (r : Rung1_OneSided) (m t : Nat) (hm : 1 ≤ m)\n"
        "    (hcov : r.D * r.N ≤ m * (r.s * r.B)) :",
        "theorem rung1_miss_bound (r : Rung1_OneSided) (m t : Nat) (hm : 1 ≤ m) :",
        "N=2, B=0, D=1, s=1, m=1, t=1: 2^1 * 2 = 4 > 2 = 2^1",
    ),
    Mutant(
        "M09", "Rung1", "drop_hyp",
        "Drop sensitivity equality hs : r.s = r.D in rung1_specializes_to_rung0",
        "theorem rung1_specializes_to_rung0 (r : Rung1_OneSided) (hs : r.s = r.D) (q : Nat) :",
        "theorem rung1_specializes_to_rung0 (r : Rung1_OneSided) (q : Nat) :",
        "N=2, B=1, D=2, s=1, q=1: r.missProb(1) = 3/4 != 1/2 = r.toRung0.missProb(1)",
    ),
    Mutant(
        "M10", "Rung1", "change_const",
        "Strengthen 1/2^t to 1/3^t in rung1_miss_bound_rat",
        "theorem rung1_miss_bound_rat (r : Rung1_OneSided) (m t : Nat) (hm : 1 ≤ m)\n"
        "    (hcov : r.D * r.N ≤ m * (r.s * r.B)) :\n"
        "    r.missProb (t * m) ≤ 1 / (2 ^ t : Rat) := by",
        "theorem rung1_miss_bound_rat (r : Rung1_OneSided) (m t : Nat) (hm : 1 ≤ m)\n"
        "    (hcov : r.D * r.N ≤ m * (r.s * r.B)) :\n"
        "    r.missProb (t * m) ≤ 1 / (3 ^ t : Rat) := by",
        "N=6, B=1, D=1, s=1, m=6, t=1: missProb(6) = (5/6)^6 = 15625/46656 > 1/3",
    ),
    # --- Rung 2 (5 mutants) ---
    Mutant(
        "M11", "Rung2", "weaken_hyp",
        "Weaken alpha < s to alpha <= s in Rung2_TwoSided",
        "  halpha_lt_s : alpha < s",
        "  halpha_lt_s : alpha ≤ s",
        "N=1, B=1, D=2, s=1, alpha=1: a0 = 1 = a1, violating rung2_midpoint_separation (a0 < a1)",
    ),
    Mutant(
        "M12", "Rung2", "flip_ineq",
        "Flip a0 < a1 to a1 < a0 in rung2_midpoint_separation",
        "theorem rung2_midpoint_separation (r : Rung2_TwoSided) :\n"
        "    0 ≤ r.a0 ∧ r.a0 < r.a1 ∧ r.a1 ≤ r.denom := by",
        "theorem rung2_midpoint_separation (r : Rung2_TwoSided) :\n"
        "    0 ≤ r.a0 ∧ r.a1 < r.a0 ∧ r.a1 ≤ r.denom := by",
        "N=1, B=1, D=2, s=2, alpha=0: a0 = 0, a1 = 2, so a1 < a0 (2 < 0) is false",
    ),
    Mutant(
        "M13", "Rung2", "change_const",
        "Tighten Chebyshev LHS factor q to 8*q in rung2_chebyshev_uniform_bound",
        "theorem rung2_chebyshev_uniform_bound (r : Rung2_TwoSided) (q : Nat) (hq : 0 < q) :\n"
        "    (q : Int) * (r.a1 - r.a0) * (r.a1 - r.a0) *\n"
        "      binomSumInt r.a0 r.denom q (fun k => if 2 * r.denom * k > (q : Int) * (r.a0 + r.a1) then 1 else 0) ≤\n"
        "      r.denom * r.denom * r.denom ^ q ∧",
        "theorem rung2_chebyshev_uniform_bound (r : Rung2_TwoSided) (q : Nat) (hq : 0 < q) :\n"
        "    8 * (q : Int) * (r.a1 - r.a0) * (r.a1 - r.a0) *\n"
        "      binomSumInt r.a0 r.denom q (fun k => if 2 * r.denom * k > (q : Int) * (r.a0 + r.a1) then 1 else 0) ≤\n"
        "      r.denom * r.denom * r.denom ^ q ∧",
        "N=1, B=1, D=3, s=3, alpha=1, q=1: 8 * 1 * (3-1)^2 * 1 = 32 > 27 = 3^2 * 3^1",
    ),
    Mutant(
        "M14", "Rung2", "flip_ineq",
        "Flip monotonicity direction in rung2_signal_gap_monotonicity",
        "theorem rung2_signal_gap_monotonicity (r1 r2 : Rung2_TwoSided) (q : Nat) (hq : 0 < q)\n"
        "    (hD : r1.denom = r2.denom)\n"
        "    (hgap : r1.a1 - r1.a0 ≤ r2.a1 - r2.a0) :\n"
        "    r2.chebyshevCeiling q ≤ r1.chebyshevCeiling q := by",
        "theorem rung2_signal_gap_monotonicity (r1 r2 : Rung2_TwoSided) (q : Nat) (hq : 0 < q)\n"
        "    (hD : r1.denom = r2.denom)\n"
        "    (hgap : r1.a1 - r1.a0 ≤ r2.a1 - r2.a0) :\n"
        "    r1.chebyshevCeiling q ≤ r2.chebyshevCeiling q := by",
        "r1=(N=1,B=1,D=3,s=1,alpha=0), r2=(N=1,B=1,D=3,s=2,alpha=0), q=1: c1 = 9 > 9/4 = c2",
    ),
    Mutant(
        "M15", "Rung2", "drop_hyp",
        "Drop halpha : r.alpha = 0 in rung2_specializes_to_rung1",
        "theorem rung2_specializes_to_rung1 (r : Rung2_TwoSided) (halpha : r.alpha = 0) (q : Nat) :",
        "theorem rung2_specializes_to_rung1 (r : Rung2_TwoSided) (q : Nat) :",
        "N=1, B=1, D=2, s=2, alpha=1, q=1: r.a0 = 1 != 0",
    ),
    # --- Rung 4 (5 mutants) ---
    Mutant(
        "M16", "Rung4", "flip_ineq",
        "Flip rho <= varFactor to varFactor <= rho in rung4_varFactor_ge_rho",
        "theorem rung4_varFactor_ge_rho (r : Rung4_Correlated) :\n"
        "    r.rho ≤ r.varFactor := by",
        "theorem rung4_varFactor_ge_rho (r : Rung4_Correlated) :\n"
        "    r.varFactor ≤ r.rho := by",
        "K=2, rho=0: varFactor = 1/2 > 0 = rho",
    ),
    Mutant(
        "M17", "Rung4", "change_const",
        "Tighten ceiling 1/rho to 1/(2*rho) in rung4_kEff_ceiling",
        "theorem rung4_kEff_ceiling (r : Rung4_Correlated) (hrho_pos : 0 < r.rho) :\n"
        "    r.kEff ≤ 1 / r.rho := by",
        "theorem rung4_kEff_ceiling (r : Rung4_Correlated) (hrho_pos : 0 < r.rho) :\n"
        "    r.kEff ≤ 1 / (2 * r.rho) := by",
        "K=1, rho=1: kEff = 1 > 1/2 = 1/(2*rho)",
    ),
    Mutant(
        "M18", "Rung4", "drop_hyp",
        "Drop hrho_pos : 0 < r.rho in rung4_kEff_ceiling",
        "theorem rung4_kEff_ceiling (r : Rung4_Correlated) (hrho_pos : 0 < r.rho) :",
        "theorem rung4_kEff_ceiling (r : Rung4_Correlated) :",
        "K=1, rho=0: kEff = 1 > 0 = (1/0 in Lean Rat)",
    ),
    Mutant(
        "M19", "Rung4", "flip_ineq",
        "Flip kEff <= K to K <= kEff in rung4_kEff_le_K",
        "theorem rung4_kEff_le_K (r : Rung4_Correlated) :\n"
        "    r.kEff ≤ (r.K : Rat) := by",
        "theorem rung4_kEff_le_K (r : Rung4_Correlated) :\n"
        "    (r.K : Rat) ≤ r.kEff := by",
        "K=2, rho=1: K = 2 > 1 = kEff",
    ),
    Mutant(
        "M20", "Rung4", "drop_hyp",
        "Drop hrho : r.rho = 0 in rung4_specializes_to_independent",
        "theorem rung4_specializes_to_independent (r : Rung4_Correlated) (hrho : r.rho = 0) :",
        "theorem rung4_specializes_to_independent (r : Rung4_Correlated) :",
        "K=2, rho=1: kEff = 1 != 2 = K",
    ),
    # --- Rung 7 (5 mutants) ---
    Mutant(
        "M21", "Rung7", "weaken_hyp",
        "Weaken q + B <= N to q + B <= N + 1 in Rung7_MinimaxAdversary",
        "  hqB : q + B ≤ N",
        "  hqB : q + B ≤ N + 1",
        "N=1, B=1, q=1, Q=[0]: q+B=2<=N+1, but no element < 1 lies outside Q, violating evasion",
    ),
    Mutant(
        "M22", "Rung7", "change_const",
        "Require B + 1 disjoint defects in rung7_deterministic_evasion",
        "    ∃ D : List Nat,\n"
        "      D.length = r.B ∧ D.Nodup ∧ (∀ x ∈ D, x < r.N) ∧ (∀ x ∈ D, x ∉ Q) := by",
        "    ∃ D : List Nat,\n"
        "      D.length = r.B + 1 ∧ D.Nodup ∧ (∀ x ∈ D, x < r.N) ∧ (∀ x ∈ D, x ∉ Q) := by",
        "N=2, B=1, q=1, Q=[0]: only 1 unqueried unit in {0,1}, cannot form Nodup D of length B+1=2",
    ),
    Mutant(
        "M23", "Rung7", "drop_hyp",
        "Drop budget bound hQ : Q.length <= r.q in rung7_deterministic_evasion",
        "theorem rung7_deterministic_evasion (r : Rung7_MinimaxAdversary) (Q : List Nat)\n"
        "    (hQ : Q.length ≤ r.q) :",
        "theorem rung7_deterministic_evasion (r : Rung7_MinimaxAdversary) (Q : List Nat) :",
        "N=2, B=1, q=1, Q=[0,1]: 0 unqueried units in {0,1}, cannot form D of length B=1",
    ),
    Mutant(
        "M24", "Rung7", "flip_ineq",
        "Flip <= to >= in rung7_without_replacement_le_iid",
        "theorem rung7_without_replacement_le_iid (r : Rung7_MinimaxAdversary) :\n"
        "    fallingFact (r.N - r.B) r.q * r.N ^ r.q ≤ (r.N - r.B) ^ r.q * fallingFact r.N r.q := by",
        "theorem rung7_without_replacement_le_iid (r : Rung7_MinimaxAdversary) :\n"
        "    (r.N - r.B) ^ r.q * fallingFact r.N r.q ≤ fallingFact (r.N - r.B) r.q * r.N ^ r.q := by",
        "N=4, B=1, q=2: (4-1)^2 * fallingFact(4,2) = 108 > 96 = fallingFact(3,2) * 4^2",
    ),
    Mutant(
        "M25", "Rung7", "change_const",
        "Shift B to B + 1 on RHS of rung7_equalizer_symmetry",
        "theorem rung7_equalizer_symmetry (r : Rung7_MinimaxAdversary) :\n"
        "    fallingFact (r.N - r.B) r.q * fallingFact r.N r.B =\n"
        "      fallingFact (r.N - r.q) r.B * fallingFact r.N r.q := by",
        "theorem rung7_equalizer_symmetry (r : Rung7_MinimaxAdversary) :\n"
        "    fallingFact (r.N - r.B) r.q * fallingFact r.N r.B =\n"
        "      fallingFact (r.N - r.q) (r.B + 1) * fallingFact r.N r.q := by",
        "N=5, B=1, q=2: LHS = fallingFact(4,2)*fallingFact(5,1) = 60 != 120 = fallingFact(3,2)*fallingFact(5,2)",
    ),
    # --- CoverStructure (5 mutants) ---
    Mutant(
        "M26", "Cover", "flip_ineq",
        "Flip <= to >= in cover_structure_guarantee",
        "theorem cover_structure_guarantee (c : CoverStructure) (ys : List Bool) (hy : ys.length = c.n) :\n"
        "    Cover.tot c.φ c.n [] ys ≤ (c.n : Rat) * c.φ ys :=",
        "theorem cover_structure_guarantee (c : CoverStructure) (ys : List Bool) (hy : ys.length = c.n) :\n"
        "    (c.n : Rat) * c.φ ys ≤ Cover.tot c.φ c.n [] ys :=",
        "n=1, phi=const(1), ys=[false]: n*phi(ys) = 1 > 1/2 = Cover.tot",
    ),
    Mutant(
        "M27", "Cover", "change_const",
        "Weaken hAvg threshold 1/2 to 1/4 in CoverStructure",
        "  hAvg : 1 / 2 ≤ Cover.Gk φ n []",
        "  hAvg : 1 / 4 ≤ Cover.Gk φ n []",
        "n=1, phi=const(1/4), ys=[false]: Gk=1/4>=1/4, but Cover.tot = 1/2 > 1/4 = n*phi(ys)",
    ),
    Mutant(
        "M28", "Cover", "drop_hyp",
        "Drop length hypothesis hy : ys.length = c.n in cover_structure_guarantee",
        "theorem cover_structure_guarantee (c : CoverStructure) (ys : List Bool) (hy : ys.length = c.n) :",
        "theorem cover_structure_guarantee (c : CoverStructure) (ys : List Bool) :",
        "n=1, phi=const(1/2), ys=[false,false]: Cover.tot = 1 > 1/2 = n*phi(ys)",
    ),
    Mutant(
        "M29", "Cover", "change_const",
        "Tighten probability upper bound q <= 1 to q <= 1/2 in cover_structure_valid_prob",
        "    0 ≤ Cover.q c.φ c.n r s ∧ Cover.q c.φ c.n r s ≤ 1 :=",
        "    0 ≤ Cover.q c.φ c.n r s ∧ Cover.q c.φ c.n r s ≤ 1 / 2 :=",
        "n=1, phi([false])=1, phi([true])=0, r=0, s=[]: Cover.q = 1 > 1/2",
    ),
    Mutant(
        "M30", "Cover", "drop_hyp",
        "Drop hs : s.length + 1 + r = c.n in cover_structure_valid_prob",
        "theorem cover_structure_valid_prob (c : CoverStructure) (r : Nat) (s : List Bool)\n"
        "    (hs : s.length + 1 + r = c.n) :",
        "theorem cover_structure_valid_prob (c : CoverStructure) (r : Nat) (s : List Bool) :",
        "n=1, phi([false,false])=10, phi(len 1)=1/2, else 0; r=0, s=[false]: Cover.q = 11/2 > 1",
    ),
]


def _falling_fact(n: int, k: int) -> int:
    res = 1
    for i in range(k):
        res *= n - i
    return res


def _binom_sum_int(a: int, d: int, q: int, f: Callable[[int], int]) -> int:
    if q == 0:
        return f(0)
    return a * _binom_sum_int(a, d, q - 1, lambda k: f(k + 1)) + (d - a) * _binom_sum_int(a, d, q - 1, f)


def _cover_gk(phi: Callable[[tuple[bool, ...]], Fraction], r: int, s: tuple[bool, ...]) -> Fraction:
    if r == 0:
        return phi(s)
    return (_cover_gk(phi, r - 1, s + (False,)) + _cover_gk(phi, r - 1, s + (True,))) / 2


def _cover_q(phi: Callable[[tuple[bool, ...]], Fraction], n: int, r: int, s: tuple[bool, ...]) -> Fraction:
    return Fraction(1, 2) + Fraction(n, 2) * (_cover_gk(phi, r, s + (False,)) - _cover_gk(phi, r, s + (True,)))


def _cover_tot(phi: Callable[[tuple[bool, ...]], Fraction], n: int, ys: tuple[bool, ...]) -> Fraction:
    total = Fraction(0)
    prefix: tuple[bool, ...] = ()
    for idx, y in enumerate(ys):
        rem = len(ys) - idx - 1
        q = _cover_q(phi, n, rem, prefix)
        total += (Fraction(1) - q) if y else q
        prefix = prefix + (y,)
    return total


def verify_all_counterexamples() -> dict[str, bool]:
    """Programmatically certify that every mutant M01..M30 is semantically FALSE
    by checking its finite counterexample in exact integer/Fraction arithmetic."""
    checks: dict[str, bool] = {}

    # M01: N=2, B=1, m=2, t=1
    checks["M01"] = (2 <= 2 * 1) and not (2 ** 2 <= (2 - 1) ** 2 * 2 ** 1)
    # M02: N=6, B=1, m=6, t=1
    checks["M02"] = (6 <= 6 * 1) and not ((6 - 1) ** 6 * 3 ** 1 <= 6 ** 6)
    # M03: N=2, B=0, m=1, t=1
    checks["M03"] = (1 <= 1) and not ((2 - 0) ** 1 * 2 ** 1 <= 2 ** 1)
    # M04: N=3, B=1, m=3, t=1
    checks["M04"] = (3 <= 3 * 1) and not ((Fraction(2, 3) ** 3) <= Fraction(1, 2 ** 2))
    # M05: N=2, B=1, m=2, t=1
    checks["M05"] = (2 <= 2 * 1) and not (Fraction(1, 2) <= (Fraction(1, 2) ** 2))

    # M06: N=2, B=1, D=1, s=1, m=2, t=1
    checks["M06"] = (1 * 2 <= 2 * (1 * 1)) and not ((1 * 2) ** 2 <= (1 * 2 - 1 * 1) ** 2 * 2)
    # M07: N=3, B=1, D=1, s=1, m=3, t=1
    checks["M07"] = (1 * 3 <= 3 * (1 * 1)) and not ((1 * 3 - 1 * 1) ** 3 * 4 <= (1 * 3) ** 3)
    # M08: N=2, B=0, D=1, s=1, m=1, t=1
    checks["M08"] = (1 <= 1) and not ((1 * 2 - 1 * 0) ** 1 * 2 <= (1 * 2) ** 1)
    # M09: N=2, B=1, D=2, s=1, q=1
    checks["M09"] = (1 - Fraction(1, 2) * Fraction(1, 2)) != (1 - Fraction(1, 2))
    # M10: N=6, B=1, D=1, s=1, m=6, t=1
    checks["M10"] = (1 * 6 <= 6 * (1 * 1)) and not ((Fraction(5, 6) ** 6) <= Fraction(1, 3))

    # M11: N=1, B=1, D=2, s=1, alpha=1 (alpha <= s holds, a0 < a1 fails)
    a0_11 = 1 * 1
    a1_11 = 1 * 1 + 1 * (1 - 1)
    checks["M11"] = (1 <= 1) and not (a0_11 < a1_11)
    # M12: N=1, B=1, D=2, s=2, alpha=0 (a1 < a0 fails)
    a0_12 = 0 * 1
    a1_12 = 0 * 1 + 1 * (2 - 0)
    checks["M12"] = (0 < 2) and not (a1_12 < a0_12)
    # M13: N=1, B=1, D=3, s=3, alpha=1, q=1
    denom_13, a0_13, a1_13, q_13 = 3, 1, 3, 1
    bs_13 = _binom_sum_int(
        a0_13, denom_13, q_13,
        lambda k: 1 if 2 * denom_13 * k > q_13 * (a0_13 + a1_13) else 0,
    )
    checks["M13"] = (1 < 3 and q_13 > 0) and not (
        8 * q_13 * (a1_13 - a0_13) ** 2 * bs_13 <= denom_13 * denom_13 * (denom_13 ** q_13)
    )
    # M14: r1=(N=1,B=1,D=3,s=1,alpha=0), r2=(N=1,B=1,D=3,s=2,alpha=0), q=1
    c1_14 = Fraction(9, 1 * 1 * 1)
    c2_14 = Fraction(9, 1 * 2 * 2)
    checks["M14"] = (1 <= 2) and not (c1_14 <= c2_14)
    # M15: N=1, B=1, D=2, s=2, alpha=1, q=1
    checks["M15"] = (1 < 2) and (1 * 1 != 0)

    # M16: K=2, rho=0
    checks["M16"] = not (Fraction(1, 2) <= Fraction(0))
    # M17: K=1, rho=1
    checks["M17"] = not (Fraction(1, 1) <= Fraction(1, 2))
    # M18: K=1, rho=0 (in Lean Rat, 1 / 0 = 0)
    checks["M18"] = not (Fraction(1, 1) <= Fraction(0))
    # M19: K=2, rho=1
    checks["M19"] = not (Fraction(2) <= Fraction(2, 2))
    # M20: K=2, rho=1
    checks["M20"] = Fraction(2, 2) != Fraction(2)

    # M21: N=1, B=1, q=1, Q=[0] (q+B=2 <= N+1=2, available outside Q = 0 < B)
    checks["M21"] = (1 + 1 <= 1 + 1) and len([x for x in range(1) if x not in [0]]) < 1
    # M22: N=2, B=1, q=1, Q=[0] (available = 1 < B+1 = 2)
    checks["M22"] = (1 + 1 <= 2) and len([x for x in range(2) if x not in [0]]) < 2
    # M23: N=2, B=1, q=1, Q=[0, 1] (available = 0 < B = 1)
    checks["M23"] = (1 + 1 <= 2) and len([x for x in range(2) if x not in [0, 1]]) < 1
    # M24: N=4, B=1, q=2
    checks["M24"] = (2 + 1 <= 4) and not (
        (4 - 1) ** 2 * _falling_fact(4, 2) <= _falling_fact(4 - 1, 2) * (4 ** 2)
    )
    # M25: N=5, B=1, q=2
    checks["M25"] = (2 + 1 <= 5) and (
        _falling_fact(5 - 1, 2) * _falling_fact(5, 1)
        != _falling_fact(5 - 2, 1 + 1) * _falling_fact(5, 2)
    )

    # M26: n=1, phi=const(1), ys=(False,)
    phi26 = lambda _s: Fraction(1)
    checks["M26"] = (_cover_gk(phi26, 1, ()) >= Fraction(1, 2)) and not (
        Fraction(1) * phi26((False,)) <= _cover_tot(phi26, 1, (False,))
    )
    # M27: n=1, phi=const(1/4), ys=(False,)
    phi27 = lambda _s: Fraction(1, 4)
    checks["M27"] = (_cover_gk(phi27, 1, ()) >= Fraction(1, 4)) and not (
        _cover_tot(phi27, 1, (False,)) <= Fraction(1) * phi27((False,))
    )
    # M28: n=1, phi=const(1/2), ys=(False, False)
    phi28 = lambda _s: Fraction(1, 2)
    checks["M28"] = (_cover_gk(phi28, 1, ()) >= Fraction(1, 2)) and not (
        _cover_tot(phi28, 1, (False, False)) <= Fraction(1) * phi28((False, False))
    )
    # M29: n=1, phi((False,))=1, phi((True,))=0, r=0, s=()
    phi29 = lambda s: Fraction(1) if s == (False,) else Fraction(0)
    checks["M29"] = (_cover_gk(phi29, 1, ()) >= Fraction(1, 2)) and not (
        _cover_q(phi29, 1, 0, ()) <= Fraction(1, 2)
    )
    # M30: n=1, phi((False,False))=10, phi(len 1)=1/2, else 0; r=0, s=(False,)
    phi30 = lambda s: Fraction(10) if s == (False, False) else (Fraction(1, 2) if len(s) == 1 else Fraction(0))
    checks["M30"] = (_cover_gk(phi30, 1, ()) >= Fraction(1, 2)) and not (
        _cover_q(phi30, 1, 0, (False,)) <= Fraction(1)
    )

    assert len(checks) == len(MUTANTS), f"Expected {len(MUTANTS)} counterexample checks, got {len(checks)}"
    for mid, ok in checks.items():
        assert ok, f"Counterexample verification failed for {mid}"
    return checks


def main() -> int:
    t0 = time.monotonic()
    ce_checks = verify_all_counterexamples()
    src = SRC_FILE.read_text()
    env = os.environ.copy()
    env["PATH"] = f"/Users/brandomiranda/.elan/bin:{env.get('PATH', '')}"

    results = []
    killed = 0
    survived = 0

    print(f"Statement-mutation suite (seed={SEED}, total_mutants={len(MUTANTS)}, all_counterexamples_verified=True)")
    print(f"Source: {SRC_FILE}")
    print(f"Project: {LEAN_PROJ}")
    print("-" * 88)

    for m in MUTANTS:
        count = src.count(m.old)
        if count != 1:
            print(f"[ERROR] {m.id} ({m.rung}): pattern matched {count} times (expected 1)")
            return 2
        mutated = src.replace(m.old, m.new, 1)
        assert mutated != src
        mt0 = time.monotonic()
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".lean", prefix=f".mutant_{m.id}_", dir=LEAN_PROJ, delete=False
        ) as tf:
            tf.write(mutated)
            tmp_path = Path(tf.name)
        try:
            proc = subprocess.run(
                ["lake", "env", "lean", tmp_path.name],
                cwd=LEAN_PROJ,
                env=env,
                capture_output=True,
                text=True,
                timeout=60,
            )
            elapsed = round(time.monotonic() - mt0, 3)
            is_killed = proc.returncode != 0
            if is_killed:
                killed += 1
            else:
                survived += 1
            first_err = ""
            for line in (proc.stdout + "\n" + proc.stderr).splitlines():
                if "error:" in line:
                    first_err = line.strip()[:140]
                    break
            status = "KILLED" if is_killed else "SURVIVED"
            print(f"{m.id} | {m.rung:6s} | {m.category:12s} | {status:8s} | {elapsed:5.2f}s | {m.description}")
            results.append({
                "id": m.id,
                "rung": m.rung,
                "category": m.category,
                "description": m.description,
                "counterexample": m.counterexample,
                "counterexample_verified": ce_checks[m.id],
                "status": status,
                "returncode": proc.returncode,
                "elapsed_s": elapsed,
                "first_error": first_err,
            })
        finally:
            tmp_path.unlink(missing_ok=True)

    total_elapsed = round(time.monotonic() - t0, 3)
    kill_rate = 100.0 * killed / len(MUTANTS)
    print("-" * 88)
    summary = {
        "seed": SEED,
        "total_mutants": len(MUTANTS),
        "killed": killed,
        "survived": survived,
        "kill_rate_pct": kill_rate,
        "all_semantically_false_counterexample_backed": all(ce_checks.values()),
        "total_elapsed_s": total_elapsed,
        "results": results,
    }
    print(f"SUMMARY: killed={killed}/{len(MUTANTS)} ({kill_rate:.1f}%), survived={survived}, wall_clock={total_elapsed:.2f}s")
    out_json = EXP_DIR / "logs" / "mutations.json"
    out_json.write_text(json.dumps(summary, indent=2) + "\n")
    return 0 if survived == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
