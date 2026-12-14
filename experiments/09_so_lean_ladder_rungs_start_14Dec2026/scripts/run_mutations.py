#!/usr/bin/env python3
"""Statement-mutation test suite for PotentialBasedGuarantees.OversightLadder.

Tests 30 meaning-changing mutations (5 each across Rung 0, Rung 1, Rung 2, Rung 4,
Rung 7, and CoverStructure): flipping inequalities, weakening/dropping hypotheses,
and changing constants. Every mutant is compiled against the exact proof script in
a temporary copy via `lake env lean` and must fail to compile (0 survivors).
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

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


MUTANTS: list[Mutant] = [
    # --- Rung 0 (5 mutants) ---
    Mutant(
        "M01", "Rung0", "flip_ineq",
        "Flip <= to >= in rung0_miss_bound",
        "theorem rung0_miss_bound (r : Rung0_Ideal) (m t : Nat) (hm : 1 ≤ m) (hcov : r.N ≤ m * r.B) :\n"
        "    (r.N - r.B) ^ (t * m) * 2 ^ t ≤ r.N ^ (t * m) := by",
        "theorem rung0_miss_bound (r : Rung0_Ideal) (m t : Nat) (hm : 1 ≤ m) (hcov : r.N ≤ m * r.B) :\n"
        "    r.N ^ (t * m) ≤ (r.N - r.B) ^ (t * m) * 2 ^ t := by",
    ),
    Mutant(
        "M02", "Rung0", "change_const",
        "Strengthen 2^t to 3^t in rung0_miss_bound",
        "theorem rung0_miss_bound (r : Rung0_Ideal) (m t : Nat) (hm : 1 ≤ m) (hcov : r.N ≤ m * r.B) :\n"
        "    (r.N - r.B) ^ (t * m) * 2 ^ t ≤ r.N ^ (t * m) := by",
        "theorem rung0_miss_bound (r : Rung0_Ideal) (m t : Nat) (hm : 1 ≤ m) (hcov : r.N ≤ m * r.B) :\n"
        "    (r.N - r.B) ^ (t * m) * 3 ^ t ≤ r.N ^ (t * m) := by",
    ),
    Mutant(
        "M03", "Rung0", "drop_hyp",
        "Drop coverage hypothesis hcov in rung0_miss_bound",
        "theorem rung0_miss_bound (r : Rung0_Ideal) (m t : Nat) (hm : 1 ≤ m) (hcov : r.N ≤ m * r.B) :",
        "theorem rung0_miss_bound (r : Rung0_Ideal) (m t : Nat) (hm : 1 ≤ m) :",
    ),
    Mutant(
        "M04", "Rung0", "weaken_hyp",
        "Weaken hm : 1 <= m to 0 <= m in rung0_miss_bound",
        "theorem rung0_miss_bound (r : Rung0_Ideal) (m t : Nat) (hm : 1 ≤ m) (hcov : r.N ≤ m * r.B) :",
        "theorem rung0_miss_bound (r : Rung0_Ideal) (m t : Nat) (hm : 0 ≤ m) (hcov : r.N ≤ m * r.B) :",
    ),
    Mutant(
        "M05", "Rung0", "flip_ineq",
        "Flip <= to >= in rung0_miss_bound_rat",
        "theorem rung0_miss_bound_rat (r : Rung0_Ideal) (m t : Nat) (hm : 1 ≤ m) (hcov : r.N ≤ m * r.B) :\n"
        "    r.missProb (t * m) ≤ 1 / (2 ^ t : Rat) := by",
        "theorem rung0_miss_bound_rat (r : Rung0_Ideal) (m t : Nat) (hm : 1 ≤ m) (hcov : r.N ≤ m * r.B) :\n"
        "    1 / (2 ^ t : Rat) ≤ r.missProb (t * m) := by",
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
    ),
    Mutant(
        "M08", "Rung1", "drop_hyp",
        "Drop coverage hypothesis hcov in rung1_miss_bound",
        "theorem rung1_miss_bound (r : Rung1_OneSided) (m t : Nat) (hm : 1 ≤ m)\n"
        "    (hcov : r.D * r.N ≤ m * (r.s * r.B)) :",
        "theorem rung1_miss_bound (r : Rung1_OneSided) (m t : Nat) (hm : 1 ≤ m) :",
    ),
    Mutant(
        "M09", "Rung1", "drop_hyp",
        "Drop sensitivity equality hs : r.s = r.D in rung1_specializes_to_rung0",
        "theorem rung1_specializes_to_rung0 (r : Rung1_OneSided) (hs : r.s = r.D) (q : Nat) :",
        "theorem rung1_specializes_to_rung0 (r : Rung1_OneSided) (q : Nat) :",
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
    ),
    # --- Rung 2 (5 mutants) ---
    Mutant(
        "M11", "Rung2", "weaken_hyp",
        "Weaken alpha < s to alpha <= s in Rung2_TwoSided",
        "  halpha_lt_s : alpha < s",
        "  halpha_lt_s : alpha ≤ s",
    ),
    Mutant(
        "M12", "Rung2", "flip_ineq",
        "Flip a0 < a1 to a1 < a0 in rung2_midpoint_separation",
        "theorem rung2_midpoint_separation (r : Rung2_TwoSided) :\n"
        "    0 ≤ r.a0 ∧ r.a0 < r.a1 ∧ r.a1 ≤ r.denom := by",
        "theorem rung2_midpoint_separation (r : Rung2_TwoSided) :\n"
        "    0 ≤ r.a0 ∧ r.a1 < r.a0 ∧ r.a1 ≤ r.denom := by",
    ),
    Mutant(
        "M13", "Rung2", "drop_hyp",
        "Drop hq : 0 < q in rung2_chebyshev_uniform_bound",
        "theorem rung2_chebyshev_uniform_bound (r : Rung2_TwoSided) (q : Nat) (hq : 0 < q) :",
        "theorem rung2_chebyshev_uniform_bound (r : Rung2_TwoSided) (q : Nat) :",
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
    ),
    Mutant(
        "M15", "Rung2", "drop_hyp",
        "Drop halpha : r.alpha = 0 in rung2_specializes_to_rung1",
        "theorem rung2_specializes_to_rung1 (r : Rung2_TwoSided) (halpha : r.alpha = 0) (q : Nat) :",
        "theorem rung2_specializes_to_rung1 (r : Rung2_TwoSided) (q : Nat) :",
    ),
    # --- Rung 4 (5 mutants) ---
    Mutant(
        "M16", "Rung4", "flip_ineq",
        "Flip rho <= varFactor to varFactor <= rho in rung4_varFactor_ge_rho",
        "theorem rung4_varFactor_ge_rho (r : Rung4_Correlated) :\n"
        "    r.rho ≤ r.varFactor := by",
        "theorem rung4_varFactor_ge_rho (r : Rung4_Correlated) :\n"
        "    r.varFactor ≤ r.rho := by",
    ),
    Mutant(
        "M17", "Rung4", "change_const",
        "Tighten ceiling 1/rho to 1/(2*rho) in rung4_kEff_ceiling",
        "theorem rung4_kEff_ceiling (r : Rung4_Correlated) (hrho_pos : 0 < r.rho) :\n"
        "    r.kEff ≤ 1 / r.rho := by",
        "theorem rung4_kEff_ceiling (r : Rung4_Correlated) (hrho_pos : 0 < r.rho) :\n"
        "    r.kEff ≤ 1 / (2 * r.rho) := by",
    ),
    Mutant(
        "M18", "Rung4", "drop_hyp",
        "Drop hrho_pos : 0 < r.rho in rung4_kEff_ceiling",
        "theorem rung4_kEff_ceiling (r : Rung4_Correlated) (hrho_pos : 0 < r.rho) :",
        "theorem rung4_kEff_ceiling (r : Rung4_Correlated) :",
    ),
    Mutant(
        "M19", "Rung4", "flip_ineq",
        "Flip kEff <= K to K <= kEff in rung4_kEff_le_K",
        "theorem rung4_kEff_le_K (r : Rung4_Correlated) :\n"
        "    r.kEff ≤ (r.K : Rat) := by",
        "theorem rung4_kEff_le_K (r : Rung4_Correlated) :\n"
        "    (r.K : Rat) ≤ r.kEff := by",
    ),
    Mutant(
        "M20", "Rung4", "drop_hyp",
        "Drop hrho : r.rho = 0 in rung4_specializes_to_independent",
        "theorem rung4_specializes_to_independent (r : Rung4_Correlated) (hrho : r.rho = 0) :",
        "theorem rung4_specializes_to_independent (r : Rung4_Correlated) :",
    ),
    # --- Rung 7 (5 mutants) ---
    Mutant(
        "M21", "Rung7", "weaken_hyp",
        "Weaken q + B <= N to q + B <= N + 1 in Rung7_MinimaxAdversary",
        "  hqB : q + B ≤ N",
        "  hqB : q + B ≤ N + 1",
    ),
    Mutant(
        "M22", "Rung7", "change_const",
        "Require B + 1 disjoint defects in rung7_deterministic_evasion",
        "    ∃ D : List Nat,\n"
        "      D.length = r.B ∧ D.Nodup ∧ (∀ x ∈ D, x < r.N) ∧ (∀ x ∈ D, x ∉ Q) := by",
        "    ∃ D : List Nat,\n"
        "      D.length = r.B + 1 ∧ D.Nodup ∧ (∀ x ∈ D, x < r.N) ∧ (∀ x ∈ D, x ∉ Q) := by",
    ),
    Mutant(
        "M23", "Rung7", "drop_hyp",
        "Drop budget bound hQ : Q.length <= r.q in rung7_deterministic_evasion",
        "theorem rung7_deterministic_evasion (r : Rung7_MinimaxAdversary) (Q : List Nat)\n"
        "    (hQ : Q.length ≤ r.q) :",
        "theorem rung7_deterministic_evasion (r : Rung7_MinimaxAdversary) (Q : List Nat) :",
    ),
    Mutant(
        "M24", "Rung7", "flip_ineq",
        "Flip <= to >= in rung7_without_replacement_le_iid",
        "theorem rung7_without_replacement_le_iid (r : Rung7_MinimaxAdversary) :\n"
        "    fallingFact (r.N - r.B) r.q * r.N ^ r.q ≤ (r.N - r.B) ^ r.q * fallingFact r.N r.q := by",
        "theorem rung7_without_replacement_le_iid (r : Rung7_MinimaxAdversary) :\n"
        "    (r.N - r.B) ^ r.q * fallingFact r.N r.q ≤ fallingFact (r.N - r.B) r.q * r.N ^ r.q := by",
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
    ),
    # --- CoverStructure (5 mutants) ---
    Mutant(
        "M26", "Cover", "flip_ineq",
        "Flip <= to >= in cover_structure_guarantee",
        "theorem cover_structure_guarantee (c : CoverStructure) (ys : List Bool) (hy : ys.length = c.n) :\n"
        "    Cover.tot c.φ c.n [] ys ≤ (c.n : Rat) * c.φ ys :=",
        "theorem cover_structure_guarantee (c : CoverStructure) (ys : List Bool) (hy : ys.length = c.n) :\n"
        "    (c.n : Rat) * c.φ ys ≤ Cover.tot c.φ c.n [] ys :=",
    ),
    Mutant(
        "M27", "Cover", "change_const",
        "Weaken hAvg threshold 1/2 to 1/4 in CoverStructure",
        "  hAvg : 1 / 2 ≤ Cover.Gk φ n []",
        "  hAvg : 1 / 4 ≤ Cover.Gk φ n []",
    ),
    Mutant(
        "M28", "Cover", "drop_hyp",
        "Drop length hypothesis hy : ys.length = c.n in cover_structure_guarantee",
        "theorem cover_structure_guarantee (c : CoverStructure) (ys : List Bool) (hy : ys.length = c.n) :",
        "theorem cover_structure_guarantee (c : CoverStructure) (ys : List Bool) :",
    ),
    Mutant(
        "M29", "Cover", "change_const",
        "Tighten probability upper bound q <= 1 to q <= 1/2 in cover_structure_valid_prob",
        "    0 ≤ Cover.q c.φ c.n r s ∧ Cover.q c.φ c.n r s ≤ 1 :=",
        "    0 ≤ Cover.q c.φ c.n r s ∧ Cover.q c.φ c.n r s ≤ 1 / 2 :=",
    ),
    Mutant(
        "M30", "Cover", "drop_hyp",
        "Drop hs : s.length + 1 + r = c.n in cover_structure_valid_prob",
        "theorem cover_structure_valid_prob (c : CoverStructure) (r : Nat) (s : List Bool)\n"
        "    (hs : s.length + 1 + r = c.n) :",
        "theorem cover_structure_valid_prob (c : CoverStructure) (r : Nat) (s : List Bool) :",
    ),
]


def main() -> int:
    t0 = time.monotonic()
    src = SRC_FILE.read_text()
    env = os.environ.copy()
    env["PATH"] = f"/Users/brandomiranda/.elan/bin:{env.get('PATH', '')}"

    results = []
    killed = 0
    survived = 0

    print(f"Statement-mutation suite (seed={SEED}, total_mutants={len(MUTANTS)})")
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
        "total_elapsed_s": total_elapsed,
        "results": results,
    }
    print(f"SUMMARY: killed={killed}/{len(MUTANTS)} ({kill_rate:.1f}%), survived={survived}, wall_clock={total_elapsed:.2f}s")
    out_json = EXP_DIR / "logs" / "mutations.json"
    out_json.write_text(json.dumps(summary, indent=2) + "\n")
    return 0 if survived == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
