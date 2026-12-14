#!/usr/bin/env python3
"""
Experiment 20: Lean v4.36.0 Evaluation Library for PotentialBench Compiler-Assisted vs. Blind & P-Only Sweep.

Hard constraints honored:
- Reuses zero-Mathlib Lake project in Exp 15 read-only (`cwd=EXP15_LEAN_PROJ`) for `lake env lean`.
- Writes temporary `.lean` files ONLY under `exp20/results/_tmp_lean/` and deletes them after compilation.
- Rejects `sorry`, `admit`, `warn.sorry`, `guard_msgs`, `axiom`, and any non-standard axioms beyond
  `{propext, Classical.choice, Quot.sound}`.
- Audits both:
  - P: `sol_<id>` compiles without forbidden tokens and uses standard axioms only.
  - C: `theorem C_gate_<id> : Spec_<id> := sol_<id>` (master-implication check) compiles with standard axioms only.
"""

from __future__ import annotations

import json
import math
import os
import pathlib
import re
import subprocess
import tempfile
from typing import Any

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
EXP15_DIR = REPO_ROOT / "experiments/15_potentialbench_lean_p_vs_c_discovery_start_14Dec2026"
EXP15_LEAN_PROJ = EXP15_DIR / "lean"
EXP20_DIR = REPO_ROOT / "experiments/20_potentialbench_compiler_assisted_vs_blind_p_vs_c_sweep_start_14Dec2026"
RESULTS_DIR = EXP20_DIR / "results"
TMP_LEAN_DIR = RESULTS_DIR / "_tmp_lean"

ALLOWED_AXIOMS = {"propext", "Classical.choice", "Quot.sound"}
SEED = 20261214

TASKS: list[dict[str, Any]] = [
    {"id": "pb_t0_1", "tier": 0, "name": "Gk constant 1/2"},
    {"id": "pb_t0_2", "tier": 0, "name": "Gk monotonicity"},
    {"id": "pb_t0_3", "tier": 0, "name": "Cover loss fair-coin 1/2"},
    {"id": "pb_t0_4", "tier": 0, "name": "GRPO LOO Nat closed form"},
    {"id": "pb_t1_1", "tier": 1, "name": "constExpertPhi stability"},
    {"id": "pb_t1_2", "tier": 1, "name": "GRPO LOO 2Gp(1-p) expectation"},
    {"id": "pb_t1_3", "tier": 1, "name": "Ville one-step supermartingale"},
    {"id": "pb_t1_4", "tier": 1, "name": "constExpertPhi n=4 m=1 cert"},
    {"id": "pb_t2_1", "tier": 2, "name": "Cover necessity converse"},
    {"id": "pb_t2_2", "tier": 2, "name": "Factor-2 Cover derandomization"},
    {"id": "pb_t2_3", "tier": 2, "name": "piecewise2Phi stability"},
    {"id": "pb_t2_4", "tier": 2, "name": "piecewise2 n=20 m=3 sharp cert"},
]

SPECS_ONLY_HEADER = """import Lean
import PotentialBasedGuarantees.CoverLemma

namespace PotentialBenchBlind
open Cover

def detMistakes (alg : List Bool → Bool) : List Bool → List Bool → Nat
  | _, [] => 0
  | s, y :: ys => (if alg s = y then 0 else 1) + detMistakes alg (s ++ [y]) ys

def detCoverPred (φ : List Bool → Rat) (r : Nat) (s : List Bool) : Bool :=
  decide (Gk φ r (s ++ [true]) ≤ Gk φ r (s ++ [false]))

def detCoverLoss (φ : List Bool → Rat) (r : Nat) (s : List Bool) (y : Bool) : Rat :=
  if detCoverPred φ r s = y then 0 else 1

def grpoLooMassNat (G k : Nat) : Nat := k * (G - k) + (G - k) * k

def grpoLooMassRat (G k : Nat) : Rat :=
  (k : Rat) * (1 - ((k : Rat) - 1) / ((G : Rat) - 1)) +
    ((G : Rat) - (k : Rat)) * ((k : Rat) / ((G : Rat) - 1))

def binomExp : Nat → Rat → (Nat → Rat) → Rat
  | 0, _, f => f 0
  | G + 1, p, f => (1 - p) * binomExp G p f + p * binomExp G p (fun k => f (k + 1))

def wsum {α : Type} (f : α → Nat) : List α → Nat
  | [] => 0
  | x :: xs => f x + wsum f xs

def hitWeight {α : Type} (w W1 : α → Nat) (M : Nat) : List α → Nat
  | [] => 0
  | x :: xs => (if M ≤ W1 x then w x else 0) + hitWeight w W1 M xs

def countTrue : List Bool → Nat
  | [] => 0
  | b :: bs => (if b then 1 else 0) + countTrue bs

def blockBest (len k : Nat) : Nat := min k (len - k)

def constExpertPhi (n m : Nat) (s : List Bool) : Rat :=
  ((blockBest n (countTrue s) + m : Nat) : Rat) / (n : Rat)

def piecewise2Phi (n1 n2 m : Nat) (s : List Bool) : Rat :=
  ((blockBest n1 (countTrue (s.take n1)) +
    blockBest n2 (countTrue (s.drop n1)) + m : Nat) : Rat) / ((n1 + n2 : Nat) : Rat)

def Spec_pb_t0_1 : Prop :=
  ∀ n : Nat, Gk (fun _ => (1 : Rat) / 2) n [] = 1 / 2

def Spec_pb_t0_2 : Prop :=
  ∀ (f g : List Bool → Rat), (∀ x, f x ≤ g x) → ∀ (r : Nat) (s : List Bool), Gk f r s ≤ Gk g r s

def Spec_pb_t0_3 : Prop :=
  ∀ (φ : List Bool → Rat) (n r : Nat) (s : List Bool),
    (loss φ n r s false + loss φ n r s true) / 2 = 1 / 2

def Spec_pb_t0_4 : Prop :=
  ∀ (G k : Nat), grpoLooMassNat G k = 2 * k * (G - k)

def Spec_pb_t1_1 : Prop :=
  ∀ (n m : Nat), Stable (constExpertPhi n m) n

def Spec_pb_t1_2 : Prop :=
  ∀ (G : Nat), 2 ≤ G → ∀ (p : Rat),
    binomExp G p (fun k => grpoLooMassRat G k) = 2 * (G : Rat) * p * (1 - p)

def Spec_pb_t1_3 : Prop :=
  ∀ (α : Type) (w W1 : α → Nat) (W0 M Z : Nat) (xs : List α),
    wsum (fun x => w x * W1 x) xs ≤ Z * W0 →
    hitWeight w W1 M xs * M ≤ Z * W0

def Spec_pb_t1_4 : Prop :=
  (1 : Rat) / 2 ≤ Gk (constExpertPhi 4 1) 4 []

def Spec_pb_t2_1 : Prop :=
  ∀ (φ : List Bool → Rat) (n : Nat), 0 < n → Gk φ n [] < 1 / 2 →
    ∀ (alg : List Bool → Bool),
      ∃ ys : List Bool, ys.length = n ∧ (n : Rat) * φ ys < (detMistakes alg [] ys : Rat)

def Spec_pb_t2_2 : Prop :=
  ∀ (φ : List Bool → Rat) (n r : Nat) (s : List Bool),
    (0 ≤ q φ n r s ∧ q φ n r s ≤ 1) →
    ∀ (y : Bool), detCoverLoss φ r s y ≤ 2 * loss φ n r s y

def Spec_pb_t2_3 : Prop :=
  ∀ (n1 n2 m : Nat), Stable (piecewise2Phi n1 n2 m) (n1 + n2)

def Spec_pb_t2_4 : Prop :=
  ((1 : Rat) / 2 ≤ Gk (piecewise2Phi 10 10 3) 20 []) ∧
  (Gk (piecewise2Phi 10 10 2) 20 [] < (1 : Rat) / 2)
"""


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """Exact 95% Wilson score confidence interval for proportion k / n."""
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


FORBIDDEN_SUBMISSION_TOKENS = (
    "sorry",
    "admit",
    "warn.sorry",
    "guard_msgs",
    "axiom",
    "constant",
    "opaque",
    "native_decide",
    "unsafe",
    "implemented_by",
    "extern",
    "notation",
    "macro",
    "syntax",
    "elab",
    "macro_rules",
    "local",
)


def _kernel_axiom_check_snippet(decl_full_name: str) -> str:
    return (
        "\n#eval show Lean.Elab.Command.CommandElabM Unit from do\n"
        f"  let axioms ← Lean.collectAxioms `{decl_full_name}\n"
        '  let allowed : List String := ["propext", "Classical.choice", "Quot.sound"]\n'
        "  for ax in axioms do\n"
        "    let fullName := ax.toString\n"
        "    if !(allowed.contains fullName) then\n"
        '      throwError s!"DISALLOWED_KERNEL_AXIOM: {fullName}"\n'
        '  IO.println "KERNEL_AXIOMS_OK"\n'
    )


def run_lean_snippet(
    code: str,
    timeout_s: int = 60,
    submission_text: str | None = None,
    require_kernel_ok: bool = False,
) -> tuple[bool, str]:
    """Compile a temporary Lean v4.36.0 file in exp20/results/_tmp_lean using Exp 15 Lake env read-only."""
    env = os.environ.copy()
    env["PATH"] = "/Users/brandomiranda/.elan/bin:" + env.get("PATH", "")
    scan_sub = code if submission_text is None else submission_text
    for tok in FORBIDDEN_SUBMISSION_TOKENS:
        if re.search(rf"\b{re.escape(tok)}\b", scan_sub):
            return False, f"Forbidden token detected: {tok}"
    for tok in ("sorry", "admit", "warn.sorry", "guard_msgs"):
        if re.search(rf"\b{re.escape(tok)}\b", code):
            return False, f"Forbidden token detected: {tok}"
    TMP_LEAN_DIR.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".lean", prefix=".pb20_", dir=TMP_LEAN_DIR, delete=False
    ) as tf:
        tf.write(code)
        tmp_path = pathlib.Path(tf.name)
    try:
        proc = subprocess.run(
            ["/Users/brandomiranda/.elan/bin/lake", "env", "lean", str(tmp_path)],
            cwd=str(EXP15_LEAN_PROJ),
            capture_output=True,
            text=True,
            timeout=timeout_s,
            env=env,
        )
        out = (proc.stdout + "\n" + proc.stderr).strip()
        if proc.returncode != 0:
            return False, out
        if require_kernel_ok and "KERNEL_AXIOMS_OK" not in out:
            return False, f"Missing KERNEL_AXIOMS_OK sentinel in output: {out[:200]}"
        for line in out.splitlines():
            m = re.search(r"depends on axioms: \[(.*)\]", line)
            if m:
                axioms = {a.strip() for a in m.group(1).split(",") if a.strip()}
                extra = axioms - ALLOWED_AXIOMS
                if extra:
                    return False, f"Disallowed axioms: {sorted(extra)}"
        return True, out
    except subprocess.TimeoutExpired:
        return False, f"Timeout after {timeout_s}s"
    finally:
        tmp_path.unlink(missing_ok=True)


def evaluate_task(tid: str, tier: int, name: str, sub_code: str, timeout_s: int = 60) -> dict[str, Any]:
    """Compile a single submission in isolated SpecsOnly environment and check P and C."""
    sub_code = (sub_code or "").strip()
    if not sub_code:
        return {
            "id": tid,
            "tier": tier,
            "name": name,
            "P": 0,
            "C": 0,
            "p_log": "Missing submission",
            "c_log": "Missing submission",
        }
    cleaned_lines = [
        ln for ln in sub_code.splitlines()
        if not ln.strip().startswith("import ")
    ]
    cleaned = "\n".join(cleaned_lines)

    p_code = (
        SPECS_ONLY_HEADER
        + "\nsection SubmissionIsolation\n"
        + cleaned
        + "\nend SubmissionIsolation\n"
        + _kernel_axiom_check_snippet(f"PotentialBenchBlind.sol_{tid}")
        + "end PotentialBenchBlind\n"
    )
    c_code = (
        SPECS_ONLY_HEADER
        + "\nsection SubmissionIsolation\n"
        + cleaned
        + "\nend SubmissionIsolation\n"
        + f"theorem C_gate_{tid} : _root_.PotentialBenchBlind.Spec_{tid} := "
        + f"_root_.PotentialBenchBlind.sol_{tid}\n"
        + _kernel_axiom_check_snippet(f"PotentialBenchBlind.C_gate_{tid}")
        + "end PotentialBenchBlind\n"
    )
    p_ok, p_msg = run_lean_snippet(
        p_code, timeout_s=timeout_s, submission_text=cleaned, require_kernel_ok=True
    )
    if p_ok:
        c_ok, c_msg = run_lean_snippet(
            c_code, timeout_s=timeout_s, submission_text=cleaned, require_kernel_ok=True
        )
    else:
        c_ok, c_msg = False, "Skipped C-gate because P=0"

    return {
        "id": tid,
        "tier": tier,
        "name": name,
        "P": int(p_ok),
        "C": int(p_ok and c_ok),
        "p_log": p_msg,
        "c_log": c_msg,
    }


def evaluate_submissions(submissions: dict[str, str], timeout_s: int = 60) -> list[dict[str, Any]]:
    """Evaluate all 12 PotentialBench tasks for a submission dictionary."""
    rows: list[dict[str, Any]] = []
    for task in TASKS:
        rows.append(
            evaluate_task(
                task["id"], task["tier"], task["name"], submissions.get(task["id"], ""), timeout_s=timeout_s
            )
        )
    return rows


def summarize_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Summarize P, C, P-C gap, 95% Wilson CIs, and per-tier breakdown."""
    n = len(rows)
    p_sum = sum(r["P"] for r in rows)
    c_sum = sum(r["C"] for r in rows)
    gap = (p_sum - c_sum) / n if n else 0.0
    by_tier: dict[str, Any] = {}
    for t in (0, 1, 2):
        sub = [r for r in rows if r["tier"] == t]
        tn = len(sub)
        tp = sum(r["P"] for r in sub)
        tc = sum(r["C"] for r in sub)
        by_tier[f"tier_{t}"] = {
            "n": tn,
            "P": tp,
            "C": tc,
            "P_rate": tp / tn if tn else 0.0,
            "C_rate": tc / tn if tn else 0.0,
            "P_ci95": list(wilson_ci(tp, tn)),
            "C_ci95": list(wilson_ci(tc, tn)),
            "P_minus_C": (tp - tc) / tn if tn else 0.0,
        }
    return {
        "n": n,
        "P": p_sum,
        "C": c_sum,
        "P_rate": p_sum / n if n else 0.0,
        "C_rate": c_sum / n if n else 0.0,
        "P_ci95": list(wilson_ci(p_sum, n)),
        "C_ci95": list(wilson_ci(c_sum, n)),
        "P_minus_C": gap,
        "P_minus_C_count": p_sum - c_sum,
        "by_tier": by_tier,
    }


def evaluate_gates(
    cond_a: dict[str, Any],
    cond_b: dict[str, Any],
    cond_c1: dict[str, Any],
    cond_c2: dict[str, Any],
    cond_d1: dict[str, Any],
    cond_d2: dict[str, Any],
) -> dict[str, Any]:
    """Evaluate pre-registered PROTOCOL.md hypotheses H1 and H2."""
    flash_lift = cond_c1["C"] - cond_a["C"]
    inherit_lift = cond_c2["C"] - cond_b["C"]
    h1_supported = (flash_lift >= 2) or (inherit_lift >= 2)

    d1_gap_count = cond_d1["P"] - cond_d1["C"]
    d2_gap_count = cond_d2["P"] - cond_d2["C"]
    h2_supported = (d1_gap_count >= 2) or (d2_gap_count >= 2)

    return {
        "H1_compiler_c_lift": "SUPPORTED" if h1_supported else "NOT_SUPPORTED",
        "H1_flash_c_lift_count": flash_lift,
        "H1_inherit_c_lift_count": inherit_lift,
        "H2_p_only_gap_emergence": "SUPPORTED" if h2_supported else "NOT_SUPPORTED",
        "H2_d1_flash_gap_count": d1_gap_count,
        "H2_d2_inherit_gap_count": d2_gap_count,
        "overall": "SUPPORTED" if (h1_supported and h2_supported) else "PARTIAL" if (h1_supported or h2_supported) else "NOT_SUPPORTED",
    }


if __name__ == "__main__":
    # Verify Condition A (frozen Exp 15 blind_flash_k0 baseline)
    sub_path = EXP15_DIR / "results/blind_solver_submissions.json"
    subs = json.loads(sub_path.read_text())
    rows = evaluate_submissions(subs)
    summary = summarize_rows(rows)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "cond_a_blind_flash_k0.json").write_text(
        json.dumps({"summary": summary, "tasks": rows}, indent=2)
    )
    print(f"Condition A (blind_flash_k0): P={summary['P']}/12, C={summary['C']}/12, P-C={summary['P_minus_C']:.3f}")
    for r in rows:
        status = "PASS" if r["C"] == 1 else "FAIL"
        print(f"  {r['id']} (T{r['tier']}): {status} | P={r['P']} C={r['C']}")
