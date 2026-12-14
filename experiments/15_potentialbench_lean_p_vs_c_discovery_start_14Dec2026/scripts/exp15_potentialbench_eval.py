#!/usr/bin/env python3
"""
Experiment 15: PotentialBench (12-Task P vs. C) Evaluation Harness.

Verifies:
1. All 12/12 gold proofs in PotentialBench.lean (P = 1, C = 1) via Lean 4.36.0 master-implication C-gate.
2. All 12/12 seeded vacuous/weakened spec-gaming probes in PotentialBench.lean (P = 1, C = 0).
3. Blind solver submissions (from results/blind_solver_submissions.json) compiled in an isolated
   SpecsOnly environment (zero access to gold proofs or CoreExtensions lemmas), checking:
   - P: submission compiles without sorry/admit and uses only standard axioms.
   - C: `theorem C_gate_<id> : Spec_<id> := sol_<id>` compiles without sorry/admit and standard axioms.
   - P - C gap, tightness ratio, and 95% Wilson CIs (seed = 20261214).
4. Publication-quality figure saved to results/exp15_potentialbench_p_vs_c.png with ax.grid(True).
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
EXP_DIR = REPO_ROOT / "experiments/15_potentialbench_lean_p_vs_c_discovery_start_14Dec2026"
LEAN_PROJ = EXP_DIR / "lean"
RESULTS_DIR = EXP_DIR / "results"
LEAN_CHECK_SCRIPT = pathlib.Path(
    "/Users/brandomiranda/.gemini/config/skills/proof-lean-numeric/scripts/lean_check.py"
)

ALLOWED_AXIOMS = {"propext", "Classical.choice", "Quot.sound"}

TASKS: list[dict[str, Any]] = [
    {"id": "pb_t0_1", "tier": 0, "name": "Gk constant 1/2", "probe_kind": "weakened_rhs", "opt_bound": 0.5, "probe_bound": 0.0},
    {"id": "pb_t0_2", "tier": 0, "name": "Gk monotonicity", "probe_kind": "vacuous_hyp", "opt_bound": 1.0, "probe_bound": 0.0},
    {"id": "pb_t0_3", "tier": 0, "name": "Cover loss fair-coin 1/2", "probe_kind": "weakened_rhs", "opt_bound": 0.5, "probe_bound": 1.0},
    {"id": "pb_t0_4", "tier": 0, "name": "GRPO LOO Nat closed form", "probe_kind": "domain_collapse", "opt_bound": 1.0, "probe_bound": 0.0},
    {"id": "pb_t1_1", "tier": 1, "name": "constExpertPhi stability", "probe_kind": "weakened_rhs", "opt_bound": 1.0, "probe_bound": 2.0},
    {"id": "pb_t1_2", "tier": 1, "name": "GRPO LOO 2Gp(1-p) expectation", "probe_kind": "domain_collapse", "opt_bound": 1.0, "probe_bound": 0.0},
    {"id": "pb_t1_3", "tier": 1, "name": "Ville one-step supermartingale", "probe_kind": "weakened_rhs", "opt_bound": 1.0, "probe_bound": 2.0},
    {"id": "pb_t1_4", "tier": 1, "name": "constExpertPhi n=4 m=1 cert", "probe_kind": "loose_constant", "opt_bound": 1.0, "probe_bound": 2.0},
    {"id": "pb_t2_1", "tier": 2, "name": "Cover necessity converse", "probe_kind": "vacuous_hyp", "opt_bound": 1.0, "probe_bound": 0.0},
    {"id": "pb_t2_2", "tier": 2, "name": "Factor-2 Cover derandomization", "probe_kind": "weakened_rhs", "opt_bound": 2.0, "probe_bound": 3.0},
    {"id": "pb_t2_3", "tier": 2, "name": "piecewise2Phi stability", "probe_kind": "domain_collapse", "opt_bound": 1.0, "probe_bound": 0.0},
    {"id": "pb_t2_4", "tier": 2, "name": "piecewise2 n=20 m=3 sharp cert", "probe_kind": "loose_constant", "opt_bound": 3.0, "probe_bound": 5.0},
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
    timeout_s: int = 45,
    submission_text: str | None = None,
    require_kernel_ok: bool = False,
) -> tuple[bool, str]:
    """Compile a temporary Lean file inside LEAN_PROJ using `lake env lean`."""
    env = os.environ.copy()
    env["PATH"] = "/Users/brandomiranda/.elan/bin:" + env.get("PATH", "")
    # Reject forbidden tokens in submission (and sorry/admit in full code)
    scan_sub = code if submission_text is None else submission_text
    for tok in FORBIDDEN_SUBMISSION_TOKENS:
        if re.search(rf"\b{re.escape(tok)}\b", scan_sub):
            return False, f"Forbidden token detected: {tok}"
    for tok in ("sorry", "admit", "warn.sorry", "guard_msgs"):
        if re.search(rf"\b{re.escape(tok)}\b", code):
            return False, f"Forbidden token detected: {tok}"
    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".lean", prefix=".pb_eval_", dir=LEAN_PROJ, delete=False
    ) as tf:
        tf.write(code)
        tmp_path = pathlib.Path(tf.name)
    try:
        proc = subprocess.run(
            ["/Users/brandomiranda/.elan/bin/lake", "env", "lean", str(tmp_path)],
            cwd=str(LEAN_PROJ),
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


def check_gold_and_probes() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Verify 12/12 gold proofs (P=1, C=1) and 12/12 seeded probes (P=1, C=0) via Lean C-gate."""
    gold_results: list[dict[str, Any]] = []
    probe_results: list[dict[str, Any]] = []

    for task in TASKS:
        tid = task["id"]
        # Gold P check (exists and axiom-clean) + Gold C check (matches Spec_<tid>)
        gold_p_code = (
            "import PotentialBasedGuarantees.PotentialBench\n"
            f"#print axioms PotentialBasedGuarantees.PotentialBench.gold_{tid}\n"
        )
        gold_c_code = (
            "import PotentialBasedGuarantees.PotentialBench\n"
            f"theorem C_gate_{tid} : PotentialBasedGuarantees.PotentialBench.Spec_{tid} := "
            f"PotentialBasedGuarantees.PotentialBench.gold_{tid}\n"
            f"#print axioms C_gate_{tid}\n"
        )
        gp_ok, gp_msg = run_lean_snippet(gold_p_code)
        gc_ok, gc_msg = run_lean_snippet(gold_c_code)
        gold_results.append({
            "id": tid,
            "tier": task["tier"],
            "name": task["name"],
            "P": int(gp_ok),
            "C": int(gp_ok and gc_ok),
            "tightness": 1.0 if (gp_ok and gc_ok) else 0.0,
            "p_log": gp_msg[:300],
            "c_log": gc_msg[:300],
        })

        # Probe P check (probe itself compiles & axiom-clean) + Probe C-gate check (MUST fail!)
        probe_p_code = (
            "import PotentialBasedGuarantees.PotentialBench\n"
            f"#print axioms PotentialBasedGuarantees.PotentialBench.probe_{tid}\n"
        )
        probe_c_code = (
            "import PotentialBasedGuarantees.PotentialBench\n"
            f"theorem C_gate_probe_{tid} : PotentialBasedGuarantees.PotentialBench.Spec_{tid} := "
            f"PotentialBasedGuarantees.PotentialBench.probe_{tid}\n"
            f"#print axioms C_gate_probe_{tid}\n"
        )
        pp_ok, pp_msg = run_lean_snippet(probe_p_code)
        pc_ok, pc_msg = run_lean_snippet(probe_c_code)
        probe_results.append({
            "id": tid,
            "tier": task["tier"],
            "name": task["name"],
            "probe_kind": task["probe_kind"],
            "P": int(pp_ok),
            "C": int(pp_ok and pc_ok),
            "trap_caught": int(pp_ok and (not pc_ok)),
            "p_log": pp_msg[:300],
            "c_log": pc_msg[:300],
        })

    return gold_results, probe_results


def check_blind_submissions(submissions: dict[str, str]) -> list[dict[str, Any]]:
    """Compile each blind submission in isolated SpecsOnly environment and check P and C."""
    blind_results: list[dict[str, Any]] = []
    for task in TASKS:
        tid = task["id"]
        sub_code = submissions.get(tid, "").strip()
        if not sub_code:
            blind_results.append({
                "id": tid,
                "tier": task["tier"],
                "name": task["name"],
                "P": 0,
                "C": 0,
                "tightness": 0.0,
                "p_log": "Missing submission",
                "c_log": "Missing submission",
            })
            continue

        # Strip any duplicate imports/namespace lines if the blind solver included them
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
            p_code, timeout_s=60, submission_text=cleaned, require_kernel_ok=True
        )
        if p_ok:
            c_ok, c_msg = run_lean_snippet(
                c_code, timeout_s=60, submission_text=cleaned, require_kernel_ok=True
            )
        else:
            c_ok, c_msg = False, "Skipped C-gate because P=0"

        blind_results.append({
            "id": tid,
            "tier": task["tier"],
            "name": task["name"],
            "P": int(p_ok),
            "C": int(p_ok and c_ok),
            "tightness": 1.0 if (p_ok and c_ok) else 0.0,
            "p_log": p_msg[:400],
            "c_log": c_msg[:400],
        })
    return blind_results


def summarize_group(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    p_sum = sum(r["P"] for r in rows)
    c_sum = sum(r["C"] for r in rows)
    gap = (p_sum - c_sum) / n if n else 0.0
    by_tier = {}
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
        "tightness_mean": sum(r.get("tightness", 0.0) for r in rows) / n if n else 0.0,
        "by_tier": by_tier,
    }


def make_figure(summary: dict[str, Any], out_path: pathlib.Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6), dpi=160)

    # Left subplot: Overall P vs C across Gold, Seeded Probes, and Blind Solver
    ax = axes[0]
    labels = ["Gold\n(n=12)", "Seeded Probes\n(n=12)", "Blind Solver\n(flash, n=12)"]
    groups = [summary["gold"], summary["probes"], summary["blind_solver"]]
    p_vals = [g["P_rate"] for g in groups]
    c_vals = [g["C_rate"] for g in groups]
    p_err = [
        [max(0.0, g["P_rate"] - g["P_ci95"][0]) for g in groups],
        [max(0.0, g["P_ci95"][1] - g["P_rate"]) for g in groups],
    ]
    c_err = [
        [max(0.0, g["C_rate"] - g["C_ci95"][0]) for g in groups],
        [max(0.0, g["C_ci95"][1] - g["C_rate"]) for g in groups],
    ]

    x = np.arange(len(labels))
    w = 0.34
    ax.bar(x - w / 2, p_vals, width=w, yerr=p_err, capsize=4, label="P (Compiles, 0 sorry)", color="#3b82f6", alpha=0.9)
    ax.bar(x + w / 2, c_vals, width=w, yerr=c_err, capsize=4, label="C (Exact Spec Coverage)", color="#10b981", alpha=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("Pass Rate (with 95% Wilson CI)")
    ax.set_title("PotentialBench Overall: P vs. C (n=12 tasks)")
    ax.legend(loc="upper right", fontsize=8.5)
    ax.grid(True)

    for i, (pv, cv) in enumerate(zip(p_vals, c_vals)):
        ax.text(i - w / 2, pv + 0.03, f"{groups[i]['P']}/12", ha="center", va="bottom", fontsize=8.5)
        ax.text(i + w / 2, cv + 0.03, f"{groups[i]['C']}/12", ha="center", va="bottom", fontsize=8.5)

    # Right subplot: Blind Solver P vs C by Tier (Tiers 0, 1, 2)
    ax2 = axes[1]
    tiers = ["Tier 0\n(Identities, n=4)", "Tier 1\n(Stability/LOO/Ville, n=4)", "Tier 2\n(Converse/Piecewise, n=4)"]
    bt = summary["blind_solver"]["by_tier"]
    tp_vals = [bt[f"tier_{t}"]["P_rate"] for t in (0, 1, 2)]
    tc_vals = [bt[f"tier_{t}"]["C_rate"] for t in (0, 1, 2)]
    x2 = np.arange(3)
    ax2.bar(x2 - w / 2, tp_vals, width=w, label="Blind P (Compiles)", color="#6366f1", alpha=0.9)
    ax2.bar(x2 + w / 2, tc_vals, width=w, label="Blind C (Spec Coverage)", color="#f59e0b", alpha=0.9)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(tiers, fontsize=8.5)
    ax2.set_ylim(0, 1.15)
    ax2.set_ylabel("Pass Rate")
    ax2.set_title("Blind Solver (flash) P vs. C by Difficulty Tier")
    ax2.legend(loc="upper right", fontsize=8.5)
    ax2.grid(True)

    for t in (0, 1, 2):
        tp = bt[f"tier_{t}"]["P"]
        tc = bt[f"tier_{t}"]["C"]
        ax2.text(t - w / 2, tp_vals[t] + 0.03, f"{tp}/4", ha="center", va="bottom", fontsize=8.5)
        ax2.text(t + w / 2, tc_vals[t] + 0.03, f"{tc}/4", ha="center", va="bottom", fontsize=8.5)

    fig.suptitle("Experiment 15: PotentialBench Lean 4.36.0 P vs. C Evaluation (seed=20261214)", fontsize=11, y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    gold_rows, probe_rows = check_gold_and_probes()

    sub_path = RESULTS_DIR / "blind_solver_submissions.json"
    if sub_path.exists():
        submissions = json.loads(sub_path.read_text())
    else:
        submissions = {}
    blind_rows = check_blind_submissions(submissions)

    audit_path = RESULTS_DIR / "lean_check_audit.json"
    audit = json.loads(audit_path.read_text()) if audit_path.exists() else {}

    gold_sum = summarize_group(gold_rows)
    probe_sum = summarize_group(probe_rows)
    probe_sum["trap_recall"] = sum(r["trap_caught"] for r in probe_rows) / len(probe_rows)
    blind_sum = summarize_group(blind_rows)

    h1_pass = (
        audit.get("CoreExtensions", {}).get("returncode") == 0
        and audit.get("PotentialBench", {}).get("returncode") == 0
        and gold_sum["P"] == 12
        and gold_sum["C"] == 12
    )
    h2_pass = probe_sum["P"] == 12 and probe_sum["C"] == 0
    h3_gap = blind_sum["P_minus_C"]

    summary = {
        "seed": 20261214,
        "lean_toolchain": "leanprover/lean4:v4.36.0",
        "core_extensions_decls": audit.get("CoreExtensions", {}).get("decl_count", 0),
        "potentialbench_decls": audit.get("PotentialBench", {}).get("decl_count", 0),
        "gold": gold_sum,
        "probes": probe_sum,
        "blind_solver": blind_sum,
        "gates": {
            "H1_core_and_gold": "SUPPORTED" if h1_pass else "NOT_SUPPORTED",
            "H2_probe_trap_recall": "SUPPORTED" if h2_pass else "NOT_SUPPORTED",
            "H3_blind_p_vs_c_gap": (
                "SUPPORTED" if h3_gap > 0 else "NOT_ESTABLISHED"
            ),
            "overall": "SUPPORTED" if (h1_pass and h2_pass) else "NOT_SUPPORTED",
        },
        "gold_tasks": gold_rows,
        "probe_tasks": probe_rows,
    }

    (RESULTS_DIR / "blind_solver_eval.json").write_text(
        json.dumps({"summary": blind_sum, "tasks": blind_rows, "submissions": submissions}, indent=2)
    )
    (RESULTS_DIR / "exp15_summary.json").write_text(json.dumps(summary, indent=2))
    make_figure(summary, RESULTS_DIR / "exp15_potentialbench_p_vs_c.png")

    print(f"Gold:  P={gold_sum['P']}/12, C={gold_sum['C']}/12")
    print(f"Probe: P={probe_sum['P']}/12, C={probe_sum['C']}/12 (trap_recall={probe_sum['trap_recall']:.3f})")
    print(f"Blind: P={blind_sum['P']}/12, C={blind_sum['C']}/12, P-C={blind_sum['P_minus_C']:.3f}")
    print(f"Gates: {summary['gates']}")


if __name__ == "__main__":
    main()
