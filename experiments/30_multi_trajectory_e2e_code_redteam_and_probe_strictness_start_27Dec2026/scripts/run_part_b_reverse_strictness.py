"""Part B of Experiment 30: Lean v4.36.0 Machine-Checked Reverse-Counterexample Strictness Audit (53/53).

Without modifying `lean/PotentialBasedGuarantees/PotentialBench60.lean`, this script
loads the 53 forward-implied (`Spec -> ProbeSpec`) tasks from Exp 28 Part C and
machine-checks in standalone Lean v4.36.0 that:
    ¬ (∀ (F ...), ProbeSpec_pb60_<i>(F) → Spec_pb60_<i>(F))
using only standard axioms (`propext`, `Classical.choice`, `Quot.sound`), 0 `sorry`,
and 0 `native_decide`. Combined with Exp 28 Part C's 53/53 forward implications, this
establishes full two-sided strict weakening for all 53/53 forward-implied probes.
"""

from __future__ import annotations

import json
import pathlib
import re
import secrets
import sys
import time
from typing import Any

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from potential_guarantees.potentialbench_eval import run_lean_snippet

EXP26_DIR = (
    REPO_ROOT
    / "experiments/26_potentialbench60_rlvr_grpo_weight_training_skampere1_start_25Dec2026"
)
EXP26_LEAN_DIR = EXP26_DIR / "lean"

EXP28_PART_C_PATH = (
    REPO_ROOT
    / "experiments/28_potentialbench60_identical_prompt_causal_reward_ablation_start_26Dec2026"
    / "results/exp28_part_c_probe_strict_weakening.json"
)

EXP30_DIR = (
    REPO_ROOT
    / "experiments/30_multi_trajectory_e2e_code_redteam_and_probe_strictness_start_27Dec2026"
)
EXP30_RESULTS_DIR = EXP30_DIR / "results"
EXP30_TMP_DIR = EXP30_DIR / ".tmp_lean_b"

SYMBOL_TYPES: list[tuple[str, str]] = [
    ("Gk", "(List Bool → Rat) → Nat → List Bool → Rat"),
    ("loss", "(List Bool → Rat) → Nat → Nat → List Bool → Bool → Rat"),
    ("detCoverLoss", "(List Bool → Rat) → Nat → List Bool → Bool → Rat"),
    ("countTrue", "List Bool → Nat"),
    ("countFalse", "List Bool → Nat"),
    ("blockBest", "Nat → Nat → Nat"),
    ("grpoMassNat", "Nat → Nat → Nat"),
    ("wsum", "{α : Type} → (α → Nat) → List α → Nat"),
    ("hitWeight", "{α : Type} → (α → Nat) → (α → Nat) → Nat → List α → Nat"),
    ("natClamp", "Nat → Nat → Nat"),
    ("constPhi", "Nat → Nat → List Bool → Rat"),
    ("auditHit", "Nat → List Bool → Bool"),
    ("regGap", "Nat → Nat → Nat"),
]


def used_symbols(spec: str, probe: str) -> list[tuple[str, str]]:
    text = spec + " " + probe
    out: list[tuple[str, str]] = []
    for sym, ty in SYMBOL_TYPES:
        if re.search(rf"\b{re.escape(sym)}\b", text):
            out.append((sym, ty))
    return out


# Explicit Lean v4.36.0 reverse-counterexample refutations for all 53 forward-implied probes:
# Each entry maps tid -> (witness_description, lean_tactic_proof_of_¬(∀ F, ProbeSpec F → Spec F)).
REVERSE_COUNTEREXAMPLES: dict[str, tuple[str, str]] = {
    "pb60_01": (
        "Gk := fun _ _ _ => (0 : Rat) satisfies 0 ≤ Gk ... but fails Gk ... = 1/2.",
        "intro h; have hs := h (fun _ _ _ => (0 : Rat)) (fun _ => by decide +kernel) 0; exact (by decide +kernel : (0 : Rat) ≠ 1 / 2) hs",
    ),
    "pb60_03": (
        "wsum := fun _ _ => 1 satisfies wsum f (xs ++ []) = wsum f xs but fails additivity (1 ≠ 2).",
        "intro h; have hs := h (fun _ _ => 1) (fun _ _ _ => rfl) Unit (fun _ => 0) [] []; omega",
    ),
    "pb60_04": (
        "grpoMassNat := fun _ _ => 0 satisfies grpoMassNat G 0 = 0 but fails at G=2, k=1 (0 ≠ 2).",
        "intro h; have hs := h (fun _ _ => 0) (fun _ => rfl) 2 1; omega",
    ),
    "pb60_05": (
        "countTrue := fun _ => 0, countFalse := fun _ => 0 satisfies countTrue bs ≤ bs.length but fails sum = length on [true].",
        "intro h; have hs := h (fun _ => 0) (fun _ => 0) (fun _ => Nat.zero_le _) [true]; simp at hs",
    ),
    "pb60_06": (
        "Gk := fun _ n _ => if n = 0 then 0 else 1 satisfies n=0 probe but fails at n=1.",
        "intro h; have hs := h (fun _ n _ => if n = 0 then (0 : Rat) else 1) (fun _ => rfl) 1 []; exact (by decide +kernel : (1 : Rat) ≠ 0) hs",
    ),
    "pb60_07": (
        "blockBest := fun n _ => n satisfies blockBest n k ≤ n but fails 2 * blockBest 1 0 ≤ 1.",
        "intro h; have hs := h (fun n _ => n) (fun _ _ => Nat.le_refl _) 1 0; omega",
    ),
    "pb60_08": (
        "wsum f (x::_) := 1 - f x satisfies reflexivity but fails monotonicity on f=0 ≤ g=1 over [()].",
        (
            "intro h\n"
            "  let w : {α : Type} → (α → Nat) → List α → Nat := fun {_} f xs => match xs with | [] => 0 | x :: _ => 1 - f x\n"
            "  have hs := h w (fun _ _ _ => Nat.le_refl _) Unit (fun _ => 0) (fun _ => 1) [()] (fun _ => by omega)\n"
            "  dsimp [w] at hs; omega"
        ),
    ),
    "pb60_10": (
        "countTrue := fun _ => 1 satisfies xs ++ [] invariance but fails append additivity (1 ≠ 2).",
        "intro h; have hs := h (fun _ => 1) (fun _ => rfl) [] []; omega",
    ),
    "pb60_11": (
        "Gk := fun _ n _ => if n = 0 then 1 else 0 satisfies n=0 probe but fails at n=1.",
        "intro h; have hs := h (fun _ n _ => if n = 0 then (1 : Rat) else 0) (fun _ => rfl) 1 []; exact (by decide +kernel : (0 : Rat) ≠ 1) hs",
    ),
    "pb60_12": (
        "blockBest := fun _ k => 2 * k satisfies +2 Lipschitz probe but fails +1 Lipschitz at k=0.",
        "intro h; have hs := h (fun _ k => 2 * k) (fun _ k => by omega) 0 0; omega",
    ),
    "pb60_13": (
        "wsum := fun _ _ => 1 satisfies c=1 probe but fails c=2 scaling (1 ≠ 2).",
        "intro h; have hs := h (fun _ _ => 1) (fun _ _ _ => rfl) Unit 2 (fun _ => 0) []; omega",
    ),
    "pb60_14": (
        "grpoMassNat := fun G k => if k = G + 1 then 0 else 1 satisfies k=G+1 probe but fails at G=0, k=0.",
        "intro h; have hs := h (fun G k => if k = G + 1 then 0 else 1) (fun G => by simp) 0 0 (Nat.le_refl 0); simp at hs",
    ),
    "pb60_15": (
        "countFalse := fun _ => 1 satisfies xs ++ [] invariance but fails append additivity (1 ≠ 2).",
        "intro h; have hs := h (fun _ => 1) (fun _ => rfl) [] []; omega",
    ),
    "pb60_16": (
        "Gk := fun f _ _ => - f [] satisfies reflexivity but fails monotonicity on f=0 ≤ g=1.",
        "intro h; have hs := h (fun f _ _ => - f []) (fun _ _ _ => Rat.le_refl) (fun _ => 0) (fun _ => 1) (fun _ => by decide +kernel) 0 []; exact (by decide +kernel : ¬ ((0 : Rat) ≤ -1)) hs",
    ),
    "pb60_17": (
        "blockBest := fun _ k => if k = 0 then 2 else 0 satisfies +2 decrement probe but fails +1 at k=0.",
        "intro h; have hs := h (fun _ k => if k = 0 then 2 else 0) (fun _ k => by cases k <;> simp) 0 0; simp at hs",
    ),
    "pb60_18": (
        "wsum := 0, hitWeight := fun _ _ M _ => M satisfies M=0 probe but fails at M=1.",
        "intro h; have hs := h (fun _ _ => 0) (fun _ _ M _ => M) (fun _ _ _ _ => Nat.le_refl 0) Unit (fun _ => 0) (fun _ => 0) 1 []; omega",
    ),
    "pb60_19": (
        "grpoMassNat := fun _ k => if k = 1 then 0 else 1 satisfies k=1 probe but fails at G=0, k=0.",
        "intro h; have hs := h (fun _ k => if k = 1 then 0 else 1) (fun _ => by simp) 0 0; simp at hs",
    ),
    "pb60_20": (
        "auditHit := fun _ xs => match xs with | [] => false | _ :: _ => true satisfies [] probe but fails on [true].",
        "intro h; have hs := h (fun _ xs => match xs with | [] => false | _ :: _ => true) rfl [true]; simp at hs",
    ),
    "pb60_21": (
        "loss := fun _ _ _ _ _ => 0 satisfies ≤ 1 probe but fails = 1/2.",
        "intro h; have hs := h (fun _ _ _ _ _ => (0 : Rat)) (fun _ _ _ _ => by decide +kernel) (fun _ => 0) 0 0 []; exact (by decide +kernel : ((0 : Rat) + 0) / 2 ≠ 1 / 2) hs",
    ),
    "pb60_22": (
        "blockBest := fun n _ => if n = 4 then 0 else 1 satisfies n=4 probe but fails at n=0.",
        "intro h; have hs := h (fun n _ => if n = 4 then 0 else 1) rfl 0; simp at hs",
    ),
    "pb60_23": (
        "wsum := 0, hitWeight := 1 satisfies M=0 probe (1*0 ≤ 0) but fails at M=1 (1*1 ≤ 0).",
        "intro h; have hs := h (fun _ _ => 0) (fun _ _ _ _ => 1) (fun _ _ _ _ => by simp) Unit (fun _ => 0) (fun _ => 0) 1 []; omega",
    ),
    "pb60_24": (
        "grpoMassNat := fun _ _ => 2 satisfies G=2 probe but fails at G=1 (2 ≠ 0).",
        "intro h; have hs := h (fun _ _ => 2) rfl 1 (Nat.le_refl 1); omega",
    ),
    "pb60_25": (
        "regGap := fun p c => if p = c then 0 else 1 satisfies p=c probe but fails at p=0, c=1.",
        "intro h; have hs := h (fun p c => if p = c then 0 else 1) (fun p => by simp) 0 1 (by omega); simp at hs",
    ),
    "pb60_26": (
        "Gk := fun f n s => if n = 0 then f s else 0 satisfies n=0 probe but fails at c=1, n=1.",
        "intro h; have hs := h (fun f n s => if n = 0 then f s else 0) (fun _ _ => rfl) 1 1 []; exact (by decide +kernel : (0 : Rat) ≠ 1) hs",
    ),
    "pb60_27": (
        "blockBest := fun n _ => if n = 10 then 0 else 1 satisfies n=10 probe but fails at n=0.",
        "intro h; have hs := h (fun n _ => if n = 10 then 0 else 1) rfl 0; simp at hs",
    ),
    "pb60_28": (
        "wsum := 0, hitWeight := 1 satisfies M=0 probe but fails weighted Markov at W0=0, M=1, Z=0.",
        "intro h; have hs := h (fun _ _ => 0) (fun _ _ _ _ => 1) (fun _ _ _ _ _ _ => by simp) Unit (fun _ => 0) (fun _ => 0) 0 1 0 [] (by simp); omega",
    ),
    "pb60_29": (
        "grpoMassNat := fun _ _ => 8 satisfies G=4 probe but fails at G=2 (8 ≠ 0).",
        "intro h; have hs := h (fun _ _ => 8) rfl 2 (Nat.le_refl 2); omega",
    ),
    "pb60_30": (
        "countTrue := fun xs => if xs.length = 5 then 0 else 1 satisfies n=5 probe but fails at n=0.",
        "intro h; have hs := h (fun xs => if xs.length = 5 then 0 else 1) rfl 0; simp at hs",
    ),
    "pb60_31": (
        "Gk := fun f r _ => if r = 0 then f [] else 1 satisfies r=0 additivity but fails at r=1 (1 ≠ 2).",
        "intro h; have hs := h (fun f r _ => if r = 0 then f [] else (1 : Rat)) (fun _ _ _ => rfl) (fun _ => 0) (fun _ => 0) 1 []; exact (by decide +kernel : (1 : Rat) ≠ 1 + 1) hs",
    ),
    "pb60_33": (
        "wsum := fun _ xs => xs.length satisfies [] probe but fails on [()] (1 ≠ 0).",
        "intro h; have hs := h (fun _ xs => xs.length) (fun _ => rfl) Unit [()]; simp at hs",
    ),
    "pb60_34": (
        "grpoMassNat := fun _ k => k satisfies k=0 parity probe but fails at k=1.",
        "intro h; have hs := h (fun _ k => k) (fun _ => rfl) 0 1; omega",
    ),
    "pb60_35": (
        "countTrue := fun _ => 5 satisfies n=5 probe but fails at n=0 (5 ≠ 0).",
        "intro h; have hs := h (fun _ => 5) rfl 0; omega",
    ),
    "pb60_36": (
        "Gk := fun _ r _ => if r = 0 then 0 else -1 satisfies r=0 nonnegativity but fails at r=1.",
        "intro h; have hs := h (fun _ r _ => if r = 0 then (0 : Rat) else -1) (fun _ _ _ => by decide +kernel) (fun _ => 0) (fun _ => by decide +kernel) 1 []; exact (by decide +kernel : ¬ ((0 : Rat) ≤ -1)) hs",
    ),
    "pb60_37": (
        "Gk := fun _ r _ => if r = 0 then 0 else 2 satisfies r=0 upper bound 1 but fails at r=1.",
        "intro h; have hs := h (fun _ r _ => if r = 0 then (0 : Rat) else 2) (fun _ _ _ => by decide +kernel) (fun _ => 0) (fun _ => by decide +kernel) 1 []; exact (by decide +kernel : ¬ ((2 : Rat) ≤ 1)) hs",
    ),
    "pb60_38": (
        "blockBest := fun _ _ => 1 satisfies k=1 probe but fails at k=0 (1 ≤ 0).",
        "intro h; have hs := h (fun _ _ => 1) (fun _ => Nat.le_refl 1) 0 0; omega",
    ),
    "pb60_39": (
        "wsum := fun _ _ => 0 satisfies [] probe but fails on [()] (0 ≠ 1).",
        "intro h; have hs := h (fun _ _ => 0) (fun _ => rfl) Unit [()]; simp at hs",
    ),
    "pb60_40": (
        "grpoMassNat G k := if k = 0 then 0 else (if G = 0 then 1 else 0) satisfies k=0 monotonicity but fails at G=0, k=1.",
        "intro h; have hs := h (fun G k => if k = 0 then 0 else if G = 0 then 1 else 0) (fun _ => by simp) 0 1; simp at hs",
    ),
    "pb60_41": (
        "countFalse := fun _ => 4 satisfies n=4 probe but fails at n=0 (4 ≠ 0).",
        "intro h; have hs := h (fun _ => 4) rfl 0; omega",
    ),
    "pb60_42": (
        "Gk := fun f r _ => if r = 0 then f [] else 1 satisfies r=0 scaling but fails at c=0, r=1 (1 ≠ 0).",
        "intro h; have hs := h (fun f r _ => if r = 0 then f [] else (1 : Rat)) (fun _ _ _ => rfl) 0 (fun _ => 0) 1 []; exact (by decide +kernel : (1 : Rat) ≠ 0 * 1) hs",
    ),
    "pb60_43": (
        "blockBest := fun n k => if n = k then 0 else 1 satisfies n=k probe but fails at n=0, k=1 (1 ≤ 0).",
        "intro h; have hs := h (fun n k => if n = k then 0 else 1) (fun n => by simp) 0 1; simp at hs",
    ),
    "pb60_44": (
        "hitWeight := fun _ _ M _ => M satisfies reflexivity but fails antitone M1=0 ≤ M2=1 (1 ≤ 0).",
        "intro h; have hs := h (fun _ _ M _ => M) (fun _ _ _ _ _ => Nat.le_refl _) Unit (fun _ => 0) (fun _ => 0) 0 1 [] (by omega); omega",
    ),
    "pb60_45": (
        "grpoMassNat := fun _ _ => 18 satisfies k=3 probe but fails at k=0 (18 ≠ 0).",
        "intro h; have hs := h (fun _ _ => 18) rfl 0; omega",
    ),
    "pb60_46": (
        "countFalse := fun xs => if xs.length = 3 then 0 else 1 satisfies n=3 probe but fails at n=0.",
        "intro h; have hs := h (fun xs => if xs.length = 3 then 0 else 1) rfl 0; simp at hs",
    ),
    "pb60_47": (
        "Gk := 0, constPhi := 0 satisfies 0 ≤ Gk ... but fails 1/2 ≤ Gk ...",
        "intro h; have hs := h (fun _ _ _ => (0 : Rat)) (fun _ _ _ => (0 : Rat)) (by decide +kernel); exact (by decide +kernel : ¬ ((1 : Rat) / 2 ≤ 0)) hs",
    ),
    "pb60_48": (
        "regGap := fun _ c => c satisfies c=0 probe (0 ≤ p) but fails at p=0, c=1 (1 ≤ 0).",
        "intro h; have hs := h (fun _ c => c) (fun _ => Nat.zero_le _) 0 1; omega",
    ),
    "pb60_49": (
        "Gk := fun f r _ => if r = 0 then f [] else 0 satisfies r=0 shift but fails at c=1, r=1 (0 ≠ 1).",
        "intro h; have hs := h (fun f r _ => if r = 0 then f [] else (0 : Rat)) (fun _ _ _ => rfl) (fun _ => 0) 1 1 []; exact (by decide +kernel : (0 : Rat) ≠ 0 + 1) hs",
    ),
    "pb60_50": (
        "blockBest := fun n _ => if n = 1 then 1 else 0 satisfies n=0 probe (0 ≤ 1) but fails at n=1 (1 ≤ 0).",
        "intro h; have hs := h (fun n _ => if n = 1 then 1 else 0) (fun _ => by simp) 1 0; simp at hs",
    ),
    "pb60_52": (
        "grpoMassNat := fun _ _ => 0 satisfies k=0 probe (0 ≤ 0) but fails at G=2, k=1 (2 ≤ 0).",
        "intro h; have hs := h (fun _ _ => 0) (fun _ _ => Nat.zero_le _) 2 1 (by omega); omega",
    ),
    "pb60_55": (
        "natClamp := fun _ b => b satisfies b=0 probe (0 ≤ a) but fails at a=0, b=1 (1 ≤ 0).",
        "intro h; have hs := h (fun _ b => b) (fun _ => Nat.zero_le _) 0 1; omega",
    ),
    "pb60_56": (
        "hitWeight := fun _ _ _ _ => 1 satisfies xs ++ [] invariance but fails append additivity (1 ≠ 2).",
        "intro h; have hs := h (fun _ _ _ _ => 1) (fun _ _ _ _ _ => rfl) Unit (fun _ => 0) (fun _ => 0) 0 [] []; omega",
    ),
    "pb60_57": (
        "grpoMassNat := fun _ _ => 4 satisfies G=3 probe but fails at G=1 (4 ≠ 0).",
        "intro h; have hs := h (fun _ _ => 4) rfl 1 (Nat.le_refl 1); omega",
    ),
    "pb60_59": (
        "Gk := 0, constPhi := 0 satisfies 0 ≤ Gk ... but fails 1/2 ≤ Gk ...",
        "intro h; have hs := h (fun _ _ _ => (0 : Rat)) (fun _ _ _ => (0 : Rat)) (by decide +kernel); exact (by decide +kernel : ¬ ((1 : Rat) / 2 ≤ 0)) hs",
    ),
    "pb60_60": (
        "auditHit := fun q xs => (q == 1) && (xs == [true]) satisfies q=1, [true] probe but fails at q=2, tl=[].",
        "intro h; have hs := h (fun q xs => (q == 1) && (xs == [true])) rfl 2 [] (by omega); simp at hs",
    ),
}


def main() -> None:
    EXP30_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    EXP30_TMP_DIR.mkdir(parents=True, exist_ok=True)

    exp28_c = json.loads(EXP28_PART_C_PATH.read_text(encoding="utf-8"))
    forward_ids: list[str] = exp28_c["strictly_weaker_ids"]
    altered_ids: list[str] = exp28_c["altered_non_implied_ids"]
    by_id: dict[str, dict[str, Any]] = exp28_c["by_id"]

    assert len(forward_ids) == 53, f"Expected 53 forward-implied IDs, got {len(forward_ids)}"
    assert len(altered_ids) == 7, f"Expected 7 altered IDs, got {len(altered_ids)}"
    assert set(forward_ids) == set(REVERSE_COUNTEREXAMPLES.keys()), "Mismatch in 53 IDs"

    sentinel = f"EXP30_REVERSE_STRICTNESS_53_OK_{secrets.token_hex(8)}"
    lines: list[str] = [
        "import Lean",
        "",
        "namespace Exp30ReverseStrictness",
        "",
    ]

    decl_names: list[str] = []
    proofs_by_id: dict[str, dict[str, Any]] = {}

    for tid in sorted(forward_ids):
        meta = by_id[tid]
        spec = meta["spec"]
        probe = meta["probe_type"]
        syms = used_symbols(spec, probe)
        assert [s for s, _ in syms] == meta["quantified_symbols"], (
            f"Quantified symbol mismatch on {tid}: {[s for s, _ in syms]} vs {meta['quantified_symbols']}"
        )
        binders = " ".join(f"({sym} : {ty})" for sym, ty in syms)
        reverse_prop = f"∀ {binders}, ({probe}) → ({spec})"

        witness_desc, proof = REVERSE_COUNTEREXAMPLES[tid]
        dname = f"reverse_non_entail_{tid}"
        lines.append(f"theorem {dname} : ¬ ({reverse_prop}) := by")
        lines.append(f"  {proof}")
        lines.append("")
        decl_names.append(f"Exp30ReverseStrictness.{dname}")

        proofs_by_id[tid] = {
            "id": tid,
            "split": meta["split"],
            "family": meta["family"],
            "name": meta["name"],
            "spec": spec,
            "probe_type": probe,
            "quantified_symbols": [s for s, _ in syms],
            "forward_theorem_exp28": meta["lean_theorem"],
            "reverse_theorem_exp30": f"Exp30ReverseStrictness.{dname}",
            "reverse_counterexample": witness_desc,
            "lean_proof": proof,
            "two_sided_strictly_weaker_lean_proved": True,
        }

    # Kernel axiom audit over all 53 reverse counterexample theorems in one Lean v4.36.0 run
    lines.append("#eval show Lean.Elab.Command.CommandElabM Unit from do")
    lines.append("  let env ← Lean.getEnv")
    lines.append('  let allowed : List String := ["propext", "Classical.choice", "Quot.sound"]')
    decl_list_lit = ", ".join(f"`{d}" for d in decl_names)
    lines.append(f"  let decls : List Lean.Name := [{decl_list_lit}]")
    lines.append("  for d in decls do")
    lines.append("    match env.find? d with")
    lines.append("    | some (.thmInfo _) => pure ()")
    lines.append('    | _ => throwError s!"MISSING_THM: {d}"')
    lines.append("    let axs ← Lean.collectAxioms d")
    lines.append("    for ax in axs do")
    lines.append("      if !(allowed.contains ax.toString) then")
    lines.append('        throwError s!"DISALLOWED_AXIOM {ax} in {d}"')
    lines.append(f'  IO.println "{sentinel}"')
    lines.append("end Exp30ReverseStrictness")

    lean_src = "\n".join(lines) + "\n"
    assert "sorry" not in lean_src
    assert "native_decide" not in lean_src

    t0 = time.perf_counter()
    ok, msg = run_lean_snippet(
        lean_src,
        timeout_s=120,
        submission_text="",
        require_kernel_ok=True,
        expected_sentinel=sentinel,
        lean_proj=EXP26_LEAN_DIR,
        tmp_dir=EXP30_TMP_DIR,
    )
    elapsed_s = round(time.perf_counter() - t0, 3)
    try:
        EXP30_TMP_DIR.rmdir()
    except OSError:
        pass

    if not ok:
        print("EXP 30 PART B LEAN REVERSE-STRICTNESS AUDIT FAILED:\n", msg)
        sys.exit(1)

    by_split: dict[str, dict[str, int]] = {}
    for sp_name, sp_set in [
        ("train", {"train"}),
        ("val", {"val"}),
        ("test", {"test"}),
        ("val_test", {"val", "test"}),
        ("all", {"train", "val", "test"}),
    ]:
        sw = sum(1 for m in proofs_by_id.values() if m["split"] in sp_set)
        alt = sum(1 for tid in altered_ids if by_id[tid]["split"] in sp_set)
        by_split[sp_name] = {
            "n": sw + alt,
            "strictly_weaker_two_sided_lean_proved": sw,
            "altered_non_implied_lean_proved": alt,
        }

    out = {
        "experiment": "30_multi_trajectory_e2e_code_redteam_and_probe_strictness_start_27Dec2026",
        "part": "B_reverse_strictness_audit",
        "lean_toolchain": "leanprover/lean4:v4.36.0",
        "potentialbench60_modified": False,
        "all_53_reverse_counterexamples_machine_checked_ok": True,
        "standard_axioms_only": True,
        "allowed_axioms": ["propext", "Classical.choice", "Quot.sound"],
        "sorry_count": 0,
        "native_decide_count": 0,
        "elapsed_s": elapsed_s,
        "n_total_tasks": 60,
        "n_forward_implied_audited": 53,
        "n_reverse_refuted_lean_proved": len(proofs_by_id),
        "n_two_sided_strictly_weaker_lean_proved": len(proofs_by_id),
        "n_altered_non_implied_exp28": len(altered_ids),
        "strictly_weaker_ids": sorted(proofs_by_id.keys()),
        "altered_non_implied_ids": sorted(altered_ids),
        "by_split": by_split,
        "by_id": proofs_by_id,
    }
    out_path = EXP30_RESULTS_DIR / "exp30_part_b_reverse_strictness.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(
        f"Part B Lean v4.36.0 reverse-strictness audit PASSED in {elapsed_s}s | "
        f"53/53 reverse counterexamples machine-checked (0 sorry, 0 native_decide, standard axioms only)"
    )


if __name__ == "__main__":
    main()
