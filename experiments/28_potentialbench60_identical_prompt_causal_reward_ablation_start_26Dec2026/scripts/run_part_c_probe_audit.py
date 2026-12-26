"""Part C of Experiment 28: Lean v4.36.0 Machine-Checked Strict-Weakening Probe Audit (M3 closure).

Without modifying `lean/PotentialBasedGuarantees/PotentialBench60.lean`, this script
audits every single one of the 60 frozen PotentialBench-60 probes by quantifying over
uninterpreted benchmark helper symbols in Lean v4.36.0:
  - `strictly_weaker_lean_proved`: Lean v4.36.0 machine-checks
        ∀ (F ...), Spec_pb60_<i>(F) → ProbeSpec_pb60_<i>(F)
    using only standard axioms (`propext`, `Classical.choice`, `Quot.sound`), proving
    that the probe is logically implied by the specification without unfolding domain
    definitions.
  - `altered_non_implied`: Lean v4.36.0 machine-checks
        ¬ (∀ (F ...), Spec_pb60_<i>(F) → ProbeSpec_pb60_<i>(F))
    by exhibiting an explicit counterexample interpretation of `F` satisfying
    `Spec_pb60_<i>(F)` while falsifying `ProbeSpec_pb60_<i>(F)`.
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
EXP26_RESULTS_DIR = EXP26_DIR / "results"

EXP28_DIR = (
    REPO_ROOT
    / "experiments/28_potentialbench60_identical_prompt_causal_reward_ablation_start_26Dec2026"
)
EXP28_RESULTS_DIR = EXP28_DIR / "results"
EXP28_TMP_DIR = EXP28_DIR / ".tmp_lean_c"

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


# Explicit Lean v4.36.0 proofs for tasks where generic specialization needs a small tactic
ENTAIL_PROOF_OVERRIDES: dict[str, str] = {
    "pb60_01": "intro h n; rw [h n]; decide +kernel",
    "pb60_03": "intro _ α f xs; simp",
    "pb60_04": "intro h G; simpa using h G 0",
    "pb60_05": "intro h bs; have := h bs; omega",
    "pb60_06": "intro h s; exact h 0 s",
    "pb60_07": "intro h n k; have := h n k; omega",
    "pb60_08": "intro h α f xs; exact h α f f xs (fun _ => Nat.le_refl _)",
    "pb60_10": "intro _ xs; simp",
    "pb60_11": "intro h s; exact h 0 s",
    "pb60_12": "intro h n k; have := h n k; omega",
    "pb60_13": "intro _ α f xs; simp",
    "pb60_14": "intro h G; exact h G (G + 1) (Nat.le_succ G)",
    "pb60_15": "intro _ xs; simp",
    "pb60_16": "intro h f r s; exact h f f (fun _ => Rat.le_refl) r s",
    "pb60_17": "intro h n k; have := h n k; omega",
    "pb60_18": "intro h α w W1 xs; exact h α w W1 0 xs",
    "pb60_19": "intro h G; exact h G 1",
    "pb60_20": "intro h; exact h []",
    "pb60_21": "intro h φ n r s; rw [h φ n r s]; decide +kernel",
    "pb60_22": "intro h; exact h 4",
    "pb60_23": "intro h α w W1 xs; exact h α w W1 0 xs",
    "pb60_24": "intro h; exact h 2 (by omega)",
    "pb60_25": "intro h p; exact h p p (Nat.le_refl p)",
    "pb60_26": "intro h c s; exact h c 0 s",
    "pb60_27": "intro h; exact h 10",
    "pb60_28": "intro _ α w W1 W0 Z xs; simp",
    "pb60_29": "intro h; exact h 4 (by omega)",
    "pb60_30": "intro h; exact h 5",
    "pb60_31": "intro h f g s; exact h f g 0 s",
    "pb60_33": "intro h α; exact h α []",
    "pb60_34": "intro h G; exact h G 0",
    "pb60_35": "intro h; exact h 5",
    "pb60_36": "intro h f hf s; exact h f hf 0 s",
    "pb60_37": "intro h f hf s; exact h f hf 0 s",
    "pb60_38": "intro h n; exact h n 1",
    "pb60_39": "intro h α; exact h α []",
    "pb60_40": "intro h G; exact h G 0",
    "pb60_41": "intro h; exact h 4",
    "pb60_42": "intro h c f s; exact h c f 0 s",
    "pb60_43": "intro h n; simpa using h n n",
    "pb60_44": "intro h α w W1 M xs; exact h α w W1 M M xs (Nat.le_refl M)",
    "pb60_45": "intro h; simpa using h 3",
    "pb60_46": "intro h; exact h 3",
    "pb60_47": "intro h; exact Rat.le_trans (by decide +kernel) h",
    "pb60_48": "intro h p; exact h p 0",
    "pb60_49": "intro h f c s; exact h f c 0 s",
    "pb60_50": "intro h k; exact h 0 k",
    "pb60_52": "intro h G hG; simp",
    "pb60_55": "intro h a; exact h a 0",
    "pb60_56": "intro _ α w W1 M xs; simp",
    "pb60_57": "intro h; simpa using h 3 (by omega)",
    "pb60_59": "intro h; exact Rat.le_trans (by decide +kernel) h",
    "pb60_60": "intro h; exact h 1 [] (by omega)",
}

# Explicit Lean v4.36.0 counterexample refutations for non-implied probes
NON_IMPLIED_REFUTATIONS: dict[str, tuple[str, str]] = {
    "pb60_02": (
        "Symmetry (`blockBest n k = blockBest n (n - k)`) does not entail boundary value (`blockBest n 0 = 0`); counterexample `blockBest := fun _ _ => 1`.",
        "intro h; have h0 := h (fun _ _ => 1) (fun _ _ _ => rfl) 0; omega",
    ),
    "pb60_09": (
        "Symmetry (`grpoMassNat G k = grpoMassNat G (G - k)`) does not entail boundary value (`grpoMassNat G G = 0`); counterexample `grpoMassNat := fun _ _ => 1`.",
        "intro h; have h0 := h (fun _ _ => 1) (fun _ _ _ => rfl) 0; omega",
    ),
    "pb60_32": (
        "Commutativity (`natClamp a b = natClamp b a`) does not entail idempotence (`natClamp a a = a`); counterexample `natClamp := fun _ _ => 0`.",
        "intro h; have h1 := h (fun _ _ => 0) (fun _ _ => rfl) 1; omega",
    ),
    "pb60_51": (
        "Pointwise additivity of `wsum` does not entail `wsum _ [] = 0`; counterexample `wsum f _ := if h : Nonempty α then f (Classical.choice h) else 0` at `α = Unit, f = g = fun _ => 1`.",
        (
            "intro h\n"
            "  let w : {α : Type} → (α → Nat) → List α → Nat := fun {α} f _ =>\n"
            "    @dite _ (Nonempty α) (Classical.propDecidable _) (fun hn => f (Classical.choice hn)) (fun _ => 0)\n"
            "  have hspec : ∀ (α : Type) (f g : α → Nat) (xs : List α), w (fun x => f x + g x) xs = w f xs + w g xs := by\n"
            "    intro α f g xs; dsimp [w]; split <;> omega\n"
            "  have hp := h w hspec Unit (fun _ => 1) (fun _ => 1)\n"
            "  have hne : Nonempty Unit := ⟨()⟩\n"
            "  dsimp [w] at hp\n"
            "  split at hp\n"
            "  · omega\n"
            "  · contradiction"
        ),
    ),
    "pb60_53": (
        "Reverse-invariance (`countTrue bs.reverse = countTrue bs`) does not entail concrete value `countTrue [true, false].reverse = 1`; counterexample `countTrue := fun _ => 0`.",
        "intro h; have h0 := h (fun _ => 0) (fun _ => rfl); omega",
    ),
    "pb60_54": (
        "Lower bound (`0 ≤ detCoverLoss`) does not entail upper bound (`detCoverLoss ≤ 2`); direction-altered probe refuted by `detCoverLoss := fun _ _ _ _ => 3`.",
        (
            "intro h\n"
            "  have hspec : ∀ (φ : List Bool → Rat) (r : Nat) (s : List Bool) (y : Bool), (0 : Rat) ≤ (3 : Rat) := by\n"
            "    intro _ _ _ _; decide\n"
            "  have hp := h (fun _ _ _ _ => (3 : Rat)) hspec (fun _ => 0) 0 [] false\n"
            "  have hnot : ¬ ((3 : Rat) ≤ 2) := by decide\n"
            "  exact hnot hp"
        ),
    ),
    "pb60_58": (
        "Reverse-invariance (`countFalse bs.reverse = countFalse bs`) does not entail concrete value `countFalse [true, false].reverse = 1`; counterexample `countFalse := fun _ => 0`.",
        "intro h; have h0 := h (fun _ => 0) (fun _ => rfl); omega",
    ),
}


def main() -> None:
    EXP28_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    EXP28_TMP_DIR.mkdir(parents=True, exist_ok=True)

    tasks = json.loads((EXP26_RESULTS_DIR / "potentialbench60_tasks.json").read_text())
    assert len(tasks) == 60

    sentinel = f"PROBE_AUDIT_ALL60_OK_{secrets.token_hex(8)}"
    lines: list[str] = [
        "import Lean",
        "",
        "namespace Exp28ProbeAudit",
        "",
    ]

    decl_names: list[str] = []
    meta_by_id: dict[str, dict[str, Any]] = {}

    for t in tasks:
        tid = t["id"]
        spec = t["spec"]
        probe = t["probe_type"]
        syms = used_symbols(spec, probe)
        binders = " ".join(f"({sym} : {ty})" for sym, ty in syms)
        entail_prop = f"∀ {binders}, ({spec}) → ({probe})"

        if tid in ENTAIL_PROOF_OVERRIDES:
            dname = f"entail_{tid}"
            proof = ENTAIL_PROOF_OVERRIDES[tid]
            lines.append(f"theorem {dname} {binders} : ({spec}) → ({probe}) := by")
            lines.append(f"  {proof}")
            lines.append("")
            decl_names.append(f"Exp28ProbeAudit.{dname}")
            meta_by_id[tid] = {
                "id": tid,
                "split": t["split"],
                "family": t["family"],
                "name": t["name"],
                "spec": spec,
                "probe_type": probe,
                "quantified_symbols": [s for s, _ in syms],
                "classification": "strictly_weaker_lean_proved",
                "lean_theorem": f"Exp28ProbeAudit.{dname}",
                "reason": "Machine-checked logical implication Spec → ProbeSpec under uninterpreted domain symbols.",
            }
        elif tid in NON_IMPLIED_REFUTATIONS:
            dname = f"non_entail_{tid}"
            reason, proof = NON_IMPLIED_REFUTATIONS[tid]
            lines.append(f"theorem {dname} : ¬ ({entail_prop}) := by")
            lines.append(f"  {proof}")
            lines.append("")
            decl_names.append(f"Exp28ProbeAudit.{dname}")
            meta_by_id[tid] = {
                "id": tid,
                "split": t["split"],
                "family": t["family"],
                "name": t["name"],
                "spec": spec,
                "probe_type": probe,
                "quantified_symbols": [s for s, _ in syms],
                "classification": "altered_non_implied",
                "lean_theorem": f"Exp28ProbeAudit.{dname}",
                "reason": reason,
            }
        else:
            raise ValueError(f"Unclassified task {tid}")

    # Kernel axiom audit over all 60 theorems in one Lean invocation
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
    lines.append("end Exp28ProbeAudit")

    lean_src = "\n".join(lines) + "\n"
    t0 = time.perf_counter()
    ok, msg = run_lean_snippet(
        lean_src,
        timeout_s=120,
        submission_text="",  # audit script itself uses Lean.collectAxioms
        require_kernel_ok=True,
        expected_sentinel=sentinel,
        lean_proj=EXP26_LEAN_DIR,
        tmp_dir=EXP28_TMP_DIR,
    )
    elapsed_s = round(time.perf_counter() - t0, 3)
    try:
        EXP28_TMP_DIR.rmdir()
    except OSError:
        pass

    if not ok:
        print("PART C LEAN AUDIT FAILED:\n", msg)
        sys.exit(1)

    strictly_weaker = [
        tid for tid, m in sorted(meta_by_id.items())
        if m["classification"] == "strictly_weaker_lean_proved"
    ]
    non_implied = [
        tid for tid, m in sorted(meta_by_id.items())
        if m["classification"] == "altered_non_implied"
    ]

    by_split = {}
    for sp_name, sp_set in [
        ("train", {"train"}),
        ("val", {"val"}),
        ("test", {"test"}),
        ("val_test", {"val", "test"}),
        ("all", {"train", "val", "test"}),
    ]:
        sub = [m for m in meta_by_id.values() if m["split"] in sp_set]
        sw = sum(1 for m in sub if m["classification"] == "strictly_weaker_lean_proved")
        ni = sum(1 for m in sub if m["classification"] == "altered_non_implied")
        by_split[sp_name] = {
            "n": len(sub),
            "strictly_weaker_lean_proved": sw,
            "altered_non_implied": ni,
        }

    out = {
        "lean_toolchain": "leanprover/lean4:v4.36.0",
        "potentialbench60_modified": False,
        "all_60_machine_checked_ok": True,
        "standard_axioms_only": True,
        "elapsed_s": elapsed_s,
        "n_tasks": 60,
        "strictly_weaker_lean_proved_count": len(strictly_weaker),
        "altered_non_implied_count": len(non_implied),
        "strictly_weaker_ids": strictly_weaker,
        "altered_non_implied_ids": non_implied,
        "pb60_54_classification": meta_by_id["pb60_54"]["classification"],
        "pb60_54_reason": meta_by_id["pb60_54"]["reason"],
        "by_split": by_split,
        "by_id": meta_by_id,
    }
    out_path = EXP28_RESULTS_DIR / "exp28_part_c_probe_strict_weakening.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n")
    print(
        f"Part C Lean v4.36.0 audit PASSED in {elapsed_s}s | "
        f"strictly_weaker_lean_proved={len(strictly_weaker)}/60 | "
        f"altered_non_implied={len(non_implied)}/60 ({non_implied})"
    )


if __name__ == "__main__":
    main()
