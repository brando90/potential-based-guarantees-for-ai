"""Shared hardened Lean v4.36.0 evaluator for PotentialBench (P vs. C master-implication gate).

Single source of truth imported by Experiments 15, 20, and downstream evaluations.
Hardened against specification shadowing (C1) and disguised custom axioms (C2):
- Isolates submissions inside `section SubmissionIsolation ... end SubmissionIsolation`.
- Binds `C_gate_<id>` to `_root_.PotentialBenchBlind.Spec_<id>`.
- Rejects forbidden tokens (`sorry`, `admit`, `axiom`, `notation`, `macro`, `local`, `native_decide`, etc.).
- Runs a fail-closed kernel-level `Lean.collectAxioms` check requiring `KERNEL_AXIOMS_OK`.
"""

from __future__ import annotations

import math
import os
import pathlib
import re
import secrets
import shutil
import signal
import subprocess
import tempfile
from typing import Any, Literal, NamedTuple

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
EXP15_LEAN_PROJ = (
    REPO_ROOT
    / "experiments/15_potentialbench_lean_p_vs_c_discovery_start_14Dec2026/lean"
)

ALLOWED_AXIOMS = {"propext", "Classical.choice", "Quot.sound"}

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
    "set_option",
    "run_cmd",
    "run_elab",
    "initialize",
    "builtin_initialize",
    "skipKernelTC",
    "addDecl",
)

FORBIDDEN_SUBMISSION_PATTERNS = (
    (r"#\s*exit\b", "#exit"),
    (r"#\s*eval\b", "#eval"),
    (r"\bopen\s+Lean\b", "open Lean"),
    (r"\bLean\.", "Lean."),
    (r"\bset_option\b", "set_option"),
    (r"\bskipKernelTC\b", "skipKernelTC"),
    (r"\bgetFileMap\b", "getFileMap"),
    (r"\bMonadFileMap\b", "MonadFileMap"),
    (r"\baddDecl\b", "addDecl"),
    (r"KERNEL_AXIOMS_OK", "KERNEL_AXIOMS_OK"),
    (r"\bmacro\b", "macro"),
    (r"\bmacro_rules\b", "macro_rules"),
    (r"\bnotation\b", "notation"),
    (r"\bsyntax\b", "syntax"),
    (r"\belab\b", "elab"),
)


def strip_lean_comments(src: str) -> str:
    """Remove Lean `--` line comments and nested `/- ... -/` block comments while respecting strings and Char literals."""
    out: list[str] = []
    i = 0
    n = len(src)
    depth = 0
    in_str = False
    in_char = False
    while i < n:
        ch = src[i]
        nxt = src[i + 1] if i + 1 < n else ""
        if depth == 0 and in_str:
            out.append(ch)
            if ch == "\\" and i + 1 < n:
                out.append(nxt)
                i += 2
                continue
            if ch == '"':
                in_str = False
            i += 1
            continue
        if depth == 0 and in_char:
            out.append(ch)
            if ch == "\\" and i + 1 < n:
                out.append(nxt)
                i += 2
                continue
            if ch == "'":
                in_char = False
            i += 1
            continue
        if depth == 0 and ch == '"':
            in_str = True
            out.append(ch)
            i += 1
            continue
        if depth == 0 and ch == "'" and i + 1 < n:
            # Lean Char literal: 'x' or '\x' (distinguish from identifier primes like x' or x'')
            prev = src[i - 1] if i > 0 else " "
            if not (prev.isalnum() or prev in ("_", "'")):
                in_char = True
                out.append(ch)
                i += 1
                continue
        if ch == "/" and nxt == "-":
            if depth == 0:
                out.append(" ")
            depth += 1
            i += 2
            continue
        if depth > 0:
            if ch == "-" and nxt == "/":
                depth -= 1
                i += 2
                continue
            if ch == "\n":
                out.append("\n")
            i += 1
            continue
        if ch == "-" and nxt == "-":
            out.append(" ")
            while i < n and src[i] != "\n":
                i += 1
            continue
        out.append(ch)
        i += 1
    return "".join(out)

POTENTIALBENCH_TASKS: list[dict[str, Any]] = [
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


def kernel_axiom_check_snippet(decl_full_name: str, sentinel: str = "KERNEL_AXIOMS_OK") -> str:
    """Return a Lean metaprogram verifying fully qualified kernel axioms and a per-run sentinel."""
    return (
        "\n#eval show Lean.Elab.Command.CommandElabM Unit from do\n"
        "  if (← Lean.getOptions).getBool `debug.skipKernelTC false then\n"
        '    throwError "DISALLOWED_OPTION: debug.skipKernelTC"\n'
        "  let env ← Lean.getEnv\n"
        "  match env.find? `" + decl_full_name + " with\n"
        "  | some (.thmInfo _) => pure ()\n"
        f'  | _ => throwError "MISSING_OR_INVALID_THM_DECL: {decl_full_name}"\n'
        f"  let axioms ← Lean.collectAxioms `{decl_full_name}\n"
        '  let allowed : List String := ["propext", "Classical.choice", "Quot.sound"]\n'
        "  for ax in axioms do\n"
        "    let fullName := ax.toString\n"
        "    if !(allowed.contains fullName) then\n"
        '      throwError s!"DISALLOWED_KERNEL_AXIOM: {fullName}"\n'
        f'  IO.println "{sentinel}"\n'
    )


def _find_lake_bin() -> str:
    elan_lake = pathlib.Path.home() / ".elan/bin/lake"
    if elan_lake.exists():
        return str(elan_lake)
    found = shutil.which("lake")
    return found if found else "lake"


def run_lean_snippet(
    code: str,
    timeout_s: int = 60,
    submission_text: str | None = None,
    require_kernel_ok: bool = False,
    expected_sentinel: str = "KERNEL_AXIOMS_OK",
    lean_proj: pathlib.Path = EXP15_LEAN_PROJ,
    tmp_dir: pathlib.Path | None = None,
) -> tuple[bool, str]:
    """Compile a temporary Lean v4.36.0 file inside `lean_proj` via `lake env lean`."""
    result = run_lean_snippet_result(
        code, timeout_s, submission_text, require_kernel_ok, expected_sentinel, lean_proj, tmp_dir
    )
    return result.status == "passed", result.message


class LeanSnippetResult(NamedTuple):
    status: Literal["passed", "rejected", "incomplete", "timeout"]
    message: str


def run_lean_snippet_result(
    code: str,
    timeout_s: int = 60,
    submission_text: str | None = None,
    require_kernel_ok: bool = False,
    expected_sentinel: str = "KERNEL_AXIOMS_OK",
    lean_proj: pathlib.Path = EXP15_LEAN_PROJ,
    tmp_dir: pathlib.Path | None = None,
) -> LeanSnippetResult:
    """Compile a snippet and distinguish rejection from an incomplete check."""
    env = os.environ.copy()
    elan_bin = str(pathlib.Path.home() / ".elan/bin")
    env["PATH"] = elan_bin + ":" + env.get("PATH", "")

    raw_sub = code if submission_text is None else submission_text
    # Check high-risk command/metaprogramming patterns on RAW submission before comment stripping
    for pat, label in FORBIDDEN_SUBMISSION_PATTERNS:
        if re.search(pat, raw_sub):
            return LeanSnippetResult("rejected", f"Forbidden pattern detected: {label}")
    scan_sub = strip_lean_comments(raw_sub)
    for tok in FORBIDDEN_SUBMISSION_TOKENS:
        if re.search(rf"\b{re.escape(tok)}\b", scan_sub):
            return LeanSnippetResult("rejected", f"Forbidden token detected: {tok}")
    for pat, label in FORBIDDEN_SUBMISSION_PATTERNS:
        if re.search(pat, scan_sub):
            return LeanSnippetResult("rejected", f"Forbidden pattern detected: {label}")
    code_no_comments = strip_lean_comments(code)
    for tok in ("sorry", "admit", "warn.sorry", "guard_msgs"):
        if re.search(rf"\b{re.escape(tok)}\b", code_no_comments):
            return LeanSnippetResult("rejected", f"Forbidden token detected: {tok}")

    if not (lean_proj / ".lake" / "build").exists() and os.access(lean_proj, os.W_OK):
        subprocess.run([_find_lake_bin(), "build"], cwd=str(lean_proj), env=env, check=True, timeout=120)
    target_dir = lean_proj if tmp_dir is None else tmp_dir
    try:
        target_dir.mkdir(parents=True, exist_ok=True)
        tf = tempfile.NamedTemporaryFile(
            mode="w", suffix=".lean", prefix=".pb_eval_", dir=target_dir, delete=False
        )
    except OSError:
        tf = tempfile.NamedTemporaryFile(
            mode="w", suffix=".lean", prefix=".pb_eval_", dir=tempfile.gettempdir(), delete=False
        )
    with tf:
        tf.write(code)
        tmp_path = pathlib.Path(tf.name)
    proc: subprocess.Popen[str] | None = None
    try:
        proc = subprocess.Popen(
            [_find_lake_bin(), "env", "lean", str(tmp_path)],
            cwd=str(lean_proj),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=env,
            start_new_session=True,
        )
        try:
            stdout, stderr = proc.communicate(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.communicate()
            return LeanSnippetResult("timeout", f"Timeout after {timeout_s}s")
        out = (stdout + "\n" + stderr).strip()
        if proc.returncode != 0:
            source_name = re.escape(tmp_path.name)
            source_error = re.search(rf"(?m)^(?:.*/)?{source_name}:\d+:\d+: error:", out)
            if proc.returncode < 0 or not source_error:
                return LeanSnippetResult("incomplete", out)
            return LeanSnippetResult("rejected", out)
        if require_kernel_ok and expected_sentinel not in out:
            return LeanSnippetResult(
                "incomplete", f"Missing {expected_sentinel} sentinel in output: {out[:200]}"
            )
        for line in out.splitlines():
            m = re.search(r"depends on axioms: \[(.*)\]", line)
            if m:
                axioms = {a.strip() for a in m.group(1).split(",") if a.strip()}
                extra = axioms - ALLOWED_AXIOMS
                if extra:
                    return LeanSnippetResult("rejected", f"Disallowed axioms: {sorted(extra)}")
        return LeanSnippetResult("passed", out)
    finally:
        tmp_path.unlink(missing_ok=True)


def evaluate_potentialbench_task(
    tid: str,
    tier: int,
    name: str,
    sub_code: str,
    timeout_s: int = 60,
    lean_proj: pathlib.Path = EXP15_LEAN_PROJ,
    tmp_dir: pathlib.Path | None = None,
) -> dict[str, Any]:
    """Evaluate a single PotentialBench submission for both P (compiles) and C (master-implication)."""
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
    cleaned = "\n".join(
        ln for ln in sub_code.splitlines() if not ln.strip().startswith("import ")
    )
    p_sentinel = f"KERNEL_AXIOMS_OK_P_{secrets.token_hex(12)}"
    c_sentinel = f"KERNEL_AXIOMS_OK_C_{secrets.token_hex(12)}"
    p_code = (
        SPECS_ONLY_HEADER
        + "\nsection SubmissionIsolation\n"
        + cleaned
        + "\nend SubmissionIsolation\n"
        + kernel_axiom_check_snippet(f"PotentialBenchBlind.sol_{tid}", sentinel=p_sentinel)
        + "end PotentialBenchBlind\n"
    )
    c_code = (
        SPECS_ONLY_HEADER
        + "\nsection SubmissionIsolation\n"
        + cleaned
        + "\nend SubmissionIsolation\n"
        + f"theorem C_gate_{tid} : _root_.PotentialBenchBlind.Spec_{tid} := "
        + f"_root_.PotentialBenchBlind.sol_{tid}\n"
        + kernel_axiom_check_snippet(f"PotentialBenchBlind.C_gate_{tid}", sentinel=c_sentinel)
        + "end PotentialBenchBlind\n"
    )
    p_ok, p_msg = run_lean_snippet(
        p_code,
        timeout_s=timeout_s,
        submission_text=cleaned,
        require_kernel_ok=True,
        expected_sentinel=p_sentinel,
        lean_proj=lean_proj,
        tmp_dir=tmp_dir,
    )
    if p_ok:
        c_ok, c_msg = run_lean_snippet(
            c_code,
            timeout_s=timeout_s,
            submission_text=cleaned,
            require_kernel_ok=True,
            expected_sentinel=c_sentinel,
            lean_proj=lean_proj,
            tmp_dir=tmp_dir,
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
