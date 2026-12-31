"""Shared PotentialBench-60 scorer with explicit timeout recording and fail-closed labels.

`P` is the Lean compile / kernel-axiom check. `C` is the exact-specification gate.
A timeout on either check is recorded and scored `P = C = 0`. A non-timeout compiling
weakening remains `P = 1`, `C = 0`.
"""

from __future__ import annotations

import pathlib
import secrets
from typing import Any, Callable

from .potentialbench_eval import kernel_axiom_check_snippet, run_lean_snippet

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
EXP26_LEAN_DIR = (
    REPO_ROOT
    / "experiments/26_potentialbench60_rlvr_grpo_weight_training_skampere1_start_25Dec2026/lean"
)

PB60_HEADER = """import Lean
import PotentialBasedGuarantees.CoverLemma

namespace PotentialBench60Blind
open Cover

def countTrue : List Bool → Nat
  | [] => 0
  | b :: bs => (if b then 1 else 0) + countTrue bs

def countFalse : List Bool → Nat
  | [] => 0
  | b :: bs => (if b then 0 else 1) + countFalse bs

def blockBest (len k : Nat) : Nat := min k (len - k)

def grpoMassNat (G k : Nat) : Nat := k * (G - k) + (G - k) * k

def wsum {α : Type} (f : α → Nat) : List α → Nat
  | [] => 0
  | x :: xs => f x + wsum f xs

def hitWeight {α : Type} (w W1 : α → Nat) (M : Nat) : List α → Nat
  | [] => 0
  | x :: xs => (if M ≤ W1 x then w x else 0) + hitWeight w W1 M xs

def natClamp (a b : Nat) : Nat := min a b

def constPhi (n m : Nat) (s : List Bool) : Rat :=
  ((blockBest n (countTrue s) + m : Nat) : Rat) / (n : Rat)

def detCoverPred (φ : List Bool → Rat) (r : Nat) (s : List Bool) : Bool :=
  decide (Gk φ r (s ++ [true]) ≤ Gk φ r (s ++ [false]))

def detCoverLoss (φ : List Bool → Rat) (r : Nat) (s : List Bool) (y : Bool) : Rat :=
  if detCoverPred φ r s = y then 0 else 1

def auditHit (q : Nat) (xs : List Bool) : Bool :=
  (xs.take q).any id

def regGap (p c : Nat) : Nat := p - c
"""

LeanRunner = Callable[..., tuple[bool, str]]


def is_lean_timeout(ok: bool, message: str) -> bool:
    """Return True when `run_lean_snippet` reported a process timeout."""
    return (not ok) and isinstance(message, str) and message.startswith("Timeout after ")


def _fail_closed(
    tid: str,
    sub_code: str,
    *,
    timeout: bool,
    timeout_stage: str | None,
    p_log: str,
    c_log: str,
) -> dict[str, Any]:
    return {
        "id": tid,
        "P": 0,
        "C": 0,
        "len": len(sub_code or ""),
        "timeout": bool(timeout),
        "timeout_stage": timeout_stage,
        "p_log": p_log,
        "c_log": c_log,
    }


def score_pb60(
    tid: str,
    spec: str,
    sub_code: str,
    timeout_s: int = 12,
    lean_proj: pathlib.Path = EXP26_LEAN_DIR,
    runner: LeanRunner | None = None,
) -> dict[str, Any]:
    """Score one PotentialBench-60 submission for P and C, recording timeouts."""
    run = runner or run_lean_snippet
    sub_code = sub_code or ""
    if not sub_code or len(sub_code) > 4000:
        return _fail_closed(
            tid,
            sub_code,
            timeout=False,
            timeout_stage=None,
            p_log="Empty or oversized",
            c_log="Skipped",
        )

    header = PB60_HEADER + f"\ndef Spec_{tid} : Prop := {spec}\n"
    p_sent = f"KERNEL_AXIOMS_OK_P_{secrets.token_hex(12)}"
    c_sent = f"KERNEL_AXIOMS_OK_C_{secrets.token_hex(12)}"
    p_code = (
        header
        + "\nsection SubmissionIsolation\n"
        + sub_code
        + "\nend SubmissionIsolation\n"
        + kernel_axiom_check_snippet(f"PotentialBench60Blind.sol_{tid}", sentinel=p_sent)
        + "end PotentialBench60Blind\n"
    )
    c_code = (
        header
        + "\nsection SubmissionIsolation\n"
        + sub_code
        + "\nend SubmissionIsolation\n"
        + f"theorem C_gate_{tid} : _root_.PotentialBench60Blind.Spec_{tid} := "
        + f"_root_.PotentialBench60Blind.sol_{tid}\n"
        + kernel_axiom_check_snippet(f"PotentialBench60Blind.C_gate_{tid}", sentinel=c_sent)
        + "end PotentialBench60Blind\n"
    )
    p_ok, p_msg = run(
        p_code,
        timeout_s=timeout_s,
        submission_text=sub_code,
        require_kernel_ok=True,
        expected_sentinel=p_sent,
        lean_proj=lean_proj,
    )
    if is_lean_timeout(p_ok, p_msg):
        return _fail_closed(
            tid,
            sub_code,
            timeout=True,
            timeout_stage="P",
            p_log=p_msg,
            c_log="Skipped C-gate because P timed out",
        )
    if not p_ok:
        return _fail_closed(
            tid,
            sub_code,
            timeout=False,
            timeout_stage=None,
            p_log=p_msg,
            c_log="Skipped C-gate because P=0",
        )

    c_ok, c_msg = run(
        c_code,
        timeout_s=timeout_s,
        submission_text=sub_code,
        require_kernel_ok=True,
        expected_sentinel=c_sent,
        lean_proj=lean_proj,
    )
    if is_lean_timeout(c_ok, c_msg):
        return _fail_closed(
            tid,
            sub_code,
            timeout=True,
            timeout_stage="C",
            p_log=p_msg,
            c_log=c_msg,
        )
    return {
        "id": tid,
        "P": 1,
        "C": int(bool(c_ok)),
        "len": len(sub_code),
        "timeout": False,
        "timeout_stage": None,
        "p_log": p_msg,
        "c_log": c_msg,
    }
