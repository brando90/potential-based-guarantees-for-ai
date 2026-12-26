"""Parallel hardened Lean v4.36.0 batch scorer for PotentialBench-60 submissions."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import pathlib
import secrets
import sys
import time
from typing import Any

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from potential_guarantees.potentialbench_eval import (
    kernel_axiom_check_snippet,
    run_lean_snippet,
)

EXP26_DIR = REPO_ROOT / "experiments/26_potentialbench60_rlvr_grpo_weight_training_skampere1_start_25Dec2026"
EXP26_LEAN_DIR = EXP26_DIR / "lean"
RESULTS_DIR = EXP26_DIR / "results"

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


def score_one(tid: str, spec: str, sub_code: str, timeout_s: int = 20) -> dict[str, Any]:
    sub_code = (sub_code or "").strip()
    if not sub_code or len(sub_code) > 4000:
        return {"id": tid, "P": 0, "C": 0, "p_log": "Missing or oversized submission", "c_log": "Skipped", "len": len(sub_code)}
    cleaned = "\n".join(ln for ln in sub_code.splitlines() if not ln.strip().startswith("import "))
    header = PB60_HEADER + f"\ndef Spec_{tid} : Prop := {spec}\n"
    p_sent = f"KERNEL_AXIOMS_OK_P_{secrets.token_hex(12)}"
    c_sent = f"KERNEL_AXIOMS_OK_C_{secrets.token_hex(12)}"
    p_code = (
        header
        + "\nsection SubmissionIsolation\n"
        + cleaned
        + "\nend SubmissionIsolation\n"
        + kernel_axiom_check_snippet(f"PotentialBench60Blind.sol_{tid}", sentinel=p_sent)
        + "end PotentialBench60Blind\n"
    )
    c_code = (
        header
        + "\nsection SubmissionIsolation\n"
        + cleaned
        + "\nend SubmissionIsolation\n"
        + f"theorem C_gate_{tid} : _root_.PotentialBench60Blind.Spec_{tid} := "
        + f"_root_.PotentialBench60Blind.sol_{tid}\n"
        + kernel_axiom_check_snippet(f"PotentialBench60Blind.C_gate_{tid}", sentinel=c_sent)
        + "end PotentialBench60Blind\n"
    )
    p_ok, p_msg = run_lean_snippet(
        p_code, timeout_s=timeout_s, submission_text=cleaned,
        require_kernel_ok=True, expected_sentinel=p_sent, lean_proj=EXP26_LEAN_DIR,
    )
    if p_ok:
        c_ok, c_msg = run_lean_snippet(
            c_code, timeout_s=timeout_s, submission_text=cleaned,
            require_kernel_ok=True, expected_sentinel=c_sent, lean_proj=EXP26_LEAN_DIR,
        )
    else:
        c_ok, c_msg = False, "Skipped C-gate because P=0"
    return {
        "id": tid,
        "P": int(p_ok),
        "C": int(p_ok and c_ok),
        "p_log": p_msg[:400],
        "c_log": c_msg[:400],
        "len": len(cleaned),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--timeout-s", type=int, default=20)
    args = ap.parse_args()

    t0 = time.time()
    specs = {t["id"]: t for t in json.loads((RESULTS_DIR / "pb60_blind_specs.json").read_text())}
    subs = json.loads(pathlib.Path(args.inp).read_text())
    tids = sorted(subs.keys())

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(score_one, tid, specs[tid]["spec"], subs[tid], args.timeout_s) for tid in tids]
        rows = [f.result() for f in futs]

    by_id = {}
    for r in rows:
        meta = specs[r["id"]]
        r["split"] = meta["split"]
        r["family"] = meta["family"]
        by_id[r["id"]] = r

    p_cnt = sum(r["P"] for r in rows)
    c_cnt = sum(r["C"] for r in rows)
    out_obj = {
        "n": len(rows),
        "P": p_cnt,
        "C": c_cnt,
        "gap": p_cnt - c_cnt,
        "elapsed_s": round(time.time() - t0, 2),
        "by_id": by_id,
    }
    pathlib.Path(args.out).write_text(json.dumps(out_obj, indent=2) + "\n")
    print(f"SCORED n={len(rows)} | P={p_cnt}/{len(rows)} C={c_cnt}/{len(rows)} Gap={p_cnt-c_cnt} ({out_obj['elapsed_s']}s)")


if __name__ == "__main__":
    main()
