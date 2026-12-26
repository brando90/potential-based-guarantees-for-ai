"""Part A of Experiment 28: Relaxed-Timeout Audit (M1 closure).

Replays all 60 archived Experiment 26 Base submissions (`subs_base.json`) through
the hardened `src/potential_guarantees/potentialbench_eval.py` evaluator with
`timeout_s = 120` and compares against Experiment 26's 45 s timed results.
"""

from __future__ import annotations

import concurrent.futures
import json
import os
import pathlib
import secrets
import sys
import time
from typing import Any

os.environ.setdefault("LEAN_NUM_THREADS", "2")

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from potential_guarantees.potentialbench_eval import (
    kernel_axiom_check_snippet,
    run_lean_snippet,
    wilson_ci,
)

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
EXP28_TMP_DIR = EXP28_DIR / ".tmp_lean_a"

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


def score_one_timed(
    tid: str, spec: str, sub_code: str, timeout_s: int = 120
) -> dict[str, Any]:
    sub_code = (sub_code or "").strip()
    if not sub_code or len(sub_code) > 4000:
        return {
            "id": tid,
            "P": 0,
            "C": 0,
            "p_elapsed_s": 0.0,
            "c_elapsed_s": 0.0,
            "total_elapsed_s": 0.0,
            "timed_out": False,
            "p_log": "Missing or oversized submission",
            "c_log": "Skipped",
            "len": len(sub_code),
        }
    cleaned = "\n".join(
        ln for ln in sub_code.splitlines() if not ln.strip().startswith("import ")
    )
    header = PB60_HEADER + f"\ndef Spec_{tid} : Prop := {spec}\n"
    p_sent = f"KERNEL_AXIOMS_OK_P_{secrets.token_hex(12)}"
    c_sent = f"KERNEL_AXIOMS_OK_C_{secrets.token_hex(12)}"
    p_code = (
        header
        + "\nsection SubmissionIsolation\n"
        + cleaned
        + "\nend SubmissionIsolation\n"
        + kernel_axiom_check_snippet(
            f"PotentialBench60Blind.sol_{tid}", sentinel=p_sent
        )
        + "end PotentialBench60Blind\n"
    )
    c_code = (
        header
        + "\nsection SubmissionIsolation\n"
        + cleaned
        + "\nend SubmissionIsolation\n"
        + f"theorem C_gate_{tid} : _root_.PotentialBench60Blind.Spec_{tid} := "
        + f"_root_.PotentialBench60Blind.sol_{tid}\n"
        + kernel_axiom_check_snippet(
            f"PotentialBench60Blind.C_gate_{tid}", sentinel=c_sent
        )
        + "end PotentialBench60Blind\n"
    )

    t0 = time.perf_counter()
    p_ok, p_msg = run_lean_snippet(
        p_code,
        timeout_s=timeout_s,
        submission_text=cleaned,
        require_kernel_ok=True,
        expected_sentinel=p_sent,
        lean_proj=EXP26_LEAN_DIR,
        tmp_dir=EXP28_TMP_DIR,
    )
    p_elapsed = round(time.perf_counter() - t0, 3)

    if p_ok:
        t1 = time.perf_counter()
        c_ok, c_msg = run_lean_snippet(
            c_code,
            timeout_s=timeout_s,
            submission_text=cleaned,
            require_kernel_ok=True,
            expected_sentinel=c_sent,
            lean_proj=EXP26_LEAN_DIR,
            tmp_dir=EXP28_TMP_DIR,
        )
        c_elapsed = round(time.perf_counter() - t1, 3)
    else:
        c_ok, c_msg = False, "Skipped C-gate because P=0"
        c_elapsed = 0.0

    timed_out = ("Timeout after" in p_msg) or ("Timeout after" in c_msg)
    return {
        "id": tid,
        "P": int(p_ok),
        "C": int(p_ok and c_ok),
        "p_elapsed_s": p_elapsed,
        "c_elapsed_s": c_elapsed,
        "total_elapsed_s": round(p_elapsed + c_elapsed, 3),
        "timed_out": timed_out,
        "p_log": p_msg[:400],
        "c_log": c_msg[:400],
        "len": len(cleaned),
    }


def summarize_subset(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    p_cnt = sum(r["P"] for r in rows)
    c_cnt = sum(r["C"] for r in rows)
    to_cnt = sum(1 for r in rows if r["timed_out"])
    return {
        "n": n,
        "P": p_cnt,
        "C": c_cnt,
        "gap": p_cnt - c_cnt,
        "timeouts": to_cnt,
        "P_rate": p_cnt / n if n else 0.0,
        "C_rate": c_cnt / n if n else 0.0,
        "P_ci": list(wilson_ci(p_cnt, n)),
        "C_ci": list(wilson_ci(c_cnt, n)),
        "max_total_elapsed_s": max((r["total_elapsed_s"] for r in rows), default=0.0),
        "mean_total_elapsed_s": round(
            sum(r["total_elapsed_s"] for r in rows) / n, 3
        )
        if n
        else 0.0,
    }


def main() -> None:
    EXP28_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    EXP28_TMP_DIR.mkdir(parents=True, exist_ok=True)

    specs = {
        t["id"]: t
        for t in json.loads((EXP26_RESULTS_DIR / "pb60_blind_specs.json").read_text())
    }
    subs_base = json.loads((EXP26_RESULTS_DIR / "subs_base.json").read_text())
    exp26_eval = json.loads((EXP26_RESULTS_DIR / "eval_base.json").read_text())["by_id"]

    tids = sorted(specs.keys())
    assert len(tids) == 60, f"Expected 60 tasks, got {len(tids)}"

    t0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        futs = [
            ex.submit(score_one_timed, tid, specs[tid]["spec"], subs_base[tid], 120)
            for tid in tids
        ]
        rows = []
        for idx, fut in enumerate(concurrent.futures.as_completed(futs), 1):
            rows.append(fut.result())
            if idx % 10 == 0 or idx == len(tids):
                print(f"  Part A progress: {idx}/{len(tids)} ({time.perf_counter()-t0:.1f}s)", flush=True)
    rows.sort(key=lambda r: r["id"])
    wall_s = round(time.perf_counter() - t0, 2)

    by_id: dict[str, Any] = {}
    recovered_from_timeout: list[str] = []
    still_failed_non_timeout: list[str] = []
    changed_vs_exp26: list[dict[str, Any]] = []

    for r in rows:
        tid = r["id"]
        meta = specs[tid]
        prev = exp26_eval[tid]
        prev_timed_out = ("Timeout" in prev.get("p_log", "")) or (
            "Timeout" in prev.get("c_log", "")
        )
        r["split"] = meta["split"]
        r["family"] = meta["family"]
        r["exp26_45s_P"] = prev["P"]
        r["exp26_45s_C"] = prev["C"]
        r["exp26_45s_timed_out"] = prev_timed_out
        by_id[tid] = r

        if prev_timed_out and r["C"] == 1:
            recovered_from_timeout.append(tid)
        if r["C"] == 0:
            still_failed_non_timeout.append(tid)
        if (r["P"], r["C"]) != (prev["P"], prev["C"]):
            changed_vs_exp26.append(
                {
                    "id": tid,
                    "split": meta["split"],
                    "exp26_45s": {"P": prev["P"], "C": prev["C"], "timed_out": prev_timed_out},
                    "exp28_120s": {
                        "P": r["P"],
                        "C": r["C"],
                        "timed_out": r["timed_out"],
                        "total_elapsed_s": r["total_elapsed_s"],
                    },
                }
            )

    by_split = {
        "train": summarize_subset([r for r in rows if r["split"] == "train"]),
        "val": summarize_subset([r for r in rows if r["split"] == "val"]),
        "test": summarize_subset([r for r in rows if r["split"] == "test"]),
        "val_test": summarize_subset(
            [r for r in rows if r["split"] in ("val", "test")]
        ),
        "all": summarize_subset(rows),
    }

    out = {
        "timeout_s": 120,
        "workers": 4,
        "wall_elapsed_s": wall_s,
        "exp26_45s_summary": {
            "n": 60,
            "P": sum(v["P"] for v in exp26_eval.values()),
            "C": sum(v["C"] for v in exp26_eval.values()),
            "timeouts": sum(
                1
                for v in exp26_eval.values()
                if ("Timeout" in v.get("p_log", "") or "Timeout" in v.get("c_log", ""))
            ),
        },
        "exp28_120s_by_split": by_split,
        "recovered_from_timeout": sorted(recovered_from_timeout),
        "still_failed_non_timeout": sorted(still_failed_non_timeout),
        "changed_vs_exp26": changed_vs_exp26,
        "by_id": by_id,
    }

    out_path = EXP28_RESULTS_DIR / "exp28_part_a_timeout_audit.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n")
    try:
        EXP28_TMP_DIR.rmdir()
    except OSError:
        pass

    s_all = by_split["all"]
    print(
        f"Part A done in {wall_s}s | 120s Base: P={s_all['P']}/60 C={s_all['C']}/60 "
        f"Timeouts={s_all['timeouts']}/60 | Recovered={len(recovered_from_timeout)} "
        f"{recovered_from_timeout} | Still failed={len(still_failed_non_timeout)} "
        f"{still_failed_non_timeout}"
    )


if __name__ == "__main__":
    main()
