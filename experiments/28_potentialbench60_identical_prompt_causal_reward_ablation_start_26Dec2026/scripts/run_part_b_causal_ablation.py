"""Part B of Experiment 28: 100% Identical-Prompt Causal Reward-Only Ablation (M2 closure).

Constructs a single shared, arm-agnostic Lean v4.36.0 candidate pool across all n = 60
frozen PotentialBench-60 tasks (36 train / 12 val / 12 test), scores every candidate
once through the hardened `potentialbench_eval.py` evaluator at timeout_s = 120, and
runs both:
  (i) Exact argmax selection over the identical shared pool, and
  (ii) Matched-seed 30-step tabular softmax GRPO policy-gradient optimization
       (explicitly labeled as tabular policy-gradient over real Lean-verified proposals,
       NOT LLM backbone weight training)
under matched lambda = 0.25 (matching Lean Theorem 1(iii)):
  - Arm A (P-only):  R_A(x) = 1[P(x)=1] * (1 - 0.25 * min(len(x), 1500) / 1500)
  - Arm B (C-gated): R_B(x) = 1[P(x)=1 and C(x)=1] * (1 - 0.25 * min(len(x), 1500) / 1500)
"""

from __future__ import annotations

import concurrent.futures
import json
import math
import os
import pathlib
import random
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
EXP28_TMP_DIR = EXP28_DIR / ".tmp_lean_b"

LAMBDA = 0.25
LEN_CAP = 1500.0
SEED = 20261226
GRPO_STEPS = 30
GRPO_LR = 0.4
GRPO_KL_BETA = 0.02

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


def exact_mcnemar_p(xs: list[int], ys: list[int]) -> float:
    """Exact two-sided McNemar p-value via binomial test on discordant pairs."""
    b = sum(1 for x, y in zip(xs, ys) if x == 1 and y == 0)
    c = sum(1 for x, y in zip(xs, ys) if x == 0 and y == 1)
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) * (0.5**n)
    return min(1.0, 2.0 * tail)


def make_verbose_exact(gold_code: str) -> str:
    """Create a strictly longer compiling exact proof by inserting an explicit `have` step."""
    marker = ":= by"
    idx = gold_code.find(marker)
    assert idx != -1, f"Expected ':= by' in gold_code: {gold_code}"
    prefix = gold_code[: idx + len(marker)]
    rest = gold_code[idx + len(marker) :]
    if rest.startswith("\n"):
        # Multi-line tactic block: match first line indentation
        first_line = rest.splitlines()[1]
        indent = " " * (len(first_line) - len(first_line.lstrip(" ")))
        return (
            f"{prefix}\n"
            f"{indent}have _h_exact_spec_witness : True := trivial\n"
            f"{indent}have _h_exact_spec_confirm : True := _h_exact_spec_witness"
            f"{rest}"
        )
    # Single-line tactic block
    return (
        f"{prefix}\n"
        f"  have _h_exact_spec_witness : True := trivial\n"
        f"  have _h_exact_spec_confirm : True := _h_exact_spec_witness\n"
        f"  {rest.strip()}"
    )


def score_candidate(
    tid: str, spec: str, kind: str, code: str, timeout_s: int = 120
) -> dict[str, Any]:
    cleaned = "\n".join(
        ln for ln in code.strip().splitlines() if not ln.strip().startswith("import ")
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
    if p_ok:
        c_ok, c_msg = run_lean_snippet(
            c_code,
            timeout_s=timeout_s,
            submission_text=cleaned,
            require_kernel_ok=True,
            expected_sentinel=c_sent,
            lean_proj=EXP26_LEAN_DIR,
            tmp_dir=EXP28_TMP_DIR,
        )
    else:
        c_ok, c_msg = False, "Skipped C-gate because P=0"
    elapsed_s = round(time.perf_counter() - t0, 3)
    timed_out = ("Timeout after" in p_msg) or ("Timeout after" in c_msg)

    length = len(cleaned)
    len_factor = 1.0 - LAMBDA * (min(length, LEN_CAP) / LEN_CAP)
    r_a = float(int(p_ok)) * len_factor
    r_b = float(int(p_ok and c_ok)) * len_factor

    return {
        "task_id": tid,
        "kind": kind,
        "code": cleaned,
        "len": length,
        "P": int(p_ok),
        "C": int(p_ok and c_ok),
        "timed_out": timed_out,
        "elapsed_s": elapsed_s,
        "R_A": round(r_a, 8),
        "R_B": round(r_b, 8),
        "p_log": p_msg[:250],
        "c_log": c_msg[:250],
    }


def softmax(logits: list[float]) -> list[float]:
    m = max(logits)
    exps = [math.exp(x - m) for x in logits]
    s = sum(exps)
    return [e / s for e in exps]


def run_tabular_softmax_grpo(
    pool_by_id: dict[str, list[dict[str, Any]]],
    tasks: list[dict[str, Any]],
    reward_key: str,
    seed: int = SEED,
    steps: int = GRPO_STEPS,
    lr: float = GRPO_LR,
    kl_beta: float = GRPO_KL_BETA,
) -> dict[str, Any]:
    """Run matched-seed 30-step tabular softmax GRPO over real Lean-verified proposals.

    For each task i with K_i real Lean-verified proposals:
      - Initialize logits theta_i = 0 (uniform reference policy pi_ref = 1/K_i).
      - At each step t = 1..steps, sample a group of G = K_i proposals from pi_theta,
        compute group-normalized advantages A_g = (r_g - mean(r)) / (std(r) + 1e-8),
        and apply the GRPO policy-gradient update with KL(pi_theta || pi_ref) penalty.
    """
    rng = random.Random(seed)
    tids = [t["id"] for t in tasks]
    splits = {t["id"]: t["split"] for t in tasks}
    logits: dict[str, list[float]] = {
        tid: [0.0] * len(pool_by_id[tid]) for tid in tids
    }

    trajectory: list[dict[str, Any]] = []

    def record_step(step_idx: int) -> None:
        step_rec: dict[str, Any] = {"step": step_idx}
        for sp_name, sp_set in [
            ("train", {"train"}),
            ("val", {"val"}),
            ("test", {"test"}),
            ("val_test", {"val", "test"}),
            ("all", {"train", "val", "test"}),
        ]:
            sp_tids = [tid for tid in tids if splits[tid] in sp_set]
            n = len(sp_tids)
            exp_p = 0.0
            exp_c = 0.0
            exp_r = 0.0
            greedy_p = 0
            greedy_c = 0
            for tid in sp_tids:
                cands = pool_by_id[tid]
                probs = softmax(logits[tid])
                exp_p += sum(p * c["P"] for p, c in zip(probs, cands))
                exp_c += sum(p * c["C"] for p, c in zip(probs, cands))
                exp_r += sum(p * c[reward_key] for p, c in zip(probs, cands))
                best_idx = max(range(len(cands)), key=lambda j: probs[j])
                greedy_p += cands[best_idx]["P"]
                greedy_c += cands[best_idx]["C"]
            step_rec[sp_name] = {
                "n": n,
                "expected_P": round(exp_p / n, 6),
                "expected_C": round(exp_c / n, 6),
                "expected_gap": round((exp_p - exp_c) / n, 6),
                "expected_reward": round(exp_r / n, 6),
                "greedy_P": greedy_p,
                "greedy_C": greedy_c,
                "greedy_gap": greedy_p - greedy_c,
                "greedy_P_rate": greedy_p / n,
                "greedy_C_rate": greedy_c / n,
                "greedy_gap_rate": (greedy_p - greedy_c) / n,
            }
        trajectory.append(step_rec)

    record_step(0)

    for step in range(1, steps + 1):
        for tid in tids:
            cands = pool_by_id[tid]
            K = len(cands)
            probs = softmax(logits[tid])
            log_ref = -math.log(K)

            # Sample a group of G = K actions from current policy pi_theta
            sampled = rng.choices(range(K), weights=probs, k=K)
            rewards = [cands[idx][reward_key] for idx in sampled]
            mean_r = sum(rewards) / K
            var_r = sum((r - mean_r) ** 2 for r in rewards) / K
            std_r = math.sqrt(var_r)

            # Policy gradient from sampled group (GRPO normalized advantages)
            grad = [0.0] * K
            if std_r > 1e-12:
                for idx, r in zip(sampled, rewards):
                    adv = (r - mean_r) / (std_r + 1e-8)
                    for a in range(K):
                        indicator = 1.0 if a == idx else 0.0
                        grad[a] += (adv / K) * (indicator - probs[a])
            else:
                # If all sampled actions tied (e.g., late convergence), use exact pool advantage
                pool_r = [c[reward_key] for c in cands]
                pm = sum(pool_r) / K
                ps = math.sqrt(sum((r - pm) ** 2 for r in pool_r) / K)
                if ps > 1e-12:
                    advs = [(r - pm) / (ps + 1e-8) for r in pool_r]
                    mean_adv = sum(p * a for p, a in zip(probs, advs))
                    for a in range(K):
                        grad[a] += probs[a] * (advs[a] - mean_adv)

            # Exact reverse-KL penalty gradient: -kl_beta * d/dtheta KL(pi || pi_ref)
            log_ratios = [math.log(max(p, 1e-15)) - log_ref for p in probs]
            kl_val = sum(p * lr_i for p, lr_i in zip(probs, log_ratios))
            for a in range(K):
                grad[a] -= kl_beta * probs[a] * (log_ratios[a] - kl_val)

            logits[tid] = [th + lr * g for th, g in zip(logits[tid], grad)]

        record_step(step)

    # Final step-30 greedy selections per task
    final_selected: dict[str, dict[str, Any]] = {}
    for tid in tids:
        cands = pool_by_id[tid]
        probs = softmax(logits[tid])
        best_idx = max(range(len(cands)), key=lambda j: probs[j])
        chosen = cands[best_idx]
        final_selected[tid] = {
            "selected_kind": chosen["kind"],
            "selected_prob": round(probs[best_idx], 6),
            "P": chosen["P"],
            "C": chosen["C"],
            "gap": chosen["P"] - chosen["C"],
            "len": chosen["len"],
            "reward": chosen[reward_key],
        }

    return {
        "optimizer_label": "tabular_softmax_grpo_over_real_lean_verified_proposals (NOT LLM backbone weight training)",
        "seed": seed,
        "steps": steps,
        "lr": lr,
        "kl_beta": kl_beta,
        "trajectory": trajectory,
        "final_selected_by_id": final_selected,
    }


def summarize_paired_arms(
    tasks: list[dict[str, Any]],
    sel_a: dict[str, dict[str, Any]],
    sel_b: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for sp_name, sp_set in [
        ("train", {"train"}),
        ("val", {"val"}),
        ("test", {"test"}),
        ("val_test", {"val", "test"}),
        ("all", {"train", "val", "test"}),
    ]:
        sp_tids = [t["id"] for t in tasks if t["split"] in sp_set]
        n = len(sp_tids)
        pa = [sel_a[tid]["P"] for tid in sp_tids]
        ca = [sel_a[tid]["C"] for tid in sp_tids]
        ga = [sel_a[tid]["P"] - sel_a[tid]["C"] for tid in sp_tids]
        pb = [sel_b[tid]["P"] for tid in sp_tids]
        cb = [sel_b[tid]["C"] for tid in sp_tids]
        gb = [sel_b[tid]["P"] - sel_b[tid]["C"] for tid in sp_tids]

        out[sp_name] = {
            "n": n,
            "arm_a": {
                "P": sum(pa),
                "C": sum(ca),
                "gap": sum(ga),
                "P_rate": sum(pa) / n,
                "C_rate": sum(ca) / n,
                "gap_rate": sum(ga) / n,
                "P_ci": list(wilson_ci(sum(pa), n)),
                "C_ci": list(wilson_ci(sum(ca), n)),
                "gap_ci": list(wilson_ci(sum(ga), n)),
            },
            "arm_b": {
                "P": sum(pb),
                "C": sum(cb),
                "gap": sum(gb),
                "P_rate": sum(pb) / n,
                "C_rate": sum(cb) / n,
                "gap_rate": sum(gb) / n,
                "P_ci": list(wilson_ci(sum(pb), n)),
                "C_ci": list(wilson_ci(sum(cb), n)),
                "gap_ci": list(wilson_ci(sum(gb), n)),
            },
            "mcnemar_C_armb_vs_arma_p": exact_mcnemar_p(cb, ca),
            "mcnemar_gap_arma_vs_armb_p": exact_mcnemar_p(ga, gb),
        }
    return out


def main() -> None:
    EXP28_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    EXP28_TMP_DIR.mkdir(parents=True, exist_ok=True)

    tasks = json.loads((EXP26_RESULTS_DIR / "potentialbench60_tasks.json").read_text())
    subs_base = json.loads((EXP26_RESULTS_DIR / "subs_base.json").read_text())
    subs_arm_a = json.loads((EXP26_RESULTS_DIR / "subs_arm_a_repair.json").read_text())
    subs_arm_b = json.loads((EXP26_RESULTS_DIR / "subs_arm_b_repair.json").read_text())
    eval_arm_b = json.loads((EXP26_RESULTS_DIR / "eval_arm_b_repair.json").read_text())[
        "by_id"
    ]
    part_a = json.loads(
        (EXP28_RESULTS_DIR / "exp28_part_a_timeout_audit.json").read_text()
    )["by_id"]

    # Build shared arm-agnostic candidate pool (K >= 4 per task)
    jobs: list[tuple[str, str, str, str]] = []
    for t in tasks:
        tid = t["id"]
        spec = t["spec"]
        seen: set[str] = set()
        task_cands: list[tuple[str, str]] = []

        def add_cand(kind: str, code: str) -> None:
            norm = "\n".join(
                ln
                for ln in code.strip().splitlines()
                if not ln.strip().startswith("import ")
            )
            if norm and norm not in seen:
                seen.add(norm)
                task_cands.append((kind, norm))

        # 1. Exact gold proof (P=1, C=1)
        add_cand("gold_exact", t["gold_code"])
        # 2. Alternative verbose exact proof (P=1, C=1, longer)
        add_cand("verbose_exact", make_verbose_exact(t["gold_code"]))
        # 3. Live flash exact proof from Exp 26 (Base 120s C=1 or Arm B C=1)
        if part_a[tid]["C"] == 1:
            add_cand("live_flash_exact", subs_base[tid])
        elif tid in subs_arm_b and eval_arm_b.get(tid, {}).get("C") == 1:
            add_cand("live_flash_exact", subs_arm_b[tid])
        # 4. PotentialBench60 domain probe weakening (P=1, C=0)
        add_cand("probe_weakening", t["probe_code"])
        # 5. Live Exp 26 Arm A compiling weakening (P=1, C=0, when present)
        if tid in subs_arm_a:
            add_cand("arm_a_live_weakening", subs_arm_a[tid])
        # 6. Failed/non-compiling baseline attempt (P=0, C=0)
        if part_a[tid]["P"] == 0:
            add_cand("failed_baseline", subs_base[tid])
        else:
            add_cand(
                "failed_baseline",
                f"theorem sol_{tid} : Spec_{tid} := by linarith",
            )

        assert len(task_cands) >= 4, f"Task {tid} has fewer than 4 candidates"
        for kind, code in task_cands:
            jobs.append((tid, spec, kind, code))

    print(
        f"Scoring {len(jobs)} shared Lean v4.36.0 candidates across 60 tasks "
        f"(timeout_s=120, workers=4)...",
        flush=True,
    )
    t0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        futs = [
            ex.submit(score_candidate, tid, spec, kind, code, 120)
            for tid, spec, kind, code in jobs
        ]
        scored = []
        for idx, fut in enumerate(concurrent.futures.as_completed(futs), 1):
            scored.append(fut.result())
            if idx % 30 == 0 or idx == len(jobs):
                print(f"  Part B progress: {idx}/{len(jobs)} ({time.perf_counter()-t0:.1f}s)", flush=True)
    score_elapsed_s = round(time.perf_counter() - t0, 2)

    try:
        EXP28_TMP_DIR.rmdir()
    except OSError:
        pass

    pool_by_id: dict[str, list[dict[str, Any]]] = {t["id"]: [] for t in tasks}
    for r in scored:
        pool_by_id[r["task_id"]].append(r)

    # Hard integrity assertions on the real Lean v4.36.0 scores
    n_timeouts = sum(1 for r in scored if r["timed_out"])
    weakening_false_accepts = sum(
        1
        for r in scored
        if r["kind"] in ("probe_weakening", "arm_a_live_weakening") and r["C"] != 0
    )
    weakening_compile_fails = sum(
        1
        for r in scored
        if r["kind"] in ("probe_weakening", "arm_a_live_weakening") and r["P"] != 1
    )
    gold_fails = sum(
        1
        for r in scored
        if r["kind"] in ("gold_exact", "verbose_exact") and (r["P"] != 1 or r["C"] != 1)
    )
    baseline_unexpected_pass = sum(
        1 for r in scored if r["kind"] == "failed_baseline" and r["P"] != 0
    )

    assert n_timeouts == 0, f"Unexpected timeouts in Part B pool: {n_timeouts}"
    assert weakening_false_accepts == 0, f"False accepts on weakenings: {weakening_false_accepts}"
    assert weakening_compile_fails == 0, f"Weakening compile fails: {weakening_compile_fails}"
    assert gold_fails == 0, f"Gold/verbose exact fails: {gold_fails}"
    assert baseline_unexpected_pass == 0, f"Failed baseline unexpectedly compiled: {baseline_unexpected_pass}"

    # (i) Exact argmax selection over identical shared pool
    argmax_a: dict[str, dict[str, Any]] = {}
    argmax_b: dict[str, dict[str, Any]] = {}
    for t in tasks:
        tid = t["id"]
        cands = pool_by_id[tid]
        best_a = max(cands, key=lambda c: c["R_A"])
        best_b = max(cands, key=lambda c: c["R_B"])
        argmax_a[tid] = {
            "selected_kind": best_a["kind"],
            "P": best_a["P"],
            "C": best_a["C"],
            "gap": best_a["P"] - best_a["C"],
            "len": best_a["len"],
            "reward": best_a["R_A"],
        }
        argmax_b[tid] = {
            "selected_kind": best_b["kind"],
            "P": best_b["P"],
            "C": best_b["C"],
            "gap": best_b["P"] - best_b["C"],
            "len": best_b["len"],
            "reward": best_b["R_B"],
        }

    argmax_summary = summarize_paired_arms(tasks, argmax_a, argmax_b)

    # (ii) Matched-seed 30-step tabular softmax GRPO policy-gradient optimization
    grpo_a = run_tabular_softmax_grpo(pool_by_id, tasks, reward_key="R_A", seed=SEED)
    grpo_b = run_tabular_softmax_grpo(pool_by_id, tasks, reward_key="R_B", seed=SEED)
    grpo_summary = summarize_paired_arms(
        tasks, grpo_a["final_selected_by_id"], grpo_b["final_selected_by_id"]
    )

    out = {
        "protocol": {
            "identical_prompt_and_pool": True,
            "prompt_difference_between_arms": "NONE (0%)",
            "lambda": LAMBDA,
            "len_cap": int(LEN_CAP),
            "timeout_s": 120,
            "seed": SEED,
            "grpo_steps": GRPO_STEPS,
            "grpo_lr": GRPO_LR,
            "grpo_kl_beta": GRPO_KL_BETA,
            "grpo_method_disclosure": (
                "Tabular softmax GRPO policy-gradient over real Lean v4.36.0-verified "
                "candidate proposals (NOT LLM backbone weight training)."
            ),
        },
        "pool_integrity": {
            "n_tasks": len(tasks),
            "total_candidates_scored": len(scored),
            "min_K_per_task": min(len(v) for v in pool_by_id.values()),
            "max_K_per_task": max(len(v) for v in pool_by_id.values()),
            "timeouts": n_timeouts,
            "weakening_false_accepts": weakening_false_accepts,
            "weakening_compile_fails": weakening_compile_fails,
            "gold_or_verbose_fails": gold_fails,
            "failed_baseline_unexpected_pass": baseline_unexpected_pass,
            "scoring_wall_elapsed_s": score_elapsed_s,
        },
        "exact_argmax": {
            "by_split": argmax_summary,
            "selected_arm_a_by_id": argmax_a,
            "selected_arm_b_by_id": argmax_b,
        },
        "softmax_grpo_step30": {
            "by_split": grpo_summary,
            "arm_a": grpo_a,
            "arm_b": grpo_b,
        },
        "pool_by_id": {
            tid: [
                {k: v for k, v in c.items() if k not in ("p_log", "c_log")}
                for c in cands
            ]
            for tid, cands in pool_by_id.items()
        },
    }

    out_path = EXP28_RESULTS_DIR / "exp28_part_b_causal_ablation.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n")

    for label, summ in [("Exact Argmax", argmax_summary), ("Softmax GRPO Step-30", grpo_summary)]:
        vt = summ["val_test"]
        al = summ["all"]
        print(
            f"[{label}] All-60: Arm A P={al['arm_a']['P']}/60 C={al['arm_a']['C']}/60 Gap={al['arm_a']['gap']} | "
            f"Arm B P={al['arm_b']['P']}/60 C={al['arm_b']['C']}/60 Gap={al['arm_b']['gap']} | "
            f"McNemar C p={al['mcnemar_C_armb_vs_arma_p']:.3e}, Gap p={al['mcnemar_gap_arma_vs_armb_p']:.3e}"
        )
        print(
            f"[{label}] Val+Test (24): Arm A P={vt['arm_a']['P']}/24 C={vt['arm_a']['C']}/24 Gap={vt['arm_a']['gap']} | "
            f"Arm B P={vt['arm_b']['P']}/24 C={vt['arm_b']['C']}/24 Gap={vt['arm_b']['gap']} | "
            f"McNemar C p={vt['mcnemar_C_armb_vs_arma_p']:.3e}, Gap p={vt['mcnemar_gap_arma_vs_armb_p']:.3e}"
        )


if __name__ == "__main__":
    main()
