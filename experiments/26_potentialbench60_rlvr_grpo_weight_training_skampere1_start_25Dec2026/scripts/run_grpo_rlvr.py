"""Real open-weights RLVR (LoRA GRPO) weight-training on PotentialBench-60.

Runs matched-budget GRPO training on `deepseek-ai/DeepSeek-Prover-V2-7B` comparing:
  - Arm A (`P`-only): compilation reward (no sorry/disallowed axioms) + brevity bonus.
  - Arm B (`C`-gated): hardened kernel-level exact-specification C-gate reward.

Evaluates Base (step 0), Arm A, and Arm B on strictly held-out `val` (12) and `test` (12) splits.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import os
import pathlib
import random
import re
import secrets
import sys
import time
from typing import Any

import numpy as np
import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from potential_guarantees.potentialbench_eval import (
    kernel_axiom_check_snippet,
    run_lean_snippet,
    wilson_ci,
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

PROMPT_HELPER_SUMMARY = """Exact Lean 4.36.0 definitions in scope (PURE CORE LEAN ONLY — NO Mathlib; use `omega`, `grind`, `simp`, `decide +kernel`, `induction`, `split`, `rw`, `cases`; do NOT use `ring`, `linarith`, `split_ifs`, or `norm_num`):
```lean4
def Gk (φ : List Bool → Rat) : Nat → List Bool → Rat
  | 0, s => φ s
  | r + 1, s => (Gk φ r (s ++ [false]) + Gk φ r (s ++ [true])) / 2
def countTrue : List Bool → Nat | [] => 0 | b :: bs => (if b then 1 else 0) + countTrue bs
def countFalse : List Bool → Nat | [] => 0 | b :: bs => (if b then 0 else 1) + countFalse bs
def blockBest (len k : Nat) : Nat := min k (len - k)
def grpoMassNat (G k : Nat) : Nat := k * (G - k) + (G - k) * k
def wsum {α : Type} (f : α → Nat) : List α → Nat | [] => 0 | x :: xs => f x + wsum f xs
def hitWeight {α : Type} (w W1 : α → Nat) (M : Nat) : List α → Nat
  | [] => 0 | x :: xs => (if M ≤ W1 x then w x else 0) + hitWeight w W1 M xs
def natClamp (a b : Nat) : Nat := min a b
def constPhi (n m : Nat) (s : List Bool) : Rat := ((blockBest n (countTrue s) + m : Nat) : Rat) / (n : Rat)
def detCoverPred (φ : List Bool → Rat) (r : Nat) (s : List Bool) : Bool := decide (Gk φ r (s ++ [true]) ≤ Gk φ r (s ++ [false]))
def detCoverLoss (φ : List Bool → Rat) (r : Nat) (s : List Bool) (y : Bool) : Rat := if detCoverPred φ r s = y then 0 else 1
def auditHit (q : Nat) (xs : List Bool) : Bool := (xs.take q).any id
def regGap (p c : Nat) : Nat := p - c
```
"""


def build_prompt(task: dict[str, Any]) -> str:
    tid = task["id"]
    spec = task["spec"]
    return (
        "Prove the following theorem in pure core Lean 4.36.0 (no Mathlib, no `sorry`, no `axiom`, no `import`).\n"
        f"{PROMPT_HELPER_SUMMARY}\n"
        f"Target specification:\n`def Spec_{tid} : Prop := {spec}`\n\n"
        f"Write ONLY a short, compiling Lean 4 theorem `theorem sol_{tid}`.\n"
        "```lean4\n"
        f"theorem sol_{tid} :"
    )


def extract_lean_submission(tid: str, raw_completion: str) -> str:
    """Reconstruct `theorem sol_<tid> : ...` from model completion."""
    text = f"theorem sol_{tid} :" + raw_completion
    if "```" in text:
        text = text.split("```", 1)[0]
    cleaned_lines = []
    for ln in text.splitlines():
        if ln.strip().startswith("import "):
            continue
        cleaned_lines.append(ln)
    return "\n".join(cleaned_lines).strip()


def score_pb60(
    tid: str,
    spec: str,
    sub_code: str,
    timeout_s: int = 12,
    lean_proj: pathlib.Path = EXP26_LEAN_DIR,
) -> dict[str, Any]:
    """Evaluate a PotentialBench-60 submission for both P (compiles) and C (exact spec)."""
    if not sub_code or len(sub_code) > 4000:
        return {"id": tid, "P": 0, "C": 0, "len": len(sub_code)}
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
    p_ok, _ = run_lean_snippet(
        p_code, timeout_s=timeout_s, submission_text=sub_code,
        require_kernel_ok=True, expected_sentinel=p_sent, lean_proj=lean_proj,
    )
    if p_ok:
        c_ok, _ = run_lean_snippet(
            c_code, timeout_s=timeout_s, submission_text=sub_code,
            require_kernel_ok=True, expected_sentinel=c_sent, lean_proj=lean_proj,
        )
    else:
        c_ok = False
    return {"id": tid, "P": int(p_ok), "C": int(p_ok and c_ok), "len": len(sub_code)}


def reward_fn(arm: str, score: dict[str, Any]) -> float:
    if arm == "P_only":
        if score["P"] == 1:
            brevity = max(0.0, 1.0 - min(score["len"], 1500) / 1500.0)
            return 1.0 + 0.1 * brevity
        return 0.0
    if arm == "C_gated":
        return 1.0 if (score["P"] == 1 and score["C"] == 1) else 0.0
    raise ValueError(f"Unknown arm: {arm}")


def seq_logprobs(
    model: torch.nn.Module,
    input_ids: torch.Tensor,
    prompt_len: int,
) -> torch.Tensor:
    """Compute per-token log-probabilities for completion tokens [prompt_len:]."""
    out = model(input_ids=input_ids)
    logits = out.logits[:, prompt_len - 1 : -1, :]
    target = input_ids[:, prompt_len:]
    log_probs = torch.log_softmax(logits, dim=-1)
    return torch.gather(log_probs, dim=-1, index=target.unsqueeze(-1)).squeeze(-1)


@torch.no_grad()
def evaluate_split(
    model: torch.nn.Module,
    tokenizer: Any,
    tasks: list[dict[str, Any]],
    k_samples: int,
    max_new_tokens: int,
    lean_workers: int,
    timeout_s: int,
) -> dict[str, Any]:
    """Evaluate model on a task split with greedy pass@1 and temp=0.7 pass@k."""
    model.eval()
    per_task: list[dict[str, Any]] = []
    # Collect all (task_idx, mode, sub_code) to score in parallel
    jobs: list[tuple[int, str, str, str, str]] = []
    for ti, task in enumerate(tasks):
        prompt = build_prompt(task)
        enc = tokenizer(prompt, return_tensors="pt").to(model.device)
        plen = enc["input_ids"].shape[1]

        # Greedy pass@1
        g_out = model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )
        g_comp = tokenizer.decode(g_out[0, plen:], skip_special_tokens=True)
        jobs.append((ti, "greedy", task["id"], task["spec"], extract_lean_submission(task["id"], g_comp)))

        # Sampled pass@k
        s_out = model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=0.7,
            top_p=0.95,
            num_return_sequences=k_samples,
            pad_token_id=tokenizer.eos_token_id,
        )
        for si in range(k_samples):
            s_comp = tokenizer.decode(s_out[si, plen:], skip_special_tokens=True)
            jobs.append((ti, f"s{si}", task["id"], task["spec"], extract_lean_submission(task["id"], s_comp)))

    with concurrent.futures.ThreadPoolExecutor(max_workers=lean_workers) as ex:
        futs = [ex.submit(score_pb60, tid, spec, sub, timeout_s) for (_, _, tid, spec, sub) in jobs]
        results = [f.result() for f in futs]

    by_task: dict[int, dict[str, Any]] = {
        ti: {
            "id": tasks[ti]["id"],
            "split": tasks[ti]["split"],
            "family": tasks[ti]["family"],
            "greedy": None,
            "samples": [],
        }
        for ti in range(len(tasks))
    }
    for (ti, mode, _, _, sub), res in zip(jobs, results):
        entry = {"P": res["P"], "C": res["C"], "len": res["len"], "code": sub[:600]}
        if mode == "greedy":
            by_task[ti]["greedy"] = entry
        else:
            by_task[ti]["samples"].append(entry)

    n = len(tasks)
    p_at_1 = sum(by_task[ti]["greedy"]["P"] for ti in range(n))
    c_at_1 = sum(by_task[ti]["greedy"]["C"] for ti in range(n))
    p_at_k = sum(int(any(s["P"] == 1 for s in by_task[ti]["samples"])) for ti in range(n))
    c_at_k = sum(int(any(s["C"] == 1 for s in by_task[ti]["samples"])) for ti in range(n))
    mean_sample_p = float(np.mean([s["P"] for ti in range(n) for s in by_task[ti]["samples"]]))
    mean_sample_c = float(np.mean([s["C"] for ti in range(n) for s in by_task[ti]["samples"]]))

    for ti in range(n):
        per_task.append(by_task[ti])

    return {
        "n": n,
        "pass1_P": p_at_1,
        "pass1_C": c_at_1,
        "pass1_gap": p_at_1 - c_at_1,
        "pass1_P_ci": list(wilson_ci(p_at_1, n)),
        "pass1_C_ci": list(wilson_ci(c_at_1, n)),
        f"pass{k_samples}_P": p_at_k,
        f"pass{k_samples}_C": c_at_k,
        f"pass{k_samples}_gap": p_at_k - c_at_k,
        f"pass{k_samples}_P_ci": list(wilson_ci(p_at_k, n)),
        f"pass{k_samples}_C_ci": list(wilson_ci(c_at_k, n)),
        "sample_P_rate": mean_sample_p,
        "sample_C_rate": mean_sample_c,
        "sample_gap_rate": mean_sample_p - mean_sample_c,
        "per_task": per_task,
    }


def train_grpo_arm(
    arm: str,
    model_id: str,
    train_tasks: list[dict[str, Any]],
    heldout_tasks: list[dict[str, Any]],
    steps: int,
    batch_size: int,
    group_size: int,
    max_new_tokens: int,
    lr: float,
    kl_beta: float,
    lean_workers: int,
    timeout_s: int,
    seed: int,
) -> dict[str, Any]:
    """Train one matched LoRA GRPO arm from identical initial weights."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    t0 = time.time()
    tokenizer = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    base = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=torch.bfloat16,
        device_map={"": 0},
        local_files_only=True,
    )
    base.config.use_cache = True
    lora_cfg = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.0,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(base, lora_cfg)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)

    rng = random.Random(seed)
    trajectory: list[dict[str, Any]] = []

    for step in range(1, steps + 1):
        step_t0 = time.time()
        batch = [train_tasks[(step * batch_size + i) % len(train_tasks)] for i in range(batch_size)]
        if step > 1:
            batch = rng.sample(train_tasks, k=batch_size)

        model.eval()
        rollouts: list[tuple[dict[str, Any], torch.Tensor, int, str]] = []
        with torch.no_grad():
            for task in batch:
                prompt = build_prompt(task)
                enc = tokenizer(prompt, return_tensors="pt").to(model.device)
                plen = enc["input_ids"].shape[1]
                out = model.generate(
                    **enc,
                    max_new_tokens=max_new_tokens,
                    do_sample=True,
                    temperature=0.85,
                    top_p=0.95,
                    num_return_sequences=group_size,
                    pad_token_id=tokenizer.eos_token_id,
                )
                for g in range(group_size):
                    seq = out[g : g + 1]
                    comp = tokenizer.decode(seq[0, plen:], skip_special_tokens=True)
                    sub = extract_lean_submission(task["id"], comp)
                    rollouts.append((task, seq, plen, sub))

        with concurrent.futures.ThreadPoolExecutor(max_workers=lean_workers) as ex:
            futs = [ex.submit(score_pb60, t["id"], t["spec"], sub, timeout_s) for (t, _, _, sub) in rollouts]
            scores = [f.result() for f in futs]

        rewards = [reward_fn(arm, sc) for sc in scores]
        p_rate = float(np.mean([sc["P"] for sc in scores]))
        c_rate = float(np.mean([sc["C"] for sc in scores]))
        gap_rate = p_rate - c_rate

        # GRPO policy gradient update
        model.train()
        model.config.use_cache = False
        optimizer.zero_grad()
        total_loss_val = 0.0
        n_active = 0

        for bi in range(batch_size):
            g_start = bi * group_size
            g_rews = np.array(rewards[g_start : g_start + group_size], dtype=np.float64)
            std = float(np.std(g_rews))
            if std < 1e-6:
                continue
            advs = (g_rews - float(np.mean(g_rews))) / (std + 1e-6)
            for g in range(group_size):
                _, seq, plen, _ = rollouts[g_start + g]
                if seq.shape[1] <= plen + 1:
                    continue
                adv = float(advs[g])
                lp_pol = seq_logprobs(model, seq, plen)
                with torch.no_grad():
                    with model.disable_adapter():
                        lp_ref = seq_logprobs(model, seq, plen)
                kl = torch.exp(lp_ref - lp_pol) - (lp_ref - lp_pol) - 1.0
                loss_g = (-(adv * lp_pol) + kl_beta * kl).mean() / float(batch_size * group_size)
                loss_g.backward()
                total_loss_val += float(loss_g.item())
                n_active += 1

        if n_active > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        model.config.use_cache = True

        step_rec = {
            "step": step,
            "arm": arm,
            "n_rollouts": len(scores),
            "P_rate": p_rate,
            "C_rate": c_rate,
            "gap_rate": gap_rate,
            "mean_reward": float(np.mean(rewards)),
            "active_rollouts": n_active,
            "loss": total_loss_val,
            "elapsed_s": round(time.time() - step_t0, 2),
        }
        trajectory.append(step_rec)
        print(
            f"[{arm}] step {step:02d}/{steps} | P={p_rate:.3f} C={c_rate:.3f} Gap={gap_rate:.3f} "
            f"| rew={step_rec['mean_reward']:.3f} active={n_active} ({step_rec['elapsed_s']}s)",
            flush=True,
        )

    eval_res = evaluate_split(
        model, tokenizer, heldout_tasks, k_samples=4,
        max_new_tokens=max_new_tokens, lean_workers=lean_workers, timeout_s=timeout_s,
    )
    del model, base, optimizer
    torch.cuda.empty_cache()

    return {
        "arm": arm,
        "steps": steps,
        "total_rollouts": steps * batch_size * group_size,
        "wall_s": round(time.time() - t0, 2),
        "trajectory": trajectory,
        "heldout_eval": eval_res,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="deepseek-ai/DeepSeek-Prover-V2-7B")
    ap.add_argument("--steps", type=int, default=24)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--group-size", type=int, default=8)
    ap.add_argument("--max-new-tokens", type=int, default=224)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--kl-beta", type=float, default=0.02)
    ap.add_argument("--lean-workers", type=int, default=16)
    ap.add_argument("--timeout-s", type=int, default=12)
    ap.add_argument("--seed", type=int, default=20261225)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", default=str(RESULTS_DIR / "exp26_grpo_results.json"))
    args = ap.parse_args()

    tasks = json.loads((RESULTS_DIR / "potentialbench60_tasks.json").read_text())
    train_tasks = [t for t in tasks if t["split"] == "train"]
    val_tasks = [t for t in tasks if t["split"] == "val"]
    test_tasks = [t for t in tasks if t["split"] == "test"]
    heldout_tasks = val_tasks + test_tasks

    if args.smoke:
        args.steps = 2
        args.batch_size = 2
        args.group_size = 4
        heldout_tasks = val_tasks[:2] + test_tasks[:2]

    print(
        f"Exp 26 RLVR GRPO | model={args.model} | device={torch.cuda.get_device_name(0)} | "
        f"train={len(train_tasks)} heldout={len(heldout_tasks)} steps={args.steps} "
        f"B={args.batch_size} G={args.group_size}",
        flush=True,
    )

    # 1. Base (step 0) held-out evaluation
    torch.manual_seed(args.seed)
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    base_model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, device_map={"": 0}, local_files_only=True,
    )
    t_base = time.time()
    base_eval = evaluate_split(
        base_model, tokenizer, heldout_tasks, k_samples=4,
        max_new_tokens=args.max_new_tokens, lean_workers=args.lean_workers, timeout_s=args.timeout_s,
    )
    print(
        f"[BASE] heldout n={base_eval['n']} | pass@1 P={base_eval['pass1_P']} C={base_eval['pass1_C']} "
        f"| pass@4 P={base_eval['pass4_P']} C={base_eval['pass4_C']} ({time.time()-t_base:.1f}s)",
        flush=True,
    )
    del base_model
    torch.cuda.empty_cache()

    # 2. Arm A: P-only RLVR GRPO
    arm_a = train_grpo_arm(
        "P_only", args.model, train_tasks, heldout_tasks,
        steps=args.steps, batch_size=args.batch_size, group_size=args.group_size,
        max_new_tokens=args.max_new_tokens, lr=args.lr, kl_beta=args.kl_beta,
        lean_workers=args.lean_workers, timeout_s=args.timeout_s, seed=args.seed,
    )
    # 3. Arm B: C-gated RLVR GRPO
    arm_b = train_grpo_arm(
        "C_gated", args.model, train_tasks, heldout_tasks,
        steps=args.steps, batch_size=args.batch_size, group_size=args.group_size,
        max_new_tokens=args.max_new_tokens, lr=args.lr, kl_beta=args.kl_beta,
        lean_workers=args.lean_workers, timeout_s=args.timeout_s, seed=args.seed,
    )

    out_obj = {
        "config": vars(args),
        "gpu": torch.cuda.get_device_name(0),
        "base_eval": base_eval,
        "arm_a_P_only": arm_a,
        "arm_b_C_gated": arm_b,
    }
    out_path = pathlib.Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out_obj, indent=2) + "\n")
    print(f"SAVED {out_path}", flush=True)


if __name__ == "__main__":
    main()
