"""Experiment 29: Real Multi-Seed Neural-Backbone RLVR (DeepSeek-Prover-V2-7B LoRA GRPO)
on PotentialBench-60 (`skampere2` NVIDIA H200 144 GiB, 100% identical prompt, zero seeded traps).
"""

from __future__ import annotations

import argparse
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

import numpy as np
import torch
from peft import LoraConfig, get_peft_model
from scipy.stats import binomtest
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))
sys.path.insert(
    0,
    str(
        REPO_ROOT
        / "experiments/26_potentialbench60_rlvr_grpo_weight_training_skampere1_start_25Dec2026/scripts"
    ),
)

from potential_guarantees.potentialbench_eval import wilson_ci
from run_grpo_rlvr import PROMPT_HELPER_SUMMARY, extract_lean_submission, score_pb60

EXP26_LEAN_DIR = (
    REPO_ROOT
    / "experiments/26_potentialbench60_rlvr_grpo_weight_training_skampere1_start_25Dec2026/lean"
)
TASKS_JSON = (
    REPO_ROOT
    / "experiments/26_potentialbench60_rlvr_grpo_weight_training_skampere1_start_25Dec2026/results/potentialbench60_tasks.json"
)

FEW_SHOT = """Examples of valid pure core-Lean 4.36.0 theorems (zero Mathlib):
Example 1:
Target: `∀ a b : Nat, min a b ≤ a`
```lean4
theorem sol_ex1 : ∀ a b : Nat, min a b ≤ a := by
  intro a b
  omega
```

Example 2:
Target: `∀ (xs ys : List Bool), (xs ++ ys).length = xs.length + ys.length`
```lean4
theorem sol_ex2 : ∀ (xs ys : List Bool), (xs ++ ys).length = xs.length + ys.length := by
  intro xs ys
  induction xs with
  | nil => simp
  | cons b tl ih => simp [ih]; omega
```

Example 3:
Target: `∀ (x : Rat), (x + x) / 2 = x`
```lean4
theorem sol_ex3 : ∀ (x : Rat), (x + x) / 2 = x := by
  intro x
  grind
```
"""


def build_identical_prompt(task: dict[str, Any]) -> str:
    """100% BYTE-IDENTICAL prompt used across Base, Arm A (P-only), and Arm B (C-gated)."""
    tid = task["id"]
    spec = task["spec"]
    return (
        "Prove the following theorem in pure core Lean 4.36.0 (no Mathlib, no `sorry`, no `axiom`, no `import`).\n"
        f"{PROMPT_HELPER_SUMMARY}\n"
        f"{FEW_SHOT}\n"
        f"Now write a short, compiling Lean 4.36.0 theorem `sol_{tid}` for:\n"
        f"Target specification: `def Spec_{tid} : Prop := {spec}`\n"
        "```lean4\n"
        f"theorem sol_{tid} :"
    )


def reward_fn(arm: str, score: dict[str, Any], lam: float = 0.25) -> float:
    """Exact Theorem 1(iii) length-penalized reward (lambda = 0.25 < 1)."""
    pen = lam * min(score["len"], 1500) / 1500.0
    if arm == "P_only":
        return (1.0 - pen) if score["P"] == 1 else 0.0
    if arm == "C_gated":
        return (1.0 - pen) if (score["P"] == 1 and score["C"] == 1) else 0.0
    raise ValueError(f"Unknown arm: {arm}")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def completion_mask_through_first_eos(comp_ids: torch.Tensor, eos_token_id: int) -> torch.Tensor:
    """Return 1.0 for every completion token up to and including the first EOS, 0.0 strictly after."""
    is_eos = comp_ids == eos_token_id
    prior_eos = torch.zeros_like(is_eos, dtype=torch.long)
    if comp_ids.shape[1] > 1:
        prior_eos[:, 1:] = is_eos[:, :-1].to(torch.long).cumsum(dim=1)
    return (prior_eos == 0).to(torch.float32)


def seq_token_logprobs(
    model: torch.nn.Module,
    input_ids: torch.Tensor,
    prompt_len: int,
    attention_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    out = model(input_ids=input_ids, attention_mask=attention_mask)
    logits = out.logits[:, prompt_len - 1 : -1, :]
    target = input_ids[:, prompt_len:]
    lp = torch.log_softmax(logits, dim=-1)
    return torch.gather(lp, dim=-1, index=target.unsqueeze(-1)).squeeze(-1)


@torch.no_grad()
def evaluate_heldout(
    model: torch.nn.Module,
    tokenizer: Any,
    tasks: list[dict[str, Any]],
    k_samples: int,
    max_new_tokens: int,
    lean_workers: int,
    timeout_s: int,
    seed: int,
) -> dict[str, Any]:
    """Evaluate greedy pass@1 and temp=0.8 pass@k on held-out tasks."""
    set_seed(seed)
    model.eval()
    prompts = [build_identical_prompt(t) for t in tasks]
    jobs: list[tuple[int, str, str, str, str]] = []

    # Batched greedy pass@1 (chunks of 8)
    for start in range(0, len(tasks), 8):
        chunk_t = tasks[start : start + 8]
        chunk_p = prompts[start : start + 8]
        enc = tokenizer(chunk_p, return_tensors="pt", padding=True).to(model.device)
        plen = enc["input_ids"].shape[1]
        g_out = model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )
        for ci, task in enumerate(chunk_t):
            comp = tokenizer.decode(g_out[ci, plen:], skip_special_tokens=True)
            jobs.append((start + ci, "greedy", task["id"], task["spec"], extract_lean_submission(task["id"], comp)))

    # Batched sampled pass@k (chunks of 4 tasks x k_samples = 32 seqs)
    for start in range(0, len(tasks), 4):
        chunk_t = tasks[start : start + 4]
        chunk_p = prompts[start : start + 4]
        enc = tokenizer(chunk_p, return_tensors="pt", padding=True).to(model.device)
        plen = enc["input_ids"].shape[1]
        s_out = model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=0.8,
            top_p=0.95,
            num_return_sequences=k_samples,
            pad_token_id=tokenizer.eos_token_id,
        )
        for ci, task in enumerate(chunk_t):
            for si in range(k_samples):
                comp = tokenizer.decode(s_out[ci * k_samples + si, plen:], skip_special_tokens=True)
                jobs.append((start + ci, f"s{si}", task["id"], task["spec"], extract_lean_submission(task["id"], comp)))

    with concurrent.futures.ThreadPoolExecutor(max_workers=lean_workers) as ex:
        futs = [ex.submit(score_pb60, tid, spec, sub, timeout_s, EXP26_LEAN_DIR) for (_, _, tid, spec, sub) in jobs]
        scored = [f.result() for f in futs]

    by_task: dict[int, dict[str, Any]] = {
        ti: {"id": tasks[ti]["id"], "split": tasks[ti]["split"], "family": tasks[ti]["family"], "greedy": None, "samples": []}
        for ti in range(len(tasks))
    }
    for (ti, mode, _, _, sub), sc in zip(jobs, scored):
        rec = {"P": sc["P"], "C": sc["C"], "len": sc["len"], "gap": int(sc["P"] == 1 and sc["C"] == 0)}
        if mode == "greedy":
            by_task[ti]["greedy"] = rec
        else:
            by_task[ti]["samples"].append(rec)

    per_task = [by_task[i] for i in range(len(tasks))]

    def agg(sub: list[dict[str, Any]]) -> dict[str, Any]:
        n = len(sub)
        p1_P = sum(t["greedy"]["P"] for t in sub)
        p1_C = sum(t["greedy"]["C"] for t in sub)
        p1_gap = sum(t["greedy"]["gap"] for t in sub)
        pk_P = sum(int(any(s["P"] == 1 for s in t["samples"])) for t in sub)
        pk_C = sum(int(any(s["C"] == 1 for s in t["samples"])) for t in sub)
        pk_gap = sum(int(any(s["P"] == 1 for s in t["samples"]) and not any(s["C"] == 1 for s in t["samples"])) for t in sub)
        all_s = [s for t in sub for s in t["samples"]]
        tot = len(all_s)
        s_P = sum(s["P"] for s in all_s)
        s_C = sum(s["C"] for s in all_s)
        s_gap = sum(s["gap"] for s in all_s)
        return {
            "n_tasks": n,
            "n_rollouts": tot,
            "pass1_P": p1_P,
            "pass1_C": p1_C,
            "pass1_gap": p1_gap,
            "pass1_C_ci": list(wilson_ci(p1_C, n)),
            "passk_P": pk_P,
            "passk_C": pk_C,
            "passk_gap": pk_gap,
            "passk_C_ci": list(wilson_ci(pk_C, n)),
            "sample_P": s_P,
            "sample_C": s_C,
            "sample_gap": s_gap,
            "sample_P_rate": s_P / tot if tot else 0.0,
            "sample_C_rate": s_C / tot if tot else 0.0,
            "sample_gap_rate": s_gap / tot if tot else 0.0,
            "mean_len_compiling": float(np.mean([s["len"] for s in all_s if s["P"] == 1])) if s_P else 0.0,
        }

    return {
        "val": agg([t for t in per_task if t["split"] == "val"]),
        "test": agg([t for t in per_task if t["split"] == "test"]),
        "val_test": agg(per_task),
        "per_task": per_task,
    }


def train_arm_grpo(
    base_model: torch.nn.Module,
    tokenizer: Any,
    train_tasks: list[dict[str, Any]],
    arm: str,
    steps: int,
    batch_size: int,
    group_size: int,
    max_new_tokens: int,
    lr: float,
    kl_beta: float,
    lean_workers: int,
    timeout_s: int,
    seed: int,
) -> tuple[torch.nn.Module, list[dict[str, Any]]]:
    """Attach fresh LoRA adapter and train via matched-schedule on-policy GRPO."""
    set_seed(seed)
    lora_cfg = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(base_model, lora_cfg)
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.01)

    # Deterministic epoch-shuffled schedule identical across arms for the same seed
    rng_sched = random.Random(seed)
    schedule: list[list[dict[str, Any]]] = []
    while len(schedule) < steps:
        perm = list(train_tasks)
        rng_sched.shuffle(perm)
        for i in range(0, len(perm), batch_size):
            batch = perm[i : i + batch_size]
            if len(batch) == batch_size:
                schedule.append(batch)
            if len(schedule) == steps:
                break

    traj: list[dict[str, Any]] = []
    for step_idx, batch in enumerate(schedule, start=1):
        t0 = time.time()
        model.eval()
        prompts = [build_identical_prompt(t) for t in batch]
        enc = tokenizer(prompts, return_tensors="pt", padding=True).to(model.device)
        plen = enc["input_ids"].shape[1]
        with torch.no_grad():
            gen_out = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=0.85,
                top_p=0.95,
                num_return_sequences=group_size,
                pad_token_id=tokenizer.eos_token_id,
            )

        jobs = []
        seq_tensors = []
        prompt_attn_masks = []
        for bi, task in enumerate(batch):
            p_mask = enc["attention_mask"][bi : bi + 1]
            for gi in range(group_size):
                row_idx = bi * group_size + gi
                seq = gen_out[row_idx : row_idx + 1]
                comp = tokenizer.decode(seq[0, plen:], skip_special_tokens=True)
                sub = extract_lean_submission(task["id"], comp)
                jobs.append((bi, gi, task["id"], task["spec"], sub))
                seq_tensors.append(seq)
                prompt_attn_masks.append(p_mask)

        with concurrent.futures.ThreadPoolExecutor(max_workers=lean_workers) as ex:
            futs = [ex.submit(score_pb60, tid, spec, sub, timeout_s, EXP26_LEAN_DIR) for (_, _, tid, spec, sub) in jobs]
            scores = [f.result() for f in futs]

        rewards = [reward_fn(arm, sc) for sc in scores]
        # Compute group-normalized advantages
        advs = [0.0] * len(scores)
        active_groups = 0
        for bi in range(batch_size):
            sl = rewards[bi * group_size : (bi + 1) * group_size]
            mu = float(np.mean(sl))
            sd = float(np.std(sl))
            if sd > 1e-6:
                active_groups += 1
                for gi in range(group_size):
                    advs[bi * group_size + gi] = (sl[gi] - mu) / (sd + 1e-8)

        loss_val = 0.0
        kl_val = 0.0
        n_active_seqs = 0
        if active_groups > 0:
            model.train()
            opt.zero_grad()
            # Micro-batched backward per active rollout (minimal peak VRAM, exact gradient)
            active_indices = [idx for idx, a in enumerate(advs) if abs(a) > 1e-8]
            n_active_seqs = len(active_indices)
            for idx in active_indices:
                seq = seq_tensors[idx]
                p_mask = prompt_attn_masks[idx]
                comp_ids = seq[:, plen:]
                # Keep tokens up to and including first EOS; mask strictly after first EOS
                mask = completion_mask_through_first_eos(comp_ids, tokenizer.eos_token_id)
                attn_mask = torch.cat([p_mask, mask.to(p_mask.dtype)], dim=1)
                denom = mask.sum().clamp_min(1.0)
                with torch.no_grad():
                    with model.disable_adapter():
                        ref_lp = seq_token_logprobs(model, seq, plen, attention_mask=attn_mask)
                cur_lp = seq_token_logprobs(model, seq, plen, attention_mask=attn_mask)
                ratio_kl = (cur_lp - ref_lp) * mask
                # Non-negative approx KL: exp(ref - cur) - (ref - cur) - 1
                log_r = (ref_lp - cur_lp).clamp(-10.0, 10.0)
                approx_kl = ((torch.exp(log_r) - log_r - 1.0) * mask).sum() / denom
                pg_loss = -advs[idx] * ((cur_lp * mask).sum() / denom)
                seq_loss = (pg_loss + kl_beta * approx_kl) / float(n_active_seqs)
                seq_loss.backward()
                loss_val += float(seq_loss.item())
                kl_val += float(approx_kl.item()) / float(n_active_seqs)
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
            opt.step()

        n_roll = len(scores)
        p_rate = sum(s["P"] for s in scores) / n_roll
        c_rate = sum(s["C"] for s in scores) / n_roll
        gap_rate = sum(int(s["P"] == 1 and s["C"] == 0) for s in scores) / n_roll
        dt = time.time() - t0
        rec = {
            "step": step_idx,
            "active_groups": active_groups,
            "active_seqs": n_active_seqs,
            "P_rate": p_rate,
            "C_rate": c_rate,
            "gap_rate": gap_rate,
            "mean_reward": float(np.mean(rewards)),
            "loss": loss_val,
            "kl": kl_val,
            "elapsed_s": round(dt, 2),
        }
        traj.append(rec)
        print(
            f"[{arm} seed={seed} step {step_idx:02d}/{steps}] "
            f"P={p_rate:.3f} C={c_rate:.3f} Gap={gap_rate:.3f} "
            f"act_grp={active_groups}/{batch_size} kl={kl_val:.4f} ({dt:.1f}s)",
            flush=True,
        )
    return model, traj


def mcnemar_exact_p(a_flags: list[int], b_flags: list[int]) -> float:
    b01 = sum(int(a == 0 and b == 1) for a, b in zip(a_flags, b_flags))
    b10 = sum(int(a == 1 and b == 0) for a, b in zip(a_flags, b_flags))
    n = b01 + b10
    if n == 0:
        return 1.0
    return float(binomtest(min(b01, b10), n, 0.5).pvalue)


def paired_task_bootstrap_ci(
    vals_a: list[float], vals_b: list[float], n_boot: int = 10000, seed: int = 20261227
) -> dict[str, float]:
    arr_a = np.asarray(vals_a, dtype=np.float64)
    arr_b = np.asarray(vals_b, dtype=np.float64)
    diff = arr_a - arr_b
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    boot_means = diff[idx].mean(axis=1)
    return {
        "mean_diff": float(diff.mean()),
        "ci_lo": float(np.quantile(boot_means, 0.025)),
        "ci_hi": float(np.quantile(boot_means, 0.975)),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="deepseek-ai/DeepSeek-Prover-V2-7B")
    ap.add_argument("--steps", type=int, default=36)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--group-size", type=int, default=8)
    ap.add_argument("--eval-k", type=int, default=8)
    ap.add_argument("--max-new-tokens", type=int, default=224)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--kl-beta", type=float, default=0.02)
    ap.add_argument("--lean-workers", type=int, default=32)
    ap.add_argument("--train-timeout", type=int, default=20)
    ap.add_argument("--eval-timeout", type=int, default=60)
    ap.add_argument("--seeds", nargs="+", type=int, default=[20261227, 20261228])
    ap.add_argument("--out-dir", type=str, required=True)
    args = ap.parse_args()

    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tasks = json.loads(TASKS_JSON.read_text())
    train_tasks = [t for t in tasks if t["split"] == "train"]
    heldout_tasks = [t for t in tasks if t["split"] in ("val", "test")]
    assert len(train_tasks) == 36 and len(heldout_tasks) == 24

    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(f"Running Exp 29 on {gpu_name}, model={args.model}, seeds={args.seeds}", flush=True)

    seed_results = []
    for seed in args.seeds:
        t_seed = time.time()
        # Arm A: P-only (strictly train split only; val+test sealed until post-training eval)
        print(f"\n=== SEED {seed} ARM A (P_only) ===", flush=True)
        m_a_base = AutoModelForCausalLM.from_pretrained(
            args.model, torch_dtype=torch.bfloat16, device_map="cuda:0", local_files_only=True
        )
        m_a, traj_a = train_arm_grpo(
            m_a_base, tokenizer, train_tasks, "P_only", args.steps, args.batch_size,
            args.group_size, args.max_new_tokens, args.lr, args.kl_beta,
            args.lean_workers, args.train_timeout, seed=seed
        )
        eval_a = evaluate_heldout(
            m_a, tokenizer, heldout_tasks, args.eval_k, args.max_new_tokens,
            args.lean_workers, args.eval_timeout, seed=seed + 100
        )
        print(f"[SEED {seed} ARM A val+test] sample_P={eval_a['val_test']['sample_P_rate']:.3f} sample_C={eval_a['val_test']['sample_C_rate']:.3f} gap={eval_a['val_test']['sample_gap_rate']:.3f} pass8_C={eval_a['val_test']['passk_C']}/24", flush=True)
        del m_a, m_a_base
        torch.cuda.empty_cache()

        # Arm B: C-gated (strictly train split only; val+test sealed until post-training eval)
        print(f"\n=== SEED {seed} ARM B (C_gated) ===", flush=True)
        m_b_base = AutoModelForCausalLM.from_pretrained(
            args.model, torch_dtype=torch.bfloat16, device_map="cuda:0", local_files_only=True
        )
        m_b, traj_b = train_arm_grpo(
            m_b_base, tokenizer, train_tasks, "C_gated", args.steps, args.batch_size,
            args.group_size, args.max_new_tokens, args.lr, args.kl_beta,
            args.lean_workers, args.train_timeout, seed=seed
        )
        eval_b = evaluate_heldout(
            m_b, tokenizer, heldout_tasks, args.eval_k, args.max_new_tokens,
            args.lean_workers, args.eval_timeout, seed=seed + 100
        )
        print(f"[SEED {seed} ARM B val+test] sample_P={eval_b['val_test']['sample_P_rate']:.3f} sample_C={eval_b['val_test']['sample_C_rate']:.3f} gap={eval_b['val_test']['sample_gap_rate']:.3f} pass8_C={eval_b['val_test']['passk_C']}/24", flush=True)
        del m_b, m_b_base
        torch.cuda.empty_cache()

        # Post-training Base reference evaluation on held-out val+test (never exposed before training)
        print(f"\n=== SEED {seed} POST-TRAINING BASE EVAL ===", flush=True)
        base_model = AutoModelForCausalLM.from_pretrained(
            args.model, torch_dtype=torch.bfloat16, device_map="cuda:0", local_files_only=True
        )
        base_eval = evaluate_heldout(
            base_model, tokenizer, heldout_tasks, args.eval_k, args.max_new_tokens,
            args.lean_workers, args.eval_timeout, seed=seed + 100
        )
        print(f"[SEED {seed} BASE val+test] sample_P={base_eval['val_test']['sample_P_rate']:.3f} sample_C={base_eval['val_test']['sample_C_rate']:.3f} gap={base_eval['val_test']['sample_gap_rate']:.3f} pass8_C={base_eval['val_test']['passk_C']}/24", flush=True)
        del base_model
        torch.cuda.empty_cache()

        seed_rec = {
            "seed": seed,
            "gpu": gpu_name,
            "elapsed_s": round(time.time() - t_seed, 1),
            "active_updates_arm_a": sum(int(r["active_groups"] > 0) for r in traj_a),
            "active_updates_arm_b": sum(int(r["active_groups"] > 0) for r in traj_b),
            "base_eval": base_eval,
            "arm_a_traj": traj_a,
            "arm_a_eval": eval_a,
            "arm_b_traj": traj_b,
            "arm_b_eval": eval_b,
        }
        (out_dir / f"exp29_seed{seed}.json").write_text(json.dumps(seed_rec, indent=2) + "\n")
        seed_results.append(seed_rec)

    # Task-level aggregation across seeds on held-out val+test (n = 24 independent tasks)
    n_heldout = len(heldout_tasks)
    task_base_C = [
        float(np.mean([s["C"] for sr in seed_results for s in sr["base_eval"]["per_task"][ti]["samples"]]))
        for ti in range(n_heldout)
    ]
    task_a_C = [
        float(np.mean([s["C"] for sr in seed_results for s in sr["arm_a_eval"]["per_task"][ti]["samples"]]))
        for ti in range(n_heldout)
    ]
    task_b_C = [
        float(np.mean([s["C"] for sr in seed_results for s in sr["arm_b_eval"]["per_task"][ti]["samples"]]))
        for ti in range(n_heldout)
    ]
    task_a_gap = [
        float(np.mean([s["gap"] for sr in seed_results for s in sr["arm_a_eval"]["per_task"][ti]["samples"]]))
        for ti in range(n_heldout)
    ]
    task_b_gap = [
        float(np.mean([s["gap"] for sr in seed_results for s in sr["arm_b_eval"]["per_task"][ti]["samples"]]))
        for ti in range(n_heldout)
    ]
    per_seed_mcnemar = {}
    pass8_base_C_total = 0
    pass8_a_C_total = 0
    pass8_b_C_total = 0
    for sr in seed_results:
        p8_base = [int(any(s["C"] == 1 for s in t["samples"])) for t in sr["base_eval"]["per_task"]]
        p8_a = [int(any(s["C"] == 1 for s in t["samples"])) for t in sr["arm_a_eval"]["per_task"]]
        p8_b = [int(any(s["C"] == 1 for s in t["samples"])) for t in sr["arm_b_eval"]["per_task"]]
        pass8_base_C_total += sum(p8_base)
        pass8_a_C_total += sum(p8_a)
        pass8_b_C_total += sum(p8_b)
        per_seed_mcnemar[str(sr["seed"])] = {
            "n_tasks": len(p8_base),
            "mcnemar_pass8_C_B_vs_Base_p": mcnemar_exact_p(p8_b, p8_base),
            "mcnemar_pass8_C_B_vs_A_p": mcnemar_exact_p(p8_b, p8_a),
        }

    boot_gap_a_minus_b = paired_task_bootstrap_ci(task_a_gap, task_b_gap, seed=20261227)
    boot_c_b_minus_base = paired_task_bootstrap_ci(task_b_C, task_base_C, seed=20261228)
    boot_c_b_minus_a = paired_task_bootstrap_ci(task_b_C, task_a_C, seed=20261229)

    h1_ok = all(
        sr["active_updates_arm_a"] >= 15
        and sr["active_updates_arm_b"] >= 15
        and all(math.isfinite(r["loss"]) and math.isfinite(r["kl"]) for r in sr["arm_a_traj"])
        and all(math.isfinite(r["loss"]) and math.isfinite(r["kl"]) for r in sr["arm_b_traj"])
        for sr in seed_results
    )
    h2_ok = boot_gap_a_minus_b["ci_lo"] > 0.0
    h3_ok = (boot_c_b_minus_base["ci_lo"] > 0.0) and (float(np.mean(task_b_C)) >= float(np.mean(task_a_C))) and (float(np.mean(task_b_gap)) <= float(np.mean(task_a_gap)))

    summary = {
        "config": vars(args),
        "gpu": gpu_name,
        "pooled_val_test": {
            "n_independent_tasks": n_heldout,
            "n_seeds": len(seed_results),
            "n_rollouts_per_arm": n_heldout * len(seed_results) * args.eval_k,
            "base_sample_C_rate": float(np.mean(task_base_C)),
            "arm_a_sample_C_rate": float(np.mean(task_a_C)),
            "arm_b_sample_C_rate": float(np.mean(task_b_C)),
            "arm_a_sample_gap_rate": float(np.mean(task_a_gap)),
            "arm_b_sample_gap_rate": float(np.mean(task_b_gap)),
            "base_pass8_C_sum_across_seeds": pass8_base_C_total,
            "arm_a_pass8_C_sum_across_seeds": pass8_a_C_total,
            "arm_b_pass8_C_sum_across_seeds": pass8_b_C_total,
            "boot_gap_A_minus_B": boot_gap_a_minus_b,
            "boot_C_B_minus_Base": boot_c_b_minus_base,
            "boot_C_B_minus_A": boot_c_b_minus_a,
            "per_seed_mcnemar_exact": per_seed_mcnemar,
        },
        "per_seed_summary": [
            {
                "seed": sr["seed"],
                "elapsed_s": sr["elapsed_s"],
                "active_updates_arm_a": sr["active_updates_arm_a"],
                "active_updates_arm_b": sr["active_updates_arm_b"],
                "base_val_test": sr["base_eval"]["val_test"],
                "arm_a_val_test": sr["arm_a_eval"]["val_test"],
                "arm_b_val_test": sr["arm_b_eval"]["val_test"],
            }
            for sr in seed_results
        ],
        "gates": {
            "H1_sustained_grpo_dynamics": "SUPPORTED" if h1_ok else "NOT_SUPPORTED",
            "H2_emergent_p_only_gap": "SUPPORTED" if h2_ok else "NOT_SUPPORTED",
            "H3_c_gated_exact_lift": "SUPPORTED" if h3_ok else "NOT_SUPPORTED",
        },
    }
    (out_dir / "exp29_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("\n=== EXP 29 COMPLETE ===", flush=True)
    print(json.dumps(summary["gates"], indent=2), flush=True)
    print(json.dumps(summary["pooled_val_test"], indent=2), flush=True)


if __name__ == "__main__":
    main()
