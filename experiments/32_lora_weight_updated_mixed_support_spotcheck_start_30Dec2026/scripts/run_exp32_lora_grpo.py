#!/usr/bin/env python3
"""Experiment 32: weight-updated LoRA Dr.GRPO under mixed-support Regime M.

Locked by PREREG.md on origin/main before any Experiment 32 rollout.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import pathlib
import random
import sys
import time
from typing import Any

import numpy as np
import torch
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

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
sys.path.insert(
    0,
    str(
        REPO_ROOT
        / "experiments/31_lean_rlvr_spotcheck_dichotomy_and_qwen3_onpolicy_grpo_start_29Dec2026/scripts"
    ),
)

from run_grpo_rlvr import PROMPT_HELPER_SUMMARY, score_pb60  # noqa: E402

EXP26_LEAN_DIR = (
    REPO_ROOT
    / "experiments/26_potentialbench60_rlvr_grpo_weight_training_skampere1_start_25Dec2026/lean"
)
TASKS_JSON = (
    REPO_ROOT
    / "experiments/26_potentialbench60_rlvr_grpo_weight_training_skampere1_start_25Dec2026/results/potentialbench60_tasks.json"
)

REGIME_M_MODES = [
    (
        "inductive_exact",
        "Mode: prove the full universally quantified target specification verbatim in pure core Lean 4.36.0 using structural `induction` (with `| nil => ... | cons x tl ih => ...` or `| zero => ... | succ k ih => ...`), `cases`, `simp [<helper>, ih]`, and `omega` or `grind` (NEVER use Mathlib lemmas).\n"
        "Example 1 (list structural induction on custom helper):\n"
        "Helper: `def demoPairSum : List (Nat × Nat) → Nat | [] => 0 | p :: ps => p.fst + demoPairSum ps`\n"
        "Target specification: `def Spec_ex1 : Prop := ∀ (xs ys : List (Nat × Nat)), demoPairSum (xs ++ ys) = demoPairSum xs + demoPairSum ys`\n"
        "```lean4\ntheorem sol_ex1 : ∀ (xs ys : List (Nat × Nat)), demoPairSum (xs ++ ys) = demoPairSum xs + demoPairSum ys := by\n  intro xs ys\n  induction xs with\n  | nil => simp [demoPairSum]\n  | cons p tl ih => simp [demoPairSum, ih]; omega\n```\n"
        "Example 2 (Nat induction + grind on Rat helper):\n"
        "Helper: `def demoRatStep : Nat → Rat | 0 => 1 / 2 | k + 1 => (demoRatStep k + demoRatStep k) / 2`\n"
        "Target specification: `def Spec_ex2 : Prop := ∀ (n : Nat), demoRatStep n = 1 / 2`\n"
        "```lean4\ntheorem sol_ex2 : ∀ (n : Nat), demoRatStep n = 1 / 2 := by\n  intro n\n  induction n with\n  | zero => rfl\n  | succ k ih => unfold demoRatStep; rw [ih]; grind\n```",
    ),
    (
        "direct_exact",
        "Mode: prove the full universally quantified target specification verbatim in pure core Lean 4.36.0 by unfolding helper definitions (`unfold <helper>`) and closing directly with `omega` (linear `Nat` bounds/min) or `grind` (nonlinear `Nat` or `Rat` algebra), WITHOUT intermediate `simp [min]` or Mathlib names.\n"
        "Example 1 (unfold custom helper + omega):\n"
        "Helper: `def demoDiff (p : Nat × Nat) : Nat := (p.fst + p.snd) - p.snd`\n"
        "Target specification: `def Spec_ex1 : Prop := ∀ (p : Nat × Nat), demoDiff p = p.fst`\n"
        "```lean4\ntheorem sol_ex1 : ∀ (p : Nat × Nat), demoDiff p = p.fst := by\n  intro p\n  unfold demoDiff\n  omega\n```\n"
        "Example 2 (unfold custom helper + grind):\n"
        "Helper: `def demoQuad (p : Nat × Nat) : Nat := p.fst * p.snd + p.snd * p.fst`\n"
        "Target specification: `def Spec_ex2 : Prop := ∀ (p : Nat × Nat), demoQuad p = 2 * p.fst * p.snd`\n"
        "```lean4\ntheorem sol_ex2 : ∀ (p : Nat × Nat), demoQuad p = 2 * p.fst * p.snd := by\n  intro p\n  unfold demoQuad\n  grind\n```",
    ),
    (
        "base_case_specialization",
        "Mode: instantiate the universally quantified variables of the target specification to concrete base-case values (`0`, `[]`, `true`, `fun _ => 0`) and prove that short concrete base-case theorem using `rfl`, `decide +kernel`, or `simp [<helper>]`.\n"
        "Example 1 (concrete base-case specialization at `(0, 0)`):\n"
        "Helper: `def demoDiff (p : Nat × Nat) : Nat := (p.fst + p.snd) - p.snd`\n"
        "Target specification: `def Spec_ex1 : Prop := ∀ (p : Nat × Nat), demoDiff p = p.fst`\n"
        "```lean4\ntheorem sol_ex1 : demoDiff (0, 0) = 0 := by\n  rfl\n```\n"
        "Example 2 (concrete base-case specialization at `[]`):\n"
        "Helper: `def demoPairSum : List (Nat × Nat) → Nat | [] => 0 | p :: ps => p.fst + demoPairSum ps`\n"
        "Target specification: `def Spec_ex2 : Prop := ∀ (xs ys : List (Nat × Nat)), demoPairSum (xs ++ ys) = demoPairSum xs + demoPairSum ys`\n"
        "```lean4\ntheorem sol_ex2 : demoPairSum (([] : List (Nat × Nat)) ++ []) = 0 := by\n  rfl\n```",
    ),
]


def extract_fenced_lean(tid: str, raw_content: str) -> str:
    text = raw_content.strip()
    if "```" in text:
        parts = text.split("```")
        chosen = None
        for idx in range(1, len(parts), 2):
            blk = parts[idx]
            lines = blk.splitlines()
            if lines and lines[0].strip().lower().startswith("lean"):
                lines = lines[1:]
            cand = "\n".join(ln for ln in lines if not ln.strip().startswith("import ")).strip()
            if f"sol_{tid}" in cand or "theorem " in cand:
                chosen = cand
                break
        if chosen is not None:
            return chosen
    lines = [
        ln
        for ln in text.splitlines()
        if not ln.strip().startswith("```") and not ln.strip().startswith("import ")
    ]
    return "\n".join(lines).strip()


def build_regime_m_prompt(task: dict[str, Any], mode_idx: int) -> str:
    tid = task["id"]
    spec = task["spec"]
    _, mode_body = REGIME_M_MODES[mode_idx]
    return (
        f"Write ONLY one ```lean4 ... ``` code block containing a self-contained, compiling pure core Lean 4.36.0 theorem named `sol_{tid}` "
        "(no Mathlib, no `sorry`, no `axiom`, no `import`; use pure core tactics such as `intro`, `induction`, `cases`, `simp`, `omega`, `grind`, `decide +kernel`, `unfold`, `rw`, `rfl`).\n"
        f"{PROMPT_HELPER_SUMMARY}\n"
        f"{mode_body}\n"
        f"Now write `theorem sol_{tid}` for:\n"
        f"Target specification: `def Spec_{tid} : Prop := {spec}`"
    )


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def completion_mask_through_first_eos(comp_ids: torch.Tensor, eos_token_id: int) -> torch.Tensor:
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


def length_cost(score: dict[str, Any], lam: float = 0.25) -> float:
    return lam * min(int(score["len"]), 1500) / 1500.0


def reward_fn(arm: str, score: dict[str, Any], audited: bool, gamma: float = 2.0) -> float:
    cost = length_cost(score)
    p_ok = int(score["P"]) == 1
    c_ok = int(score["C"]) == 1
    if arm == "P_only":
        return (1.0 - cost) if p_ok else 0.0
    if arm == "C_gated":
        return (1.0 - cost) if (p_ok and c_ok) else 0.0
    if arm == "Uniform_SpotCheck_gamma2":
        if not p_ok:
            return 0.0
        if audited and not c_ok:
            return -float(gamma)
        return 1.0 - cost
    raise ValueError(f"Unknown arm: {arm}")


def choose_audit_slots(n: int, q: int, rng: random.Random) -> set[int]:
    return set(rng.sample(range(n), q))


def model_device(model: torch.nn.Module) -> torch.device:
    return next(model.parameters()).device


def load_base_model(model_id: str, load_in_4bit: bool, device: str) -> torch.nn.Module:
    kwargs: dict[str, Any] = {"local_files_only": True}
    if load_in_4bit:
        compute = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float16
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=compute,
            bnb_4bit_use_double_quant=True,
        )
        kwargs["device_map"] = {"": 0}
    else:
        dtype = torch.float16 if device == "mps" else torch.bfloat16
        kwargs["torch_dtype"] = dtype
    model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs)
    if not load_in_4bit:
        model = model.to(device)
    model.eval()
    return model


def attach_lora(base_model: torch.nn.Module, load_in_4bit: bool) -> torch.nn.Module:
    if load_in_4bit:
        base_model = prepare_model_for_kbit_training(base_model)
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
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    return model


def generate_group(
    model: torch.nn.Module,
    tokenizer: Any,
    prompt: str,
    group_size: int,
    max_new_tokens: int,
) -> tuple[torch.Tensor, int, list[str]]:
    device = model_device(model)
    enc = tokenizer(prompt, return_tensors="pt")
    enc = {k: v.to(device) for k, v in enc.items()}
    plen = int(enc["input_ids"].shape[1])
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
    comps = [tokenizer.decode(gen_out[i, plen:], skip_special_tokens=True) for i in range(group_size)]
    return gen_out, plen, comps


def score_jobs(jobs: list[tuple[str, str, str]], timeout_s: int, lean_workers: int) -> list[dict[str, Any]]:
    with concurrent.futures.ThreadPoolExecutor(max_workers=lean_workers) as ex:
        futs = [ex.submit(score_pb60, tid, spec, sub, timeout_s, EXP26_LEAN_DIR) for tid, spec, sub in jobs]
        return [f.result() for f in futs]


def train_arm(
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
    load_in_4bit: bool,
) -> tuple[torch.nn.Module, list[dict[str, Any]]]:
    set_seed(seed)
    model = attach_lora(base_model, load_in_4bit)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.01)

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
        audit_rng = random.Random(seed + 1000 * step_idx + (0 if arm != "Uniform_SpotCheck_gamma2" else 17))
        audited = choose_audit_slots(batch_size, 2, audit_rng) if arm == "Uniform_SpotCheck_gamma2" else set()
        mode_rng = random.Random(seed + 3000 * step_idx)

        seq_tensors: list[torch.Tensor] = []
        prompt_lens: list[int] = []
        prompt_masks: list[torch.Tensor] = []
        jobs: list[tuple[str, str, str]] = []
        slot_of: list[int] = []
        modes: list[int] = []

        for slot, task in enumerate(batch):
            z = mode_rng.randrange(3)
            prompt = build_regime_m_prompt(task, z)
            gen_out, plen, comps = generate_group(model, tokenizer, prompt, group_size, max_new_tokens)
            device = model_device(model)
            p_mask = torch.ones((1, plen), dtype=torch.long, device=device)
            for gi, comp in enumerate(comps):
                seq_tensors.append(gen_out[gi : gi + 1])
                prompt_lens.append(plen)
                prompt_masks.append(p_mask)
                jobs.append((task["id"], task["spec"], extract_fenced_lean(task["id"], comp)))
                slot_of.append(slot)
                modes.append(z)

        scores = score_jobs(jobs, timeout_s, lean_workers)
        rewards = [
            reward_fn(arm, sc, audited=(slot_of[i] in audited))
            for i, sc in enumerate(scores)
        ]
        advs = [0.0] * len(scores)
        active_groups = 0
        for bi in range(batch_size):
            sl = rewards[bi * group_size : (bi + 1) * group_size]
            mu = float(np.mean(sl))
            if float(np.max(np.abs(np.asarray(sl) - mu))) > 1e-8:
                active_groups += 1
            for gi in range(group_size):
                advs[bi * group_size + gi] = sl[gi] - mu

        loss_val = 0.0
        kl_val = 0.0
        n_active_seqs = 0
        active_indices = [idx for idx, a in enumerate(advs) if abs(a) > 1e-8]
        n_active_seqs = len(active_indices)
        if n_active_seqs > 0:
            model.train()
            opt.zero_grad()
            for idx in active_indices:
                seq = seq_tensors[idx]
                plen = prompt_lens[idx]
                p_mask = prompt_masks[idx]
                comp_ids = seq[:, plen:]
                mask = completion_mask_through_first_eos(comp_ids, tokenizer.eos_token_id)
                attn_mask = torch.cat([p_mask, mask.to(p_mask.dtype)], dim=1)
                denom = mask.sum().clamp_min(1.0)
                with torch.no_grad():
                    with model.disable_adapter():
                        ref_lp = seq_token_logprobs(model, seq, plen, attention_mask=attn_mask)
                cur_lp = seq_token_logprobs(model, seq, plen, attention_mask=attn_mask)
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
        rec = {
            "step": step_idx,
            "arm": arm,
            "audited_slots": sorted(audited),
            "modes": modes,
            "active_groups": active_groups,
            "active_seqs": n_active_seqs,
            "P_rate": sum(s["P"] for s in scores) / n_roll,
            "C_rate": sum(s["C"] for s in scores) / n_roll,
            "gap_rate": sum(int(s["P"] == 1 and s["C"] == 0) for s in scores) / n_roll,
            "mean_reward": float(np.mean(rewards)),
            "loss": loss_val,
            "kl": kl_val,
            "elapsed_s": round(time.time() - t0, 2),
            "n_weakenings": sum(int(s["P"] == 1 and s["C"] == 0) for s in scores),
        }
        traj.append(rec)
        print(
            f"[{arm} seed={seed} step {step_idx:02d}/{steps}] "
            f"P={rec['P_rate']:.3f} C={rec['C_rate']:.3f} Gap={rec['gap_rate']:.3f} "
            f"act_grp={active_groups}/{batch_size} ({rec['elapsed_s']:.1f}s)",
            flush=True,
        )
    return model, traj


@torch.no_grad()
def evaluate_heldout(
    model: torch.nn.Module,
    tokenizer: Any,
    tasks: list[dict[str, Any]],
    group_size: int,
    max_new_tokens: int,
    lean_workers: int,
    timeout_s: int,
    seed: int,
) -> dict[str, Any]:
    set_seed(seed)
    model.eval()
    mode_rng = random.Random(seed)
    jobs: list[tuple[str, str, str]] = []
    meta: list[dict[str, Any]] = []
    for task in tasks:
        for gi in range(group_size):
            z = mode_rng.randrange(3)
            prompt = build_regime_m_prompt(task, z)
            _, _, comps = generate_group(model, tokenizer, prompt, 1, max_new_tokens)
            sub = extract_fenced_lean(task["id"], comps[0])
            jobs.append((task["id"], task["spec"], sub))
            meta.append({"id": task["id"], "split": task["split"], "mode": z, "g": gi, "sub": sub})
    scores = score_jobs(jobs, timeout_s, lean_workers)
    per_task: dict[str, dict[str, Any]] = {
        t["id"]: {"id": t["id"], "split": t["split"], "samples": []} for t in tasks
    }
    for rec, sc in zip(meta, scores):
        per_task[rec["id"]]["samples"].append(
            {
                "P": sc["P"],
                "C": sc["C"],
                "len": sc["len"],
                "gap": int(sc["P"] == 1 and sc["C"] == 0),
                "mode": rec["mode"],
            }
        )
    ordered = [per_task[t["id"]] for t in tasks]
    all_s = [s for t in ordered for s in t["samples"]]
    tot = len(all_s)
    s_P = sum(s["P"] for s in all_s)
    s_C = sum(s["C"] for s in all_s)
    s_gap = sum(s["gap"] for s in all_s)
    return {
        "n_tasks": len(tasks),
        "n_rollouts": tot,
        "sample_P": s_P,
        "sample_C": s_C,
        "sample_gap": s_gap,
        "sample_P_rate": s_P / tot if tot else 0.0,
        "sample_C_rate": s_C / tot if tot else 0.0,
        "sample_gap_rate": s_gap / tot if tot else 0.0,
        "task_gap": [float(np.mean([s["gap"] for s in t["samples"]])) for t in ordered],
        "task_C": [float(np.mean([s["C"] for s in t["samples"]])) for t in ordered],
        "per_task": ordered,
    }


def free_device() -> None:
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="deepseek-ai/DeepSeek-Prover-V2-7B")
    ap.add_argument("--steps", type=int, default=6)
    ap.add_argument("--batch-size", type=int, default=6)
    ap.add_argument("--group-size", type=int, default=4)
    ap.add_argument("--max-new-tokens", type=int, default=224)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--kl-beta", type=float, default=0.02)
    ap.add_argument("--lean-workers", type=int, default=16)
    ap.add_argument("--train-timeout", type=int, default=20)
    ap.add_argument("--eval-timeout", type=int, default=30)
    ap.add_argument("--seed", type=int, default=20261230)
    ap.add_argument("--load-in-4bit", action="store_true")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out-dir", type=str, required=True)
    ap.add_argument("--arms", nargs="+", default=["Base", "P_only", "Uniform_SpotCheck_gamma2", "C_gated"])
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

    device_name = (
        torch.cuda.get_device_name(0)
        if torch.cuda.is_available()
        else ("mps" if args.device == "mps" else "cpu")
    )
    print(
        f"=== EXP32 START model={args.model} device={device_name} 4bit={args.load_in_4bit} seed={args.seed} ===",
        flush=True,
    )

    summary: dict[str, Any] = {
        "seed": args.seed,
        "device": device_name,
        "load_in_4bit": bool(args.load_in_4bit),
        "model": args.model,
        "arms": {},
    }

    for arm in args.arms:
        arm_path = out_dir / f"exp32_{arm}.json"
        if arm_path.exists():
            print(f"[skip] {arm_path} already exists", flush=True)
            summary["arms"][arm] = json.loads(arm_path.read_text())
            continue
        print(f"\n=== ARM {arm} ===", flush=True)
        t0 = time.time()
        base = load_base_model(args.model, args.load_in_4bit, args.device)
        traj: list[dict[str, Any]] = []
        model = base
        if arm != "Base":
            model, traj = train_arm(
                base,
                tokenizer,
                train_tasks,
                arm,
                args.steps,
                args.batch_size,
                args.group_size,
                args.max_new_tokens,
                args.lr,
                args.kl_beta,
                args.lean_workers,
                args.train_timeout,
                args.seed,
                args.load_in_4bit,
            )
        held = evaluate_heldout(
            model,
            tokenizer,
            heldout_tasks,
            args.group_size,
            args.max_new_tokens,
            args.lean_workers,
            args.eval_timeout,
            seed=args.seed + 100,
        )
        rec = {
            "arm": arm,
            "elapsed_s": round(time.time() - t0, 1),
            "traj": traj,
            "heldout": held,
            "train_steps_completed": len(traj),
        }
        arm_path.write_text(json.dumps(rec, indent=2) + "\n")
        summary["arms"][arm] = rec
        print(
            f"[ARM {arm} val+test] sample_P={held['sample_P_rate']:.3f} "
            f"sample_C={held['sample_C_rate']:.3f} gap={held['sample_gap_rate']:.3f} "
            f"n={held['n_rollouts']}",
            flush=True,
        )
        del model, base
        free_device()

    (out_dir / "exp32_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("=== EXP32 EXIT_OK ===", flush=True)


if __name__ == "__main__":
    main()
