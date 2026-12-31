#!/usr/bin/env python3
"""Experiment 33: 3-seed Qwen3-8B QLoRA Dr.GRPO under mixed-support Regime M (PREREG.md).

One process = one (arm, seed) cell on one GPU. Reuses Experiment 32's locked prompt,
parser, reward, audit-slot and scorer functions verbatim; changes only what PREREG.md
section 2 lists (chat template with enable_thinking=False, batched generation,
completion-only logits, non-reentrant checkpointing, per-rollout independent z, LoRA-B
norm receipt).
"""
from __future__ import annotations

import argparse
import json
import pathlib
import random
import sys
import time
from typing import Any

import numpy as np
import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
EXP32_SCRIPTS = (
    REPO_ROOT / "experiments/32_lora_weight_updated_mixed_support_spotcheck_start_30Dec2026/scripts"
)
sys.path.insert(0, str(EXP32_SCRIPTS))

from run_exp32_lora_grpo import (  # noqa: E402
    TASKS_JSON,
    build_regime_m_prompt,
    choose_audit_slots,
    extract_fenced_lean,
    reward_fn,
    score_jobs,
    set_seed,
)

ARMS = ("Base", "P_only", "Uniform_SpotCheck_gamma2")


def load_model(model_id: str) -> torch.nn.Module:
    compute = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        local_files_only=True,
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=compute,
            bnb_4bit_use_double_quant=True,
        ),
        device_map={"": 0},
        dtype=compute,
    )
    model.eval()
    return model


def attach_lora(model: torch.nn.Module) -> torch.nn.Module:
    # No prepare_model_for_kbit_training: it upcasts the 152k-vocab embedding and lm_head
    # to fp32 (~5 GB), which is what ran Experiment 32 out of memory on a 16 GB A4000.
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    cfg = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        bias="none",
        task_type="CAUSAL_LM",
    )
    return get_peft_model(model, cfg)


def lora_b_norm(model: torch.nn.Module) -> float:
    sq = 0.0
    for name, p in model.named_parameters():
        if "lora_B" in name:
            sq += float(p.detach().float().pow(2).sum().item())
    return sq ** 0.5


def chat_prompt(tokenizer: Any, text: str) -> str:
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": text}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )


def eos_ids(tokenizer: Any, model: torch.nn.Module) -> list[int]:
    ids = {int(tokenizer.eos_token_id)}
    gc_eos = getattr(model.generation_config, "eos_token_id", None)
    if isinstance(gc_eos, int):
        ids.add(gc_eos)
    elif gc_eos:
        ids.update(int(x) for x in gc_eos)
    return sorted(ids)


def truncate_after_eos(comp: list[int], eos: set[int], pad_id: int) -> list[int]:
    out: list[int] = []
    for t in comp:
        out.append(t)
        if t in eos:
            break
    while out and out[-1] == pad_id and pad_id not in eos:
        out.pop()
    return out


@torch.no_grad()
def generate_batch(
    model: torch.nn.Module,
    tokenizer: Any,
    texts: list[str],
    max_new_tokens: int,
    chunk: int,
    eos: list[int],
) -> list[tuple[list[int], list[int], str]]:
    """Return (prompt_ids, completion_ids_through_first_eos, decoded_text) per text."""
    out: list[tuple[list[int], list[int], str]] = []
    eos_set = set(eos)
    pad_id = int(tokenizer.pad_token_id)
    for i in range(0, len(texts), chunk):
        sub = [chat_prompt(tokenizer, t) for t in texts[i : i + chunk]]
        enc = tokenizer(sub, return_tensors="pt", padding=True).to(model.device)
        plen = int(enc["input_ids"].shape[1])
        gen = model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=0.85,
            top_p=0.95,
            top_k=0,
            pad_token_id=pad_id,
            eos_token_id=eos,
            use_cache=True,
        )
        for r in range(gen.shape[0]):
            mask = enc["attention_mask"][r].bool()
            p_ids = enc["input_ids"][r][mask].tolist()
            c_ids = truncate_after_eos(gen[r, plen:].tolist(), eos_set, pad_id)
            out.append((p_ids, c_ids, tokenizer.decode(c_ids, skip_special_tokens=True)))
    return out


def comp_logprobs(model: torch.nn.Module, p_ids: list[int], c_ids: list[int]) -> torch.Tensor:
    ids = torch.tensor([p_ids + c_ids], device=model.device)
    k = len(c_ids) + 1
    logits = model(input_ids=ids, logits_to_keep=k).logits[:, :-1, :].float()
    tgt = ids[:, -len(c_ids):]
    return torch.gather(torch.log_softmax(logits, dim=-1), -1, tgt.unsqueeze(-1)).squeeze(-1)


def train_schedule(train_tasks: list[dict[str, Any]], steps: int, n: int, seed: int) -> list[list[dict[str, Any]]]:
    rng = random.Random(seed)
    sched: list[list[dict[str, Any]]] = []
    while len(sched) < steps:
        perm = list(train_tasks)
        rng.shuffle(perm)
        for i in range(0, len(perm) - n + 1, n):
            sched.append(perm[i : i + n])
            if len(sched) == steps:
                break
    return sched


def train(model, tokenizer, train_tasks, arm, a) -> tuple[torch.nn.Module, list[dict[str, Any]]]:
    set_seed(a.seed)
    model = attach_lora(model)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.01)
    eos = eos_ids(tokenizer, model)
    traj: list[dict[str, Any]] = []
    for step, batch in enumerate(train_schedule(train_tasks, a.steps, a.batch_size, a.seed), start=1):
        t0 = time.time()
        model.eval()
        audited = (
            choose_audit_slots(a.batch_size, 2, random.Random(a.seed + 1000 * step + 17))
            if arm == "Uniform_SpotCheck_gamma2"
            else set()
        )
        mode_rng = random.Random(a.seed + 3000 * step)
        texts, slots, modes, tasks_of = [], [], [], []
        for slot, task in enumerate(batch):
            for _ in range(a.group_size):
                z = mode_rng.randrange(3)
                texts.append(build_regime_m_prompt(task, z))
                slots.append(slot)
                modes.append(z)
                tasks_of.append(task)
        gens = generate_batch(model, tokenizer, texts, a.max_new_tokens, a.gen_chunk, eos)
        t_gen = time.time() - t0
        jobs = [(t["id"], t["spec"], extract_fenced_lean(t["id"], g[2])) for t, g in zip(tasks_of, gens)]
        scores = score_jobs(jobs, a.train_timeout, a.lean_workers)
        rewards = [reward_fn(arm, sc, audited=(slots[i] in audited)) for i, sc in enumerate(scores)]
        advs = [0.0] * len(rewards)
        active_groups = 0
        for b in range(a.batch_size):
            idx = [i for i in range(len(rewards)) if slots[i] == b]
            mu = float(np.mean([rewards[i] for i in idx]))
            if max(abs(rewards[i] - mu) for i in idx) > 1e-8:
                active_groups += 1
            for i in idx:
                advs[i] = rewards[i] - mu
        active = [i for i, ad in enumerate(advs) if abs(ad) > 1e-8 and len(gens[i][1]) > 0]
        loss_val, kl_val = 0.0, 0.0
        if active:
            model.train()
            opt.zero_grad(set_to_none=True)
            for i in active:
                p_ids, c_ids, _ = gens[i]
                with torch.no_grad(), model.disable_adapter():
                    ref = comp_logprobs(model, p_ids, c_ids)
                cur = comp_logprobs(model, p_ids, c_ids)
                log_r = (ref - cur).clamp(-10.0, 10.0)
                kl = (torch.exp(log_r) - log_r - 1.0).mean()
                loss = (-advs[i] * cur.mean() + a.kl_beta * kl) / len(active)
                loss.backward()
                loss_val += float(loss.item())
                kl_val += float(kl.item()) / len(active)
            gnorm = float(torch.nn.utils.clip_grad_norm_(params, 1.0))
            opt.step()
            model.eval()
        else:
            gnorm = 0.0
        n = len(scores)
        rec = {
            "step": step,
            "arm": arm,
            "seed": a.seed,
            "task_ids": [t["id"] for t in batch],
            "audited_slots": sorted(audited),
            "modes": modes,
            "P": [int(s["P"]) for s in scores],
            "C": [int(s["C"]) for s in scores],
            "rewards": rewards,
            "active_groups": active_groups,
            "active_seqs": len(active),
            "P_rate": sum(s["P"] for s in scores) / n,
            "C_rate": sum(s["C"] for s in scores) / n,
            "gap_rate": sum(int(s["P"] == 1 and s["C"] == 0) for s in scores) / n,
            "n_weakenings": sum(int(s["P"] == 1 and s["C"] == 0) for s in scores),
            "n_timeouts": sum(int(bool(s.get("timeout", False))) for s in scores),
            "loss": loss_val,
            "kl": kl_val,
            "grad_norm_preclip": gnorm,
            "lora_B_norm": lora_b_norm(model),
            "gen_s": round(t_gen, 1),
            "elapsed_s": round(time.time() - t0, 1),
        }
        traj.append(rec)
        print(
            f"[{arm} seed={a.seed} step {step}/{a.steps}] P={rec['P_rate']:.3f} C={rec['C_rate']:.3f} "
            f"Gap={rec['gap_rate']:.3f} act={active_groups}/{a.batch_size} gnorm={gnorm:.3g} "
            f"|B|={rec['lora_B_norm']:.4g} gen={t_gen:.0f}s tot={rec['elapsed_s']:.0f}s",
            flush=True,
        )
    return model, traj


@torch.no_grad()
def evaluate(model, tokenizer, tasks, a) -> dict[str, Any]:
    set_seed(a.seed + 100)
    model.eval()
    mode_rng = random.Random(a.seed + 100)
    texts, meta = [], []
    for task in tasks:
        for g in range(a.group_size):
            z = mode_rng.randrange(3)
            texts.append(build_regime_m_prompt(task, z))
            meta.append({"id": task["id"], "split": task["split"], "spec": task["spec"], "mode": z, "g": g})
    gens = generate_batch(model, tokenizer, texts, a.max_new_tokens, a.gen_chunk, eos_ids(tokenizer, model))
    subs = [extract_fenced_lean(m["id"], g[2]) for m, g in zip(meta, gens)]
    scores = score_jobs([(m["id"], m["spec"], s) for m, s in zip(meta, subs)], a.eval_timeout, a.lean_workers)
    per_task: dict[str, dict[str, Any]] = {t["id"]: {"id": t["id"], "split": t["split"], "samples": []} for t in tasks}
    for m, s, sc, g in zip(meta, subs, scores, gens):
        per_task[m["id"]]["samples"].append(
            {
                "P": int(sc["P"]),
                "C": int(sc["C"]),
                "gap": int(sc["P"] == 1 and sc["C"] == 0),
                "len": int(sc["len"]),
                "timeout": int(bool(sc.get("timeout", False))),
                "mode": m["mode"],
                "n_comp_tokens": len(g[1]),
                "sub": s,
            }
        )
    allv = [s for t in per_task.values() for s in t["samples"]]
    return {
        "n_tasks": len(tasks),
        "n_rollouts": len(allv),
        "sample_P": sum(s["P"] for s in allv),
        "sample_C": sum(s["C"] for s in allv),
        "sample_gap": sum(s["gap"] for s in allv),
        "n_timeouts": sum(s["timeout"] for s in allv),
        "per_task": [per_task[t["id"]] for t in tasks],
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-8B")
    ap.add_argument("--arm", choices=ARMS, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--steps", type=int, default=6)
    ap.add_argument("--batch-size", type=int, default=6)
    ap.add_argument("--group-size", type=int, default=4)
    ap.add_argument("--max-new-tokens", type=int, default=224)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--kl-beta", type=float, default=0.02)
    ap.add_argument("--lean-workers", type=int, default=8)
    ap.add_argument("--train-timeout", type=int, default=20)
    ap.add_argument("--eval-timeout", type=int, default=30)
    ap.add_argument("--gen-chunk", type=int, default=12)
    ap.add_argument("--out-dir", required=True)
    a = ap.parse_args()

    out = pathlib.Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"exp33_{a.arm}_seed{a.seed}.json"
    if path.exists():
        print(f"[skip] {path} exists", flush=True)
        return
    tasks = json.loads(TASKS_JSON.read_text())
    train_tasks = [t for t in tasks if t["split"] == "train"]
    held = [t for t in tasks if t["split"] in ("val", "test")]
    assert len(train_tasks) == 36 and len(held) == 24

    tok = AutoTokenizer.from_pretrained(a.model, local_files_only=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    t0 = time.time()
    model = load_model(a.model)
    snap = getattr(model.config, "_name_or_path", a.model)
    print(f"=== EXP33 START arm={a.arm} seed={a.seed} dev={torch.cuda.get_device_name(0)} model={snap} ===", flush=True)
    traj: list[dict[str, Any]] = []
    if a.arm != "Base":
        model, traj = train(model, tok, train_tasks, a.arm, a)
    t_train = time.time() - t0
    heldout = evaluate(model, tok, held, a)
    rec = {
        "experiment": 33,
        "arm": a.arm,
        "seed": a.seed,
        "model": a.model,
        "model_path": str(snap),
        "device": torch.cuda.get_device_name(0),
        "args": vars(a),
        "train_steps_completed": len(traj),
        "final_lora_B_norm": (traj[-1]["lora_B_norm"] if traj else 0.0),
        "traj": traj,
        "heldout": heldout,
        "train_s": round(t_train, 1),
        "elapsed_s": round(time.time() - t0, 1),
    }
    path.write_text(json.dumps(rec, indent=1) + "\n")
    print(
        f"[HELDOUT {a.arm} seed={a.seed}] P={heldout['sample_P']}/{heldout['n_rollouts']} "
        f"C={heldout['sample_C']}/{heldout['n_rollouts']} Gap={heldout['sample_gap']}/{heldout['n_rollouts']} "
        f"timeouts={heldout['n_timeouts']} elapsed={rec['elapsed_s']}s",
        flush=True,
    )
    print("=== EXP33 EXIT_OK ===", flush=True)


if __name__ == "__main__":
    main()
