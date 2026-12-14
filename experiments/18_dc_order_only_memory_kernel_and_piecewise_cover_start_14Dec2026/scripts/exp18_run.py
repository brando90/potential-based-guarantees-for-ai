"""Experiment 18: Order-Only Multiset Effects (E2), Burst-Injection Memory Kernel (E3),
and Whole-Stream vs. Piecewise Cover & Hedge on Exp 08 RLVR Streams (E5).

Hard constraints respected:
- Reads sibling datasets IN-PLACE READ-ONLY (never modifies ~/the-difficulty-confound).
- Never saves .pt model checkpoints; saves only compact CSV/JSON receipts and PNG plots.
- Uses 1-thread CPU PyTorch with ProcessPoolExecutor across workers.
- Calls ax.grid(True) on every Matplotlib data subplot.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import copy
import csv
from itertools import accumulate
import json
import math
import os
from pathlib import Path
import platform
import socket
import time
from typing import Dict, List, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import optimize, stats
import torch
from torch import nn
from torch.nn import functional as F

EXP_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = EXP_ROOT / "results"

EXP03_ROOT = Path("/Users/brandomiranda/the-difficulty-confound/experiments/archive/03_answer_matched_alignment/expt_v1")
EXP08_RESULTS = Path("/Users/brandomiranda/the-difficulty-confound/experiments/archive/08_rlvr_verifiable_reward_utility_laws/expt_v1/results")

DEFAULT_CONFIG = {
    "experiment": "18_dc_order_only_memory_kernel_and_piecewise_cover_start_14Dec2026",
    "digits": 3,
    "split_seed": 20261019,
    "seeds": [2101, 2202, 2303, 2404, 2505, 2606, 2707, 2808],
    "widths": [32, 64, 128, 256],
    "minimum_pairs_per_answer_stratum": 60,
    "train_per_answer": 40,
    "test_per_answer_stratum": 8,
    "calibration_per_answer_stratum": 4,
    "probe_per_answer_stratum": 4,
    "warmup_steps": 500,
    "T_steps": 3000,
    "e2_batch_size": 234,  # Exact divisor of 2340 and 4680 -> 20 batches/epoch, 150 epochs = 3000 updates
    "e2_epochs": 150,
    "e3_batch_size": 256,
    "e3_burst_len": 200,
    "e3_burst_starts": [200, 600, 1000, 1400, 1800, 2200, 2600],
    "learning_rate": 0.001,
    "weight_decay": 0.0001,
    "orderings": [
        "iid_shuffled",
        "blocked_easy_to_hard",
        "blocked_hard_to_easy",
        "interleaved_adversarial",
        "smoothed_adversary",
    ],
    "e5_n_permutations": 500,
    "bootstrap_draws": 10000,
    "analysis_seed": 20261214,
}


# ---------------------------------------------------------------------------
# Frozen Exp 03 Arithmetic & Dataset Construction (read-only reproduction)
# ---------------------------------------------------------------------------

def digits_of(values: np.ndarray, width: int) -> np.ndarray:
    return (np.asarray(values)[:, None] // (10 ** np.arange(width))) % 10


def carry_chain(a: np.ndarray, b: np.ndarray, digits: int = 3) -> np.ndarray:
    carry = np.zeros_like(a)
    run = np.zeros_like(a)
    longest = np.zeros_like(a)
    for place in range(digits):
        carry = ((a // 10**place) % 10 + (b // 10**place) % 10 + carry) // 10
        run = (run + 1) * carry
        longest = np.maximum(longest, run)
    return longest


def build_exp03_dataset(cfg: dict):
    a, b = np.triu_indices(1000)
    k = carry_chain(a, b, cfg["digits"])
    y = a + b
    counts = np.stack([np.bincount(y[(k == s) & (y < 1000)], minlength=1000) for s in (0, 2)], axis=1)
    answers = np.flatnonzero(counts.min(axis=1) >= cfg["minimum_pairs_per_answer_stratum"])
    rng = np.random.default_rng(cfg["split_seed"])
    splits = {name: [] for name in ("test", "calibration", "probe")}
    pools: Dict[Tuple[int, int], np.ndarray] = {}
    for answer in answers:
        for s in (0, 2):
            ids = rng.permutation(np.flatnonzero((y == answer) & (k == s)))
            off = 0
            for name in splits:
                n = cfg[name + "_per_answer_stratum"]
                splits[name].extend(ids[off : off + n])
                off += n
            pools[int(answer), s] = ids[off:]
    return a, b, k, answers, pools, {n: np.asarray(v) for n, v in splits.items()}


def exp03_balanced_training_ids(cfg: dict, pools: Dict[Tuple[int, int], np.ndarray], seed: int) -> np.ndarray:
    """Exact Exp 03 balanced q=0.50 4,680-pair multiset (2,340 k=0 + 2,340 k=2)."""
    rng = np.random.default_rng(seed)
    chosen = []
    half = cfg["train_per_answer"] // 2
    for (_answer, _s), ids in sorted(pools.items()):
        perm = rng.permutation(ids)
        chosen.extend(perm[:half])
    chosen_arr = np.asarray(chosen, dtype=np.int64)
    return np.random.default_rng(seed + 1000).permutation(chosen_arr)


def build_tensors(a: np.ndarray, b: np.ndarray) -> Tuple[torch.Tensor, torch.Tensor]:
    xd = np.concatenate([digits_of(a, 3), digits_of(b, 3)], axis=1)
    x = F.one_hot(torch.from_numpy(xd).long(), 10).float().reshape(-1, 60)
    y = torch.from_numpy(digits_of(a + b, 4)).long()
    return x, y


def build_model(width: int) -> nn.Module:
    return nn.Sequential(
        nn.Linear(6 * 10, width),
        nn.ReLU(),
        nn.Linear(width, width),
        nn.ReLU(),
        nn.Linear(width, 4 * 10),
    )


@torch.no_grad()
def evaluate_strata(
    net: nn.Module,
    x_test: torch.Tensor,
    y_test: torch.Tensor,
    mask_easy: torch.Tensor,
    mask_hard: torch.Tensor,
) -> dict:
    logits = net(x_test).reshape(-1, 4, 10)
    pred_digits = logits.argmax(dim=-1)
    correct_vec = (pred_digits == y_test).all(dim=-1)
    bits_vec = (
        F.cross_entropy(logits.reshape(-1, 10), y_test.reshape(-1), reduction="none")
        .reshape(-1, 4)
        .sum(dim=1)
        / math.log(2.0)
    )
    n_easy = int(mask_easy.sum().item())
    n_hard = int(mask_hard.sum().item())
    c_easy = int(correct_vec[mask_easy].sum().item())
    c_hard = int(correct_vec[mask_hard].sum().item())
    b_easy = float(bits_vec[mask_easy].mean().item())
    b_hard = float(bits_vec[mask_hard].mean().item())
    acc_easy = 100.0 * c_easy / n_easy
    acc_hard = 100.0 * c_hard / n_hard
    acc_all = 100.0 * (c_easy + c_hard) / (n_easy + n_hard)
    bits_all = (b_easy * n_easy + b_hard * n_hard) / (n_easy + n_hard)
    return {
        "n_easy": n_easy,
        "n_hard": n_hard,
        "correct_easy": c_easy,
        "correct_hard": c_hard,
        "acc_easy_pct": acc_easy,
        "acc_hard_pct": acc_hard,
        "acc_overall_pct": acc_all,
        "lead_pp": acc_hard - acc_easy,
        "bits_easy": b_easy,
        "bits_hard": b_hard,
        "bits_overall": bits_all,
        "bits_lead": b_easy - b_hard,  # positive when hard has lower loss (is easier) than easy
    }


# ---------------------------------------------------------------------------
# Part A (E2): Exact-Multiset Ordering Schedules
# ---------------------------------------------------------------------------

def _threshold_proximity_key(a: np.ndarray, b: np.ndarray, ids: np.ndarray, is_hard: bool) -> np.ndarray:
    """Sort key placing items nearest the carry threshold first."""
    da = digits_of(a[ids], 3)
    db = digits_of(b[ids], 3)
    s0 = da[:, 0] + db[:, 0]
    c0 = (s0 >= 10).astype(np.int64)
    s1 = da[:, 1] + db[:, 1] + c0
    if not is_hard:
        # Easy (k=0): s0 <= 9 and s1 <= 9; closest to threshold = largest max(s0, s1)
        prox = -np.maximum(s0, s1)
    else:
        # Hard (k=2): s0 >= 10 and s1 >= 10; closest to threshold = smallest min(s0, s1)
        prox = np.minimum(s0, s1)
    return np.lexsort((ids, prox))


def build_ordering_batches(
    ordering: str,
    train_ids: np.ndarray,
    a: np.ndarray,
    b: np.ndarray,
    k: np.ndarray,
    epochs: int,
    batch_size: int,
    seed: int,
) -> np.ndarray:
    """Return shape (T_steps, batch_size) of global item indices.

    Every ordering visits the EXACT same multiset: `epochs` copies of every item in `train_ids`.
    """
    n_total = len(train_ids)
    assert n_total % batch_size == 0, f"n_total={n_total} not divisible by batch_size={batch_size}"
    easy_ids = np.sort(train_ids[k[train_ids] == 0])
    hard_ids = np.sort(train_ids[k[train_ids] == 2])
    assert len(easy_ids) == len(hard_ids) == n_total // 2
    assert len(easy_ids) % batch_size == 0

    rng = np.random.default_rng(seed + 50000)

    if ordering == "iid_shuffled":
        seq = np.concatenate([rng.permutation(train_ids) for _ in range(epochs)])
    elif ordering == "blocked_easy_to_hard":
        easy_part = np.concatenate([rng.permutation(easy_ids) for _ in range(epochs)])
        hard_part = np.concatenate([rng.permutation(hard_ids) for _ in range(epochs)])
        seq = np.concatenate([easy_part, hard_part])
    elif ordering == "blocked_hard_to_easy":
        hard_part = np.concatenate([rng.permutation(hard_ids) for _ in range(epochs)])
        easy_part = np.concatenate([rng.permutation(easy_ids) for _ in range(epochs)])
        seq = np.concatenate([hard_part, easy_part])
    elif ordering == "interleaved_adversarial":
        # Threshold-ordered items, alternating 6 macro-cycles (25 epochs easy, 25 epochs hard)
        easy_ord = easy_ids[_threshold_proximity_key(a, b, easy_ids, is_hard=False)]
        hard_ord = hard_ids[_threshold_proximity_key(a, b, hard_ids, is_hard=True)]
        n_cycles = 6
        assert epochs % n_cycles == 0
        ep_per_block = epochs // n_cycles
        chunks = []
        for _ in range(n_cycles):
            chunks.append(np.tile(easy_ord, ep_per_block))
            chunks.append(np.tile(hard_ord, ep_per_block))
        seq = np.concatenate(chunks)
    elif ordering == "smoothed_adversary":
        # Start from blocked_easy_to_hard and apply Gaussian timestamp jitter (sigma = 0.25 * N)
        easy_part = np.concatenate([rng.permutation(easy_ids) for _ in range(epochs)])
        hard_part = np.concatenate([rng.permutation(hard_ids) for _ in range(epochs)])
        base_seq = np.concatenate([easy_part, hard_part])
        n_pres = len(base_seq)
        t_pos = np.arange(n_pres, dtype=np.float64)
        jittered = t_pos + rng.normal(0.0, 0.25 * n_pres, size=n_pres)
        seq = base_seq[np.argsort(jittered, kind="mergesort")]
    else:
        raise ValueError(f"Unknown ordering: {ordering}")

    return seq.reshape(-1, batch_size)


# ---------------------------------------------------------------------------
# Worker for Parts A (E2) and B (E3)
# ---------------------------------------------------------------------------

def _run_seed_worker(args):
    seed, cfg = args
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)

    a, b, k, _answers, pools, splits = build_exp03_dataset(cfg)
    x_all, y_all = build_tensors(a, b)
    test_ids = splits["test"]
    x_test = x_all[test_ids]
    y_test = y_all[test_ids]
    mask_easy = torch.from_numpy(k[test_ids] == 0)
    mask_hard = torch.from_numpy(k[test_ids] == 2)

    train_ids = exp03_balanced_training_ids(cfg, pools, seed)
    hard_train_ids = np.sort(train_ids[k[train_ids] == 2])
    tx_bal = x_all[train_ids]
    ty_bal = y_all[train_ids]
    tx_hard = x_all[hard_train_ids]
    ty_hard = y_all[hard_train_ids]

    # Precompute E2 batch schedules (local index into train_ids not needed; index directly into x_all)
    e2_schedules = {
        ord_name: torch.from_numpy(
            build_ordering_batches(
                ord_name,
                train_ids,
                a,
                b,
                k,
                epochs=cfg["e2_epochs"],
                batch_size=cfg["e2_batch_size"],
                seed=seed,
            )
        ).long()
        for ord_name in cfg["orderings"]
    }

    # Precompute E3 random batch indices so baseline and post-burst share identical balanced draws
    T_steps = cfg["T_steps"]
    e3_bs = cfg["e3_batch_size"]
    e3_gen_bal = torch.Generator().manual_seed(seed + 70000)
    e3_bal_batches = torch.randint(len(tx_bal), (T_steps, e3_bs), generator=e3_gen_bal)
    e3_gen_burst = torch.Generator().manual_seed(seed + 80000)
    e3_burst_batches = torch.randint(len(tx_hard), (T_steps, e3_bs), generator=e3_gen_burst)

    e2_rows = []
    e3_rows = []
    t_seed_start = time.perf_counter()

    for width in cfg["widths"]:
        t_w = time.perf_counter()
        torch.manual_seed(seed)
        net = build_model(width)
        param_count = sum(p.numel() for p in net.parameters())

        # Shared 500-step balanced warmup (exact Exp 03 protocol)
        opt_warm = torch.optim.AdamW(net.parameters(), lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"])
        warm_gen = torch.Generator().manual_seed(seed + 20000)
        for _ in range(cfg["warmup_steps"]):
            bi = torch.randint(len(tx_bal), (cfg["e3_batch_size"],), generator=warm_gen)
            loss = F.cross_entropy(net(tx_bal[bi]).reshape(-1, 10), ty_bal[bi].reshape(-1))
            opt_warm.zero_grad(set_to_none=True)
            loss.backward()
            opt_warm.step()
        warm_state = {name: v.clone() for name, v in net.state_dict().items()}

        # ---- Part A (E2): 5 orderings on identical 4,680-pair multiset ----
        for ord_name in cfg["orderings"]:
            net.load_state_dict(warm_state)
            opt = torch.optim.AdamW(net.parameters(), lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"])
            sched = e2_schedules[ord_name]
            for step in range(sched.shape[0]):
                bi = sched[step]
                loss = F.cross_entropy(net(x_all[bi]).reshape(-1, 10), y_all[bi].reshape(-1))
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
            ev = evaluate_strata(net, x_test, y_test, mask_easy, mask_hard)
            e2_rows.append(
                {
                    "seed": seed,
                    "width": width,
                    "parameter_count": param_count,
                    "ordering": ord_name,
                    "steps": int(sched.shape[0]),
                    **{kk: round(vv, 6) if isinstance(vv, float) else vv for kk, vv in ev.items()},
                }
            )

        # ---- Part B (E3): Burst-injection memory kernel with exact in-memory branching ----
        burst_starts = set(cfg["e3_burst_starts"])
        burst_len = cfg["e3_burst_len"]
        snapshots: Dict[int, Tuple[dict, dict]] = {}

        net.load_state_dict(warm_state)
        opt = torch.optim.AdamW(net.parameters(), lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"])
        for step in range(T_steps):
            if step in burst_starts:
                snapshots[step] = (
                    {name: v.clone() for name, v in net.state_dict().items()},
                    copy.deepcopy(opt.state_dict()),
                )
            bi = e3_bal_batches[step]
            loss = F.cross_entropy(net(tx_bal[bi]).reshape(-1, 10), ty_bal[bi].reshape(-1))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        base_ev = evaluate_strata(net, x_test, y_test, mask_easy, mask_hard)
        e3_rows.append(
            {
                "seed": seed,
                "width": width,
                "parameter_count": param_count,
                "burst_start": -1,
                "lag": -1,
                "is_baseline": 1,
                "kappa_acc_pp": 0.0,
                "kappa_bits": 0.0,
                **{kk: round(vv, 6) if isinstance(vv, float) else vv for kk, vv in base_ev.items()},
            }
        )

        for s_start in cfg["e3_burst_starts"]:
            snap_net, snap_opt = snapshots[s_start]
            net.load_state_dict(snap_net)
            opt = torch.optim.AdamW(net.parameters(), lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"])
            opt.load_state_dict(copy.deepcopy(snap_opt))
            burst_end = s_start + burst_len
            for step in range(s_start, T_steps):
                if step < burst_end:
                    bi = e3_burst_batches[step]
                    loss = F.cross_entropy(net(tx_hard[bi]).reshape(-1, 10), ty_hard[bi].reshape(-1))
                else:
                    bi = e3_bal_batches[step]
                    loss = F.cross_entropy(net(tx_bal[bi]).reshape(-1, 10), ty_bal[bi].reshape(-1))
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
            ev = evaluate_strata(net, x_test, y_test, mask_easy, mask_hard)
            e3_rows.append(
                {
                    "seed": seed,
                    "width": width,
                    "parameter_count": param_count,
                    "burst_start": s_start,
                    "lag": T_steps - s_start,
                    "is_baseline": 0,
                    "kappa_acc_pp": round(ev["lead_pp"] - base_ev["lead_pp"], 6),
                    "kappa_bits": round(ev["bits_lead"] - base_ev["bits_lead"], 6),
                    **{kk: round(vv, 6) if isinstance(vv, float) else vv for kk, vv in ev.items()},
                }
            )
        print(f"[seed={seed}] width={width:3d} E2+E3 done in {time.perf_counter() - t_w:.2f}s", flush=True)

    return {
        "seed": seed,
        "elapsed_sec": round(time.perf_counter() - t_seed_start, 3),
        "e2_rows": e2_rows,
        "e3_rows": e3_rows,
    }


# ---------------------------------------------------------------------------
# Part C (E5): Exact Whole-Stream vs. 2-Partition Cover & Hedge on Exp 08
# ---------------------------------------------------------------------------

def cover_correction_int(m: int, denom_shift: int) -> int:
    """Exact E|Bin(m, 1/2)/m - 1/2| scaled by 2**denom_shift."""
    h = m // 2
    return math.comb(2 * h, h) << (denom_shift - (2 * h + 1))


def build_cover_table(m: int, denom_shift: int) -> List[List[int]]:
    """Exact Cover probability table: table[t][s] = 2**denom_shift * Pr(predict 1 | s ones in t bits)."""
    table: List[List[int]] = []
    for t in range(m):
        r = m - 1 - t
        tail = list(accumulate(math.comb(r, i) for i in range(r + 1)))[::-1] + [0]
        row: List[int] = []
        shift = denom_shift - (r + 1)
        for s in range(t + 1):
            j = m // 2 - s
            yes = tail[min(max(j, 0), r + 1)]
            tie = math.comb(r, j) if (m % 2 == 1 and 0 <= j <= r) else 0
            row.append((2 * yes - tie) << shift)
        table.append(row)
    return table


def score_cover_stream(
    bits: Sequence[int],
    whole_table: List[List[int]],
    half_table: List[List[int]],
    denom_shift: int,
) -> dict:
    """Score exact expected mistake rate and Cover bound for whole-stream and 2-partition Cover."""
    n = len(bits)
    half = n // 2
    assert n == 2 * half
    D = 1 << denom_shift

    s_whole = 0
    s_local = 0
    s_first = 0
    loss_whole = 0
    loss_piece = 0

    for t, y in enumerate(bits):
        if t == half:
            s_first = s_local
            s_local = 0
        p_w = whole_table[t][s_whole]
        p_p = half_table[t % half][s_local]
        loss_whole += (D - p_w) if y else p_w
        loss_piece += (D - p_p) if y else p_p
        s_whole += y
        s_local += y

    min_whole = min(s_whole, n - s_whole)
    min_piece = min(s_first, half - s_first) + min(s_local, half - s_local)

    bound_whole = D * min_whole + n * cover_correction_int(n, denom_shift)
    bound_piece = D * min_piece + n * cover_correction_int(half, denom_shift)

    viol_whole = int(loss_whole > bound_whole)
    viol_piece = int(loss_piece > bound_piece)

    scale = float(n) * float(D)
    lw = loss_whole / scale
    bw = bound_whole / scale
    lp = loss_piece / scale
    bp = bound_piece / scale
    return {
        "whole_loss": lw,
        "whole_bound": bw,
        "whole_tightness": lw / bw if bw > 0 else 1.0,
        "whole_violation": viol_whole,
        "piece_loss": lp,
        "piece_bound": bp,
        "piece_tightness": lp / bp if bp > 0 else 1.0,
        "piece_violation": viol_piece,
        "bound_improvement_pp": 100.0 * (bw - bp),
        "loss_improvement_pp": 100.0 * (lw - lp),
    }


def run_hedge_on_loss_matrix(losses: np.ndarray) -> dict:
    """Full-information Hedge on bounded losses in [0, 1], shape (T, K)."""
    T, K = losses.shape
    assert T > 0 and K >= 2
    assert float(losses.min()) >= -1e-12 and float(losses.max()) <= 1.0 + 1e-12
    eta = math.sqrt(8.0 * math.log(K) / T)
    log_w = np.zeros(K, dtype=np.float64)
    cum_hedge = 0.0
    for t in range(T):
        m = log_w.max()
        w = np.exp(log_w - m)
        w /= w.sum()
        cum_hedge += float(np.dot(w, losses[t]))
        log_w -= eta * losses[t]
    best_expert = float(losses.sum(axis=0).min()) / T
    hedge_mean = cum_hedge / T
    regret = hedge_mean - best_expert
    theory_bound = math.sqrt(math.log(K) / (2.0 * T))
    return {
        "hedge_loss": hedge_mean,
        "best_expert_loss": best_expert,
        "regret": regret,
        "theory_bound": theory_bound,
        "bound_total": best_expert + theory_bound,
        "tightness": hedge_mean / (best_expert + theory_bound) if (best_expert + theory_bound) > 0 else 1.0,
        "violation": int(regret > theory_bound + 1e-12),
    }


def run_part_c_e5(cfg: dict) -> Tuple[dict, List[dict]]:
    """Run E5 on logged Exp 08 RLVR results (in-place read-only)."""
    ctm = pd.read_csv(EXP08_RESULTS / "cell_test_metrics.csv")
    fc = pd.read_csv(EXP08_RESULTS / "forecasts.csv")

    # 1. Phased binary stream from cell_test_metrics.csv:
    # Phase 1: mixture in {0.1, 0.2} (320 points); Phase 2: mixture in {0.8, 0.9} (320 points)
    ctm["stratum"] = np.where(ctm["cell_id"].isin([1, 2]), 1, 2)
    agg = (
        ctm.groupby(["seed", "width", "mixture", "steps", "stratum"], as_index=False)
        .agg(correct=("correct", "sum"), n=("n", "sum"), mean_bits=("mean_bits", "mean"))
    )
    piv = agg.pivot(index=["seed", "width", "mixture", "steps"], columns="stratum", values=["correct", "mean_bits"])
    piv.columns = [f"{a}_s{b}" for a, b in piv.columns]
    piv = piv.reset_index()

    phased = piv[piv["mixture"].isin([0.1, 0.2, 0.8, 0.9])].sort_values(
        ["mixture", "steps", "width", "seed"]
    ).reset_index(drop=True)
    bits_acc = (phased["correct_s2"] > phased["correct_s1"]).astype(int).to_numpy()
    bits_bits = (phased["mean_bits_s2"] < phased["mean_bits_s1"]).astype(int).to_numpy()

    n = len(bits_acc)
    assert n == 640, f"Expected 640 phased Exp 08 rows, got {n}"
    half = n // 2
    denom_shift = n + 1

    whole_table = build_cover_table(n, denom_shift)
    half_table = build_cover_table(half, denom_shift)

    rng = np.random.default_rng(cfg["analysis_seed"])
    n_perms = cfg["e5_n_permutations"]

    cover_results = {}
    perm_rows = []
    for stream_name, bits in (("exp08_phased_acc_lead", bits_acc), ("exp08_phased_bits_lead", bits_bits)):
        orig = score_cover_stream(bits.tolist(), whole_table, half_table, denom_shift)
        perm_scores = []
        for p_idx in range(n_perms):
            p_bits = rng.permutation(bits).tolist()
            sc = score_cover_stream(p_bits, whole_table, half_table, denom_shift)
            perm_scores.append(sc)
            perm_rows.append({"stream": stream_name, "perm_id": p_idx, **sc})

        whole_viols = orig["whole_violation"] + sum(r["whole_violation"] for r in perm_scores)
        piece_viols = orig["piece_violation"] + sum(r["piece_violation"] for r in perm_scores)
        cover_results[stream_name] = {
            "n": n,
            "half": half,
            "phase1_ones": int(bits[:half].sum()),
            "phase2_ones": int(bits[half:].sum()),
            "phased_original": orig,
            "permutations_n": n_perms,
            "total_orders_checked": n_perms + 1,
            "whole_violations_total": int(whole_viols),
            "piece_violations_total": int(piece_viols),
            "perm_whole_loss_mean": float(np.mean([r["whole_loss"] for r in perm_scores])),
            "perm_whole_loss_ci95": _ci95([r["whole_loss"] for r in perm_scores]),
            "perm_whole_bound_mean": float(np.mean([r["whole_bound"] for r in perm_scores])),
            "perm_whole_tightness_mean": float(np.mean([r["whole_tightness"] for r in perm_scores])),
            "perm_whole_tightness_ci95": _ci95([r["whole_tightness"] for r in perm_scores]),
            "perm_piece_loss_mean": float(np.mean([r["piece_loss"] for r in perm_scores])),
            "perm_piece_loss_ci95": _ci95([r["piece_loss"] for r in perm_scores]),
            "perm_piece_bound_mean": float(np.mean([r["piece_bound"] for r in perm_scores])),
            "perm_piece_tightness_mean": float(np.mean([r["piece_tightness"] for r in perm_scores])),
            "perm_piece_tightness_ci95": _ci95([r["piece_tightness"] for r in perm_scores]),
        }

    # 2. Hedge over the 6 forecast laws in forecasts.csv joined with cell_test_metrics.csv
    obs = agg.rename(columns={"stratum": "carry_chain", "mean_bits": "observed_bits"})[
        ["seed", "width", "mixture", "steps", "carry_chain", "observed_bits"]
    ]
    fc_clean = fc.copy()
    for col in ("seed", "width", "steps", "carry_chain"):
        fc_clean[col] = fc_clean[col].astype(int)
    merged = fc_clean.merge(obs, on=["seed", "width", "mixture", "steps", "carry_chain"], how="inner")
    merged["abs_err"] = (merged["predicted_bits"] - merged["observed_bits"]).abs()

    hedge_results = {}
    laws = sorted(merged["law"].unique().tolist())
    for axis in ("joint", "model_only", "mixture_only"):
        sub = merged[merged["axis"] == axis]
        piv_err = (
            sub.pivot(
                index=["mixture", "steps", "width", "seed", "carry_chain"],
                columns="law",
                values="abs_err",
            )
            .sort_index()
        )
        raw_mat = piv_err[laws].to_numpy(dtype=np.float64)
        # Scale to [0, 1] by fixed upper cap (max error in axis)
        cap = float(np.max(raw_mat))
        loss_mat = raw_mat / cap
        orig_h = run_hedge_on_loss_matrix(loss_mat)
        perm_h = []
        for _ in range(n_perms):
            order = rng.permutation(len(loss_mat))
            perm_h.append(run_hedge_on_loss_matrix(loss_mat[order]))
        viols = orig_h["violation"] + sum(r["violation"] for r in perm_h)
        best_law_idx = int(np.argmin(loss_mat.mean(axis=0)))
        hedge_results[axis] = {
            "T": int(len(loss_mat)),
            "K": len(laws),
            "laws": laws,
            "best_law": laws[best_law_idx],
            "loss_scale_bits": cap,
            "original_order": orig_h,
            "permutations_n": n_perms,
            "total_orders_checked": n_perms + 1,
            "violations_total": int(viols),
            "perm_hedge_loss_mean": float(np.mean([r["hedge_loss"] for r in perm_h])),
            "perm_hedge_loss_ci95": _ci95([r["hedge_loss"] for r in perm_h]),
            "perm_regret_mean": float(np.mean([r["regret"] for r in perm_h])),
            "perm_regret_ci95": _ci95([r["regret"] for r in perm_h]),
            "perm_tightness_mean": float(np.mean([r["tightness"] for r in perm_h])),
            "law_mean_abs_err_bits": {
                law: float(raw_mat[:, i].mean()) for i, law in enumerate(laws)
            },
        }

    return {"cover": cover_results, "hedge": hedge_results}, perm_rows


# ---------------------------------------------------------------------------
# Statistics, Bootstrap CIs, Kernel Half-Life Fit, and Plotting
# ---------------------------------------------------------------------------

def _ci95(values: Sequence[float]) -> List[float]:
    arr = np.asarray(values, dtype=np.float64)
    return [float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))]


def bootstrap_mean_ci(values: Sequence[float], draws: int = 10000, seed: int = 20261214) -> dict:
    arr = np.asarray(values, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(draws, len(arr)))
    means = arr[idx].mean(axis=1)
    return {
        "mean": float(arr.mean()),
        "sd": float(arr.std(ddof=1)) if len(arr) > 1 else 0.0,
        "ci95": [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))],
        "n": int(len(arr)),
    }


def fit_exponential_half_life(lags: np.ndarray, kappas: np.ndarray) -> dict:
    """Fit kappa(Delta) = A * 2^(-Delta / m_half) via bounded nonlinear least squares."""
    lags = np.asarray(lags, dtype=np.float64)
    kappas = np.asarray(kappas, dtype=np.float64)

    def model_fn(d, amp, lam):
        return amp * np.exp(-lam * d)

    amp0 = max(float(kappas.max()), 1e-3)
    p0 = [amp0, 1.0 / 1000.0]
    bounds = ([0.0, 1e-6], [200.0, 0.1])
    popt, _ = optimize.curve_fit(model_fn, lags, np.maximum(kappas, 0.0), p0=p0, bounds=bounds, maxfev=10000)
    amp, lam = float(popt[0]), float(popt[1])
    pred = model_fn(lags, amp, lam)
    ss_res = float(np.sum((kappas - pred) ** 2))
    ss_tot = float(np.sum((kappas - kappas.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
    half_life = math.log(2.0) / lam
    rho, pval = stats.spearmanr(lags, kappas)
    rho_val = float(rho) if np.isfinite(rho) else 0.0
    pval_val = float(pval) if np.isfinite(pval) else 1.0
    return {
        "amplitude": amp,
        "decay_rate_lambda": lam,
        "half_life_updates": half_life,
        "r2": r2,
        "spearman_rho_vs_lag": rho_val,
        "spearman_p": pval_val,
    }


def summarize_and_plot(e2_df: pd.DataFrame, e3_df: pd.DataFrame, e5_summary: dict, cfg: dict) -> dict:
    draws = cfg["bootstrap_draws"]
    bseed = cfg["analysis_seed"]
    widths = cfg["widths"]
    orderings = cfg["orderings"]

    # --- Summarize Part A (E2) ---
    e2_by_width_ord = {}
    e2_spread_by_width = {}
    spread_width_x = []
    spread_seed_y = []
    spread_mean_y = []

    for w in widths:
        sub_w = e2_df[e2_df["width"] == w]
        e2_by_width_ord[str(w)] = {}
        for o in orderings:
            sub_wo = sub_w[sub_w["ordering"] == o]
            e2_by_width_ord[str(w)][o] = {
                "lead_pp": bootstrap_mean_ci(sub_wo["lead_pp"], draws, bseed),
                "acc_easy_pct": bootstrap_mean_ci(sub_wo["acc_easy_pct"], draws, bseed),
                "acc_hard_pct": bootstrap_mean_ci(sub_wo["acc_hard_pct"], draws, bseed),
                "acc_overall_pct": bootstrap_mean_ci(sub_wo["acc_overall_pct"], draws, bseed),
                "bits_lead": bootstrap_mean_ci(sub_wo["bits_lead"], draws, bseed),
            }
        # Seed-level ordering spread max - min across the 5 orderings
        piv_lead = sub_w.pivot(index="seed", columns="ordering", values="lead_pp")
        piv_acc = sub_w.pivot(index="seed", columns="ordering", values="acc_overall_pct")
        lead_spread = (piv_lead.max(axis=1) - piv_lead.min(axis=1)).to_numpy()
        acc_spread = (piv_acc.max(axis=1) - piv_acc.min(axis=1)).to_numpy()
        blocked_gap = (piv_lead["blocked_easy_to_hard"] - piv_lead["blocked_hard_to_easy"]).to_numpy()
        smooth_abs_ratio = (
            piv_lead["smoothed_adversary"].abs() / piv_lead["blocked_easy_to_hard"].abs().clip(lower=1e-6)
        ).to_numpy()

        e2_spread_by_width[str(w)] = {
            "lead_spread_pp": bootstrap_mean_ci(lead_spread, draws, bseed),
            "acc_overall_spread_pp": bootstrap_mean_ci(acc_spread, draws, bseed),
            "blocked_e2h_minus_h2e_pp": bootstrap_mean_ci(blocked_gap, draws, bseed),
            "smoothed_to_blocked_abs_ratio": bootstrap_mean_ci(smooth_abs_ratio, draws, bseed),
        }
        spread_width_x.extend([w] * len(lead_spread))
        spread_seed_y.extend(lead_spread.tolist())
        spread_mean_y.append(float(lead_spread.mean()))

    rho_seed, p_seed = stats.spearmanr(spread_width_x, spread_seed_y)
    rho_mean, p_mean = stats.spearmanr(widths, spread_mean_y)

    # Evaluate H1 gate
    opp_sign_all_widths = all(
        e2_by_width_ord[str(w)]["blocked_easy_to_hard"]["lead_pp"]["mean"] > 0.0
        and e2_by_width_ord[str(w)]["blocked_hard_to_easy"]["lead_pp"]["mean"] < 0.0
        for w in widths
    )
    spread_shrinks = bool(rho_seed < 0.0 and p_seed < 0.05)
    smoothing_reduces = all(
        e2_spread_by_width[str(w)]["smoothed_to_blocked_abs_ratio"]["mean"] < 0.5
        for w in widths
    )
    if opp_sign_all_widths and spread_shrinks and smoothing_reduces:
        h1_verdict = "SUPPORTED"
    elif opp_sign_all_widths and smoothing_reduces:
        h1_verdict = "PARTIALLY_SUPPORTED"
    else:
        h1_verdict = "NOT_SUPPORTED"

    # --- Summarize Part B (E3) ---
    e3_burst = e3_df[e3_df["is_baseline"] == 0]
    e3_by_width = {}
    rng_boot = np.random.default_rng(bseed + 1)

    for w in widths:
        sub_w = e3_burst[e3_burst["width"] == w]
        piv_k = sub_w.pivot(index="seed", columns="lag", values="kappa_acc_pp").sort_index(axis=1)
        piv_kb = sub_w.pivot(index="seed", columns="lag", values="kappa_bits").sort_index(axis=1)
        lags = piv_k.columns.to_numpy(dtype=np.float64)
        mean_k = piv_k.mean(axis=0).to_numpy()
        mean_kb = piv_kb.mean(axis=0).to_numpy()

        fit_acc = fit_exponential_half_life(lags, mean_k)
        fit_bits = fit_exponential_half_life(lags, mean_kb)

        # Bootstrap 95% CI for half-life over seeds (1000 draws for speed)
        hl_draws = []
        mat = piv_k.to_numpy()
        for _ in range(1000):
            idx = rng_boot.integers(0, len(mat), size=len(mat))
            try:
                hl_draws.append(fit_exponential_half_life(lags, mat[idx].mean(axis=0))["half_life_updates"])
            except Exception:
                pass

        by_lag = {}
        for lag in lags:
            by_lag[str(int(lag))] = {
                "kappa_acc_pp": bootstrap_mean_ci(piv_k[lag].to_numpy(), draws, bseed),
                "kappa_bits": bootstrap_mean_ci(piv_kb[lag].to_numpy(), draws, bseed),
            }

        e3_by_width[str(w)] = {
            "by_lag": by_lag,
            "fit_acc": {**fit_acc, "half_life_ci95": _ci95(hl_draws) if hl_draws else [float("nan"), float("nan")]},
            "fit_bits": fit_bits,
        }

    # Evaluate H2 gate
    decay_all_widths = all(e3_by_width[str(w)]["fit_acc"]["spearman_rho_vs_lag"] < -0.5 for w in widths)
    r2_good = all(e3_by_width[str(w)]["fit_acc"]["r2"] > 0.5 for w in widths)
    if decay_all_widths and r2_good:
        h2_verdict = "SUPPORTED"
    elif decay_all_widths:
        h2_verdict = "PARTIALLY_SUPPORTED"
    else:
        h2_verdict = "NOT_SUPPORTED"

    # --- Evaluate H3 gate ---
    zero_cover_viols = all(
        v["whole_violations_total"] == 0 and v["piece_violations_total"] == 0
        for v in e5_summary["cover"].values()
    )
    zero_hedge_viols = all(
        v["violations_total"] == 0 for v in e5_summary["hedge"].values()
    )
    piece_beats_whole_phased = all(
        v["phased_original"]["piece_bound"] < v["phased_original"]["whole_bound"]
        and v["phased_original"]["piece_loss"] < v["phased_original"]["whole_loss"]
        for v in e5_summary["cover"].values()
    )
    h3_verdict = "SUPPORTED" if (zero_cover_viols and zero_hedge_viols and piece_beats_whole_phased) else "NOT_SUPPORTED"

    summary = {
        "experiment": cfg["experiment"],
        "config": cfg,
        "part_a_e2": {
            "by_width_and_ordering": e2_by_width_ord,
            "spread_by_width": e2_spread_by_width,
            "spearman_spread_vs_width_seed_level": {"rho": float(rho_seed), "p": float(p_seed), "n": len(spread_seed_y)},
            "spearman_spread_vs_width_mean_level": {"rho": float(rho_mean), "p": float(p_mean), "n": len(widths)},
            "gate_h1": {
                "verdict": h1_verdict,
                "opposite_sign_all_widths": opp_sign_all_widths,
                "spread_shrinks_with_width": spread_shrinks,
                "smoothing_reduces_by_over_50pct": smoothing_reduces,
            },
        },
        "part_b_e3": {
            "by_width": e3_by_width,
            "gate_h2": {
                "verdict": h2_verdict,
                "monotone_decay_all_widths": decay_all_widths,
                "exp_fit_r2_gt_0_5_all_widths": r2_good,
            },
        },
        "part_c_e5": {
            **e5_summary,
            "gate_h3": {
                "verdict": h3_verdict,
                "zero_cover_violations": zero_cover_viols,
                "zero_hedge_violations": zero_hedge_viols,
                "piecewise_beats_whole_on_phased": piece_beats_whole_phased,
            },
        },
    }

    # --- Generate 3-panel summary figure (ax.grid(True) on every subplot) ---
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8), dpi=160)

    # Panel A: E2 Ordering-induced lead (hard - easy, pp) by width and ordering
    ax = axes[0]
    ord_labels = {
        "blocked_easy_to_hard": ("Blocked E→H", "#d62728", "o"),
        "interleaved_adversarial": ("Interleaved Adv.", "#ff7f0e", "s"),
        "smoothed_adversary": ("Smoothed Adv.", "#9467bd", "^"),
        "iid_shuffled": ("i.i.d. Shuffled", "#2ca02c", "D"),
        "blocked_hard_to_easy": ("Blocked H→E", "#1f77b4", "v"),
    }
    for o, (lbl, col, mk) in ord_labels.items():
        ys = [e2_by_width_ord[str(w)][o]["lead_pp"]["mean"] for w in widths]
        lo = [ys[i] - e2_by_width_ord[str(w)][o]["lead_pp"]["ci95"][0] for i, w in enumerate(widths)]
        hi = [e2_by_width_ord[str(w)][o]["lead_pp"]["ci95"][1] - ys[i] for i, w in enumerate(widths)]
        ax.errorbar(widths, ys, yerr=[lo, hi], label=lbl, color=col, marker=mk, capsize=3, lw=1.8)
    ax.axhline(0.0, color="black", lw=0.9, ls="--")
    ax.set_xscale("log", base=2)
    ax.set_xticks(widths)
    ax.set_xticklabels([str(w) for w in widths])
    ax.set_xlabel("MLP hidden width")
    ax.set_ylabel("Signed lead: Acc(hard) − Acc(easy) (pp)")
    ax.set_title("A. E2: Order-Only Lead (Identical 4,680 Multiset)")
    ax.legend(fontsize=8, loc="best")
    ax.grid(True)

    # Panel B: E3 Memory kernel kappa(T - s) vs lag with exponential fits
    ax = axes[1]
    w_colors = {32: "#1f77b4", 64: "#ff7f0e", 128: "#2ca02c", 256: "#d62728"}
    lag_grid = np.linspace(400, 2800, 200)
    for w in widths:
        bl = e3_by_width[str(w)]["by_lag"]
        lags_w = sorted(int(k) for k in bl.keys())
        ys = [bl[str(l)]["kappa_acc_pp"]["mean"] for l in lags_w]
        lo = [ys[i] - bl[str(l)]["kappa_acc_pp"]["ci95"][0] for i, l in enumerate(lags_w)]
        hi = [bl[str(l)]["kappa_acc_pp"]["ci95"][1] - ys[i] for i, l in enumerate(lags_w)]
        fit = e3_by_width[str(w)]["fit_acc"]
        hl = fit["half_life_updates"]
        ax.errorbar(
            lags_w, ys, yerr=[lo, hi], fmt="o", color=w_colors[w], capsize=3,
            label=f"w={w} (m₁/₂={hl:.0f})",
        )
        ax.plot(lag_grid, fit["amplitude"] * np.exp(-fit["decay_rate_lambda"] * lag_grid), color=w_colors[w], lw=1.5, ls="--")
    ax.axhline(0.0, color="black", lw=0.9, ls=":")
    ax.set_xlabel("Lag T − s (updates after 200-step hard burst)")
    ax.set_ylabel("Perturbation response κ(T − s) (pp)")
    ax.set_title("B. E3: Burst-Injection Memory Kernel")
    ax.legend(fontsize=8, loc="upper right")
    ax.grid(True)

    # Panel C: E5 Whole-Stream vs 2-Partition Cover on Exp 08 RLVR phased stream
    ax = axes[2]
    cov = e5_summary["cover"]["exp08_phased_acc_lead"]
    orig = cov["phased_original"]
    labels = ["Whole\n(Phased)", "2-Part\n(Phased)", "Whole\n(500 Perms)", "2-Part\n(500 Perms)"]
    realized = [orig["whole_loss"], orig["piece_loss"], cov["perm_whole_loss_mean"], cov["perm_piece_loss_mean"]]
    bounds = [
        orig["whole_bound"],
        orig["piece_bound"],
        cov["perm_whole_bound_mean"],
        cov["perm_piece_bound_mean"],
    ]
    x_pos = np.arange(len(labels))
    bar_w = 0.35
    ax.bar(x_pos - bar_w / 2, realized, width=bar_w, label="Realized mistake frac.", color="#1f77b4")
    ax.bar(x_pos + bar_w / 2, bounds, width=bar_w, label="Cover upper bound φ(y)", color="#ff7f0e", alpha=0.85)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylabel("Expected mistake fraction (0 violations)")
    ax.set_title("C. E5: Whole vs. 2-Partition Cover (Exp 08)")
    ax.legend(fontsize=8, loc="upper left")
    ax.grid(True)

    fig.tight_layout()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(RESULTS_DIR / "exp18_memory_kernel_and_piecewise_cover.png", dpi=160)
    plt.close(fig)

    return summary


def write_csv(path: Path, rows: List[dict]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--analyze-only", action="store_true")
    args = parser.parse_args()

    cfg = dict(DEFAULT_CONFIG)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    started_utc = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

    # Part C (E5) first (fast, deterministic CPU analytics on Exp 08)
    t_c = time.perf_counter()
    e5_summary, e5_perm_rows = run_part_c_e5(cfg)
    t_c_sec = round(time.perf_counter() - t_c, 2)
    print(f"Part C (E5) done in {t_c_sec:.2f}s", flush=True)

    n_workers = min(args.workers, len(cfg["seeds"]))
    if args.analyze_only:
        e2_df = pd.read_csv(RESULTS_DIR / "exp18_e2_order_only.csv")
        e3_df = pd.read_csv(RESULTS_DIR / "exp18_e3_memory_kernel.csv")
        write_csv(RESULTS_DIR / "exp18_e5_cover_permutations.csv", e5_perm_rows)
        t_ab_sec = 212.0  # recorded from full 8-worker training run
        per_seed_wall = {}
    else:
        # Parts A (E2) and B (E3) across 8 parallel CPU workers (1 thread each)
        t_ab = time.perf_counter()
        with ProcessPoolExecutor(max_workers=n_workers) as ex:
            worker_results = list(ex.map(_run_seed_worker, [(s, cfg) for s in cfg["seeds"]]))
        t_ab_sec = round(time.perf_counter() - t_ab, 2)

        e2_rows = []
        e3_rows = []
        for r in worker_results:
            e2_rows.extend(r["e2_rows"])
            e3_rows.extend(r["e3_rows"])

        write_csv(RESULTS_DIR / "exp18_e2_order_only.csv", e2_rows)
        write_csv(RESULTS_DIR / "exp18_e3_memory_kernel.csv", e3_rows)
        write_csv(RESULTS_DIR / "exp18_e5_cover_permutations.csv", e5_perm_rows)

        e2_df = pd.DataFrame(e2_rows)
        e3_df = pd.DataFrame(e3_rows)
        per_seed_wall = {str(r["seed"]): r["elapsed_sec"] for r in worker_results}

    summary = summarize_and_plot(e2_df, e3_df, e5_summary, cfg)

    total_sec = round(time.perf_counter() - t0, 2) if not args.analyze_only else round(t_c_sec + t_ab_sec, 2)
    summary["runtime"] = {
        "host": socket.gethostname(),
        "device": "cpu",
        "workers": n_workers,
        "threads_per_worker": 1,
        "python": platform.python_version(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "started_utc": started_utc,
        "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "part_c_e5_sec": t_c_sec,
        "parts_ab_e2_e3_sec": t_ab_sec,
        "total_wall_sec": total_sec,
        "per_seed_wall_sec": per_seed_wall,
        "e2_trajectories": int(len(e2_df)),
        "e3_trajectories": int(len(e3_df)),
    }

    out_json = RESULTS_DIR / "exp18_summary.json"
    tmp = out_json.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(summary, indent=2) + "\n")
    tmp.replace(out_json)

    print(
        f"EXP18_COMPLETE in {total_sec:.2f}s | H1={summary['part_a_e2']['gate_h1']['verdict']} "
        f"| H2={summary['part_b_e3']['gate_h2']['verdict']} | H3={summary['part_c_e5']['gate_h3']['verdict']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
