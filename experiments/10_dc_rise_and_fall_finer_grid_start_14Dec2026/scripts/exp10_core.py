"""Core Exp 10 implementation replicating Exp 06 compositional carry-marginal-matched 3-digit addition."""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

EXP_ROOT = Path(__file__).resolve().parent.parent

DEFAULT_CONFIG = {
    "digits": 3,
    "split_seed": 20261026,
    "seeds": [10101, 10202, 10303, 10404, 10505, 10606, 10707, 10808],
    "widths": [32, 64, 128, 256, 384],
    "mixtures": [0.1, 0.2, 0.5, 0.8, 0.9],
    "minimum_pairs_per_answer_cell": 28,
    "train_per_answer": 40,
    "test_per_answer_cell": 4,
    "calibration_per_answer_cell": 2,
    "probe_per_answer_cell": 2,
    "warmup_steps": 500,
    "max_steps": 6000,
    "eval_every": 100,
    "batch_size": 256,
    "learning_rate": 0.001,
    "weight_decay": 0.0001,
    "bootstrap_draws": 20000,
    "bootstrap_seed": 20261214,
}


def digits_of(values: np.ndarray, width: int) -> np.ndarray:
    return (np.asarray(values)[:, None] // (10 ** np.arange(width))) % 10


def column_addition(a: int, b: int, digits: int = 3) -> int:
    carry = 0
    answer = 0
    for place in range(digits):
        column = a // 10**place % 10 + b // 10**place % 10 + carry
        answer += (column % 10) * 10**place
        carry = column // 10
    return answer + carry * 10**digits


def carry_cells(a: np.ndarray, b: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    da, db = digits_of(a, 3), digits_of(b, 3)
    c0 = (da[:, 0] + db[:, 0]) >= 10
    c1 = (da[:, 1] + db[:, 1] + c0) >= 10
    c2 = (da[:, 2] + db[:, 2] + c1) >= 10
    # cell_id: 0=(0,0), 1=(1,0), 2=(0,1), 3=(1,1), -1=invalid
    cell = np.full(len(a), -1, dtype=int)
    valid = ((a + b) < 1000) & (~c2)
    cell[valid & (~c0) & (~c1)] = 0
    cell[valid & c0 & (~c1)] = 1
    cell[valid & (~c0) & c1] = 2
    cell[valid & c0 & c1] = 3
    # stratum: 1 = isolated single carry (cells 1,2); 2 = paired zero/double carry (cells 0,3)
    stratum = np.where(np.isin(cell, [1, 2]), 1, np.where(np.isin(cell, [0, 3]), 2, -1))
    return cell, stratum, c0, c1, c2


def build_dataset(cfg: dict):
    a, b = np.triu_indices(1000)
    cell, stratum, c0, c1, c2 = carry_cells(a, b)
    y = a + b
    counts = np.stack([np.bincount(y[cell == cid], minlength=1000) for cid in range(4)], axis=1)
    answers = np.flatnonzero(counts.min(axis=1) >= cfg["minimum_pairs_per_answer_cell"])
    rng = np.random.default_rng(cfg["split_seed"])
    splits = {name: [] for name in ("test", "calibration", "probe")}
    pools: Dict[Tuple[int, int], np.ndarray] = {}
    for answer in answers:
        for cid in range(4):
            population = np.flatnonzero((y == answer) & (cell == cid))
            ids = rng.permutation(population)
            off = 0
            for name in splits:
                n = cfg[name + "_per_answer_cell"]
                splits[name].extend(ids[off : off + n])
                off += n
            chosen = ids[:off]
            pools[int(answer), cid] = rng.permutation(np.setdiff1d(population, chosen))
    return (
        a,
        b,
        cell,
        stratum,
        answers,
        pools,
        {n: np.asarray(v) for n, v in splits.items()},
    )


def training_ids(cfg: dict, pools: Dict[Tuple[int, int], np.ndarray], seed: int, q: float) -> np.ndarray:
    rng = np.random.default_rng(seed)
    chosen = []
    half = cfg["train_per_answer"] // 2  # 20 pairs per cell at 100%
    for (_answer, cid), ids in sorted(pools.items()):
        perm = rng.permutation(ids)
        n = round(half * (q if cid in (0, 3) else 1 - q))
        chosen.extend(perm[:n])
    chosen_arr = np.asarray(chosen)
    return np.random.default_rng(seed + 1000).permutation(chosen_arr)


def verify_splits_and_marginals(cfg: dict) -> dict:
    a, b, cell, stratum, answers, pools, splits = build_dataset(cfg)
    _, _, c0, c1, c2 = carry_cells(a, b)
    assert len(answers) == 180 and np.all(a <= b)
    sets = [set(v) for v in splits.values()] + [set(np.concatenate(list(pools.values())))]
    assert sum(map(len, sets)) == len(set.union(*sets))
    for name, ids in splits.items():
        assert len(ids) == 4 * len(answers) * cfg[name + "_per_answer_cell"]
        for cid in range(4):
            vals, cnt = np.unique((a + b)[ids[cell[ids] == cid]], return_counts=True)
            assert np.array_equal(vals, answers) and np.all(cnt == cfg[name + "_per_answer_cell"])
    for seed in cfg["seeds"]:
        for q in cfg["mixtures"]:
            ids = training_ids(cfg, pools, seed, q)
            assert len(set(ids)) == len(ids) == 7200
            assert not set(ids) & set.union(*sets[:3])
            vals, cnt = np.unique((a + b)[ids], return_counts=True)
            assert np.array_equal(vals, answers) and np.all(cnt == 40)
            assert int(c0[ids].sum()) == 3600
            assert int(c1[ids].sum()) == 3600
            assert int(c2[ids].sum()) == 0
    return {
        "eligible_answers": int(len(answers)),
        "train_size": 7200,
        "test_size": int(len(splits["test"])),
        "calibration_size": int(len(splits["calibration"])),
        "probe_size": int(len(splits["probe"])),
        "split_overlap": 0,
        "exact_answer_matching": True,
        "ones_carry_rate": 0.5,
        "tens_carry_rate": 0.5,
        "hundreds_carry_rate": 0.0,
    }


def build_model(width: int) -> nn.Module:
    return nn.Sequential(
        nn.Linear(6 * 10, width),
        nn.ReLU(),
        nn.Linear(width, width),
        nn.ReLU(),
        nn.Linear(width, 4 * 10),
    )


def build_tensors(a: np.ndarray, b: np.ndarray) -> Tuple[torch.Tensor, torch.Tensor]:
    xd = np.concatenate([digits_of(a, 3), digits_of(b, 3)], axis=1)
    x = F.one_hot(torch.from_numpy(xd).long(), 10).float().reshape(-1, 60)
    y = torch.from_numpy(digits_of(a + b, 4)).long()
    return x, y


@torch.no_grad()
def evaluate_cells(
    net: nn.Module,
    x_test: torch.Tensor,
    y_test: torch.Tensor,
    cell_masks: List[torch.Tensor],
) -> List[Tuple[int, float, int]]:
    """Return list of (correct_count, mean_bits, n) for cell_id 0..3."""
    logits = net(x_test).reshape(-1, 4, 10)
    pred_digits = logits.argmax(dim=-1)
    correct_vec = (pred_digits == y_test).all(dim=-1)
    bits_vec = (
        F.cross_entropy(logits.reshape(-1, 10), y_test.reshape(-1), reduction="none")
        .reshape(-1, 4)
        .sum(dim=1)
        / math.log(2.0)
    )
    out = []
    for mask in cell_masks:
        c_cnt = int(correct_vec[mask].sum().item())
        m_bits = float(bits_vec[mask].mean().item())
        n_items = int(mask.sum().item())
        out.append((c_cnt, m_bits, n_items))
    return out


def advance(
    net: nn.Module,
    tx: torch.Tensor,
    ty: torch.Tensor,
    cfg: dict,
    generator: torch.Generator,
    steps: int,
    on_step=None,
) -> None:
    opt = torch.optim.AdamW(
        net.parameters(),
        lr=cfg["learning_rate"],
        weight_decay=cfg["weight_decay"],
    )
    n_train = len(tx)
    batch_size = cfg["batch_size"]
    device = tx.device
    for step in range(1, steps + 1):
        batch = torch.randint(n_train, (batch_size,), generator=generator)
        if device.type != "cpu":
            batch = batch.to(device)
        loss = F.cross_entropy(net(tx[batch]).reshape(-1, 10), ty[batch].reshape(-1))
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Nonfinite training loss at step {step}")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if on_step is not None:
            on_step(step)


def write_csv(path: Path, rows: List[dict]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def save_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n")
    tmp.replace(path)
