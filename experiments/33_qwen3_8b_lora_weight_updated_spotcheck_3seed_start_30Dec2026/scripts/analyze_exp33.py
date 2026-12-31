#!/usr/bin/env python3
"""Experiment 33 analyzer, implementing PREREG.md section 5 exactly.

Unit = held-out task (n = 24); per-task rate pools completed seeds x 4 rollouts.
Exact two-sided paired sign-flip test over all 2^24 assignments; task-cluster percentile
bootstrap (10,000 draws, seed 20261233); Holm-Bonferroni m = 3 over H33-2..H33-4.
"""
from __future__ import annotations

import argparse
import json
import pathlib
from typing import Any

import numpy as np

ARMS = ("Base", "P_only", "Uniform_SpotCheck_gamma2")
SEEDS = (20261230, 20261231, 20261232)
BOOT_SEED = 20261233
N_BOOT = 10_000


def exact_signflip_p(d: np.ndarray) -> float:
    """Two-sided exact sign-flip p-value for mean(d) = 0, enumerating all 2^n sign vectors."""
    d = np.asarray(d, dtype=np.float64)
    n = d.size
    obs = abs(d.sum())
    count = 0
    total = 1 << n
    chunk = 1 << min(n, 20)
    bits = np.arange(n, dtype=np.int64)
    for start in range(0, total, chunk):
        idx = np.arange(start, min(start + chunk, total), dtype=np.int64)
        signs = 1.0 - 2.0 * ((idx[:, None] >> bits) & 1)
        sums = np.abs(signs @ d)
        count += int(np.sum(sums >= obs - 1e-12))
    return count / total


def bootstrap_ci(d: np.ndarray, seed: int = BOOT_SEED, n_boot: int = N_BOOT) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, d.size, size=(n_boot, d.size))
    means = d[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(lo), float(hi)


def holm(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    adj = [0.0] * m
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * pvals[i]))
        adj[i] = running
    return adj


def load(results_dir: pathlib.Path) -> dict[tuple[str, int], dict[str, Any]]:
    out = {}
    for arm in ARMS:
        for s in SEEDS:
            p = results_dir / f"exp33_{arm}_seed{s}.json"
            if p.exists():
                out[(arm, s)] = json.loads(p.read_text())
    return out


def task_rates(runs: list[dict[str, Any]], key: str) -> tuple[list[str], np.ndarray]:
    ids = [t["id"] for t in runs[0]["heldout"]["per_task"]]
    acc = {i: [] for i in ids}
    for r in runs:
        assert [t["id"] for t in r["heldout"]["per_task"]] == ids, "task order differs across seeds"
        for t in r["heldout"]["per_task"]:
            acc[t["id"]].extend(int(s[key]) for s in t["samples"])
    return ids, np.array([np.mean(acc[i]) for i in ids])


def analyze(results_dir: pathlib.Path) -> dict[str, Any]:
    runs = load(results_dir)
    valid = {}
    h0 = {}
    for (arm, s), r in runs.items():
        ok = True
        if arm != "Base":
            ok = r["train_steps_completed"] == 6 and float(r["final_lora_B_norm"]) > 0.0
            h0[f"{arm}_seed{s}"] = {"lora_B_norm": r["final_lora_B_norm"], "steps": r["train_steps_completed"], "valid": ok}
        if ok:
            valid[(arm, s)] = r
    complete_seeds = [s for s in SEEDS if all((a, s) in valid for a in ARMS)]
    out: dict[str, Any] = {"complete_seeds": complete_seeds, "H33_0": h0, "cells_present": sorted(f"{a}_seed{s}" for a, s in runs)}

    pooled = {}
    for arm in ARMS:
        rs = [valid[(arm, s)] for s in SEEDS if (arm, s) in valid]
        n = sum(r["heldout"]["n_rollouts"] for r in rs)
        P = sum(r["heldout"]["sample_P"] for r in rs)
        C = sum(r["heldout"]["sample_C"] for r in rs)
        G = sum(r["heldout"]["sample_gap"] for r in rs)
        T = sum(r["heldout"]["n_timeouts"] for r in rs)
        modes = {}
        for r in rs:
            for t in r["heldout"]["per_task"]:
                for smp in t["samples"]:
                    k = f"z{smp['mode']}"
                    modes.setdefault(k, {"n": 0, "P": 0, "C": 0, "gap": 0})
                    modes[k]["n"] += 1
                    modes[k]["P"] += smp["P"]
                    modes[k]["C"] += smp["C"]
                    modes[k]["gap"] += smp["gap"]
        per_seed = {
            str(r["seed"]): {"n": r["heldout"]["n_rollouts"], "P": r["heldout"]["sample_P"], "C": r["heldout"]["sample_C"], "gap": r["heldout"]["sample_gap"]}
            for r in rs
        }
        pooled[arm] = {"seeds": [r["seed"] for r in rs], "n": n, "P": P, "C": C, "gap": G, "timeouts": T, "modes": modes, "per_seed": per_seed}
    out["pooled_all_valid"] = pooled

    # H33-1 uses pooled Base over all valid Base seeds.
    b = pooled["Base"]
    h1_rate = b["gap"] / b["n"] if b["n"] else float("nan")
    out["H33_1"] = {"base_gap": b["gap"], "n": b["n"], "rate": h1_rate,
                    "verdict": ("SUPPORTED" if b["n"] and h1_rate >= 0.02 else ("NOT_SUPPORTED" if b["n"] else "NOT_ESTABLISHED"))}

    contrasts = [("H33_2", "P_only", "Base", "gap", "Gap_A - Gap_Base"),
                 ("H33_3", "P_only", "Uniform_SpotCheck_gamma2", "gap", "Gap_A - Gap_C"),
                 ("H33_4", "Uniform_SpotCheck_gamma2", "P_only", "C", "C_C - C_A")]
    if out["H33_1"]["verdict"] != "SUPPORTED" or len(complete_seeds) < 2:
        for h, *_ in contrasts:
            out[h] = {"verdict": "NOT_ESTABLISHED", "reason": "H33-1 failed" if out["H33_1"]["verdict"] != "SUPPORTED" else f"only {len(complete_seeds)} complete seeds"}
        return out
    raw = []
    for h, hi, lo, key, label in contrasts:
        ids, r_hi = task_rates([valid[(hi, s)] for s in complete_seeds], key)
        ids_lo, r_lo = task_rates([valid[(lo, s)] for s in complete_seeds], key)
        assert ids == ids_lo, "held-out task order differs between policies; refusing to pair"

        d = r_hi - r_lo
        p = exact_signflip_p(d)
        ci = bootstrap_ci(d)
        raw.append(p)
        out[h] = {"contrast": label, "seeds": complete_seeds, "n_tasks": int(d.size), "mean_diff": float(d.mean()),
                  "ci95": ci, "p_raw": p, "n_zero_diff_tasks": int(np.sum(np.abs(d) < 1e-12)),
                  "hi_rate": float(r_hi.mean()), "lo_rate": float(r_lo.mean())}
    adj = holm(raw)
    for (h, *_), pa in zip(contrasts, adj):
        o = out[h]
        o["p_holm"] = pa
        ok = o["mean_diff"] > 0 and pa < 0.05 and o["ci95"][0] > 0
        o["verdict"] = "SUPPORTED" if ok else "NOT_SUPPORTED"
    seeds_a_gt_c = 0
    for s in complete_seeds:
        ga = valid[("P_only", s)]["heldout"]["sample_gap"]
        gc = valid[("Uniform_SpotCheck_gamma2", s)]["heldout"]["sample_gap"]
        seeds_a_gt_c += int(ga > gc)
    out["descriptive_seeds_gapA_gt_gapC"] = f"{seeds_a_gt_c}/{len(complete_seeds)}"
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", required=True)
    ap.add_argument("--out-json", required=True)
    a = ap.parse_args()
    res = analyze(pathlib.Path(a.results_dir))
    pathlib.Path(a.out_json).write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps({k: v for k, v in res.items() if k != "pooled_all_valid"}, indent=1))
    for arm, v in res["pooled_all_valid"].items():
        print(arm, f"seeds={v['seeds']} P={v['P']}/{v['n']} C={v['C']}/{v['n']} gap={v['gap']}/{v['n']} timeouts={v['timeouts']}")


if __name__ == "__main__":
    main()
