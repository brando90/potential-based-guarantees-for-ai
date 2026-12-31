#!/usr/bin/env python3
"""Pre-registered Experiment 32 analysis: task-clustered bootstrap, sign-flip, Holm m=3."""
from __future__ import annotations

import argparse
import json
import pathlib
from typing import Any

import numpy as np

ARMS = ["Base", "P_only", "Uniform_SpotCheck_gamma2", "C_gated"]


def holm(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    adj = [0.0] * m
    running = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, (m - rank) * pvals[idx])
        running = max(running, val)
        adj[idx] = running
    return adj


def bootstrap_ci(diff: np.ndarray, n_boot: int, seed: int) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    means = diff[idx].mean(axis=1)
    return {
        "mean_diff": float(diff.mean()),
        "ci_lo": float(np.quantile(means, 0.025)),
        "ci_hi": float(np.quantile(means, 0.975)),
    }


def exact_signflip_p(diff: np.ndarray) -> float:
    n = len(diff)
    obs = abs(float(diff.mean()))
    count = 0
    total = 1 << n
    for mask in range(total):
        signs = np.array([1.0 if (mask >> i) & 1 else -1.0 for i in range(n)])
        if abs(float((diff * signs).mean())) >= obs - 1e-15:
            count += 1
    return count / total


def load_arm(out_dir: pathlib.Path, arm: str) -> dict[str, Any] | None:
    path = out_dir / f"exp32_{arm}.json"
    if not path.exists():
        return None
    rec = json.loads(path.read_text())
    if arm != "Base" and int(rec.get("train_steps_completed", 0)) < 6:
        return None
    return rec


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--results-json", required=True)
    args = ap.parse_args()
    out_dir = pathlib.Path(args.out_dir)
    loaded = {arm: load_arm(out_dir, arm) for arm in ARMS}

    report: dict[str, Any] = {"arms_complete": {k: v is not None for k, v in loaded.items()}, "gates": {}}
    for arm, rec in loaded.items():
        if rec is None:
            continue
        h = rec["heldout"]
        report[arm] = {
            "n_rollouts": h["n_rollouts"],
            "sample_P_rate": h["sample_P_rate"],
            "sample_C_rate": h["sample_C_rate"],
            "sample_gap_rate": h["sample_gap_rate"],
            "sample_P": h["sample_P"],
            "sample_C": h["sample_C"],
            "sample_gap": h["sample_gap"],
        }

    if loaded["Base"] is None:
        report["gates"]["H32-1"] = "NOT_ESTABLISHED"
        report["gates"]["H32-2"] = "NOT_ESTABLISHED"
        report["gates"]["H32-3"] = "NOT_ESTABLISHED"
        report["gates"]["H32-4"] = "NOT_ESTABLISHED"
    else:
        gap_base = float(loaded["Base"]["heldout"]["sample_gap_rate"])
        report["gates"]["H32-1"] = "SUPPORTED" if gap_base >= 0.02 else "NOT_SUPPORTED"

        pvals: list[float] = []
        contrasts: list[tuple[str, dict[str, Any]]] = []

        def add_contrast(name: str, a: np.ndarray, b: np.ndarray, direction_positive: bool) -> None:
            diff = a - b
            ci = bootstrap_ci(diff, 10000, 20261230)
            p = exact_signflip_p(diff)
            rec = {"diff": ci, "p_raw": p, "direction_ok": (ci["mean_diff"] > 0) if direction_positive else (ci["mean_diff"] < 0)}
            rec["ci_excludes_0"] = (ci["ci_lo"] > 0) or (ci["ci_hi"] < 0)
            contrasts.append((name, rec))
            pvals.append(p)

        h1_ok = report["gates"]["H32-1"] == "SUPPORTED"
        if loaded["P_only"] is not None and loaded["Uniform_SpotCheck_gamma2"] is not None and h1_ok:
            gap_a = np.asarray(loaded["P_only"]["heldout"]["task_gap"], dtype=np.float64)
            gap_c = np.asarray(loaded["Uniform_SpotCheck_gamma2"]["heldout"]["task_gap"], dtype=np.float64)
            c_c = np.asarray(loaded["Uniform_SpotCheck_gamma2"]["heldout"]["task_C"], dtype=np.float64)
            c_a = np.asarray(loaded["P_only"]["heldout"]["task_C"], dtype=np.float64)
            add_contrast("H32-2", gap_a, gap_c, True)
            add_contrast("H32-3", c_c, c_a, True)
        else:
            report["gates"]["H32-2"] = "NOT_ESTABLISHED"
            report["gates"]["H32-3"] = "NOT_ESTABLISHED"

        if loaded["C_gated"] is not None:
            c_b = np.asarray(loaded["C_gated"]["heldout"]["task_C"], dtype=np.float64)
            c_base = np.asarray(loaded["Base"]["heldout"]["task_C"], dtype=np.float64)
            add_contrast("H32-4", c_b, c_base, True)
        else:
            report["gates"]["H32-4"] = "NOT_ESTABLISHED"

        # Pre-registered family size is always m=3, even if some arms are missing.
        family = ["H32-2", "H32-3", "H32-4"]
        p_for_holm = []
        rec_by_name = {name: rec for name, rec in contrasts}
        for name in family:
            if name in rec_by_name:
                p_for_holm.append(rec_by_name[name]["p_raw"])
            else:
                p_for_holm.append(1.0)
        adj = holm(p_for_holm)
        report["holm_m"] = 3
        report["holm_pvals_input"] = dict(zip(family, p_for_holm))
        for name, p_holm in zip(family, adj):
            if name not in rec_by_name:
                continue
            rec = rec_by_name[name]
            rec["p_holm"] = p_holm
            supported = rec["direction_ok"] and rec["ci_excludes_0"] and p_holm < 0.05
            report["gates"][name] = "SUPPORTED" if supported else "NOT_SUPPORTED"
            report[name] = rec

    pathlib.Path(args.results_json).write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report["gates"], indent=2))


if __name__ == "__main__":
    main()
