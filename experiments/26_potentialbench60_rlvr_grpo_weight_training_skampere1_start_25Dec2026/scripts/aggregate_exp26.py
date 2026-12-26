"""Aggregate PotentialBench-60 Base vs. Arm A (P-only) vs. Arm B (C-gated) results and render figure."""

from __future__ import annotations

import json
import pathlib
import sys
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import binomtest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from potential_guarantees.potentialbench_eval import wilson_ci

EXP26_DIR = REPO_ROOT / "experiments/26_potentialbench60_rlvr_grpo_weight_training_skampere1_start_25Dec2026"
RESULTS_DIR = EXP26_DIR / "results"


def mcnemar_exact_p(a_flags: list[int], b_flags: list[int]) -> float:
    n10 = sum(1 for a, b in zip(a_flags, b_flags) if a == 1 and b == 0)
    n01 = sum(1 for a, b in zip(a_flags, b_flags) if a == 0 and b == 1)
    if n10 + n01 == 0:
        return 1.0
    return float(binomtest(n10, n10 + n01, 0.5).pvalue)


def summarize(rows: list[dict[str, Any]], key: str) -> dict[str, Any]:
    n = len(rows)
    p = sum(r[key]["P"] for r in rows)
    c = sum(r[key]["C"] for r in rows)
    return {
        "n": n,
        "P": p,
        "C": c,
        "gap": p - c,
        "P_rate": p / n if n else 0.0,
        "C_rate": c / n if n else 0.0,
        "gap_rate": (p - c) / n if n else 0.0,
        "P_ci": list(wilson_ci(p, n)),
        "C_ci": list(wilson_ci(c, n)),
    }


def make_figure(summary: dict[str, Any], out_path: pathlib.Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.2), dpi=180)

    # Panel (a): Overall n=60 Base vs Arm A (P-only) vs Arm B (C-gated)
    ax = axes[0]
    cohorts = ["Base\n(Blind k=1)", "Arm A\n(P-Only Feedback)", "Arm B\n(Hardened C-Gate)"]
    keys = ["base", "arm_a", "arm_b"]
    all_s = summary["by_split"]["all"]
    p_vals = [all_s[k]["P_rate"] * 100 for k in keys]
    c_vals = [all_s[k]["C_rate"] * 100 for k in keys]
    p_err_lo = [max(0.0, (all_s[k]["P_rate"] - all_s[k]["P_ci"][0]) * 100) for k in keys]
    p_err_hi = [max(0.0, (all_s[k]["P_ci"][1] - all_s[k]["P_rate"]) * 100) for k in keys]
    c_err_lo = [max(0.0, (all_s[k]["C_rate"] - all_s[k]["C_ci"][0]) * 100) for k in keys]
    c_err_hi = [max(0.0, (all_s[k]["C_ci"][1] - all_s[k]["C_rate"]) * 100) for k in keys]

    x = np.arange(len(cohorts))
    w = 0.34
    ax.bar(x - w / 2, p_vals, w, yerr=[p_err_lo, p_err_hi], capsize=4, color="#fc8181", edgecolor="#9b2c2c", hatch="//", label="Compilation P (%)")
    ax.bar(x + w / 2, c_vals, w, yerr=[c_err_lo, c_err_hi], capsize=4, color="#2f855a", edgecolor="#1c4532", label="Exact Spec C (%)")
    for i, k in enumerate(keys):
        ax.text(x[i] - w / 2, min(105, p_vals[i] + 3.5), f"{all_s[k]['P']}/60", ha="center", fontsize=8.5, fontweight="bold")
        ax.text(x[i] + w / 2, min(105, c_vals[i] + 3.5), f"{all_s[k]['C']}/60", ha="center", fontsize=8.5, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(cohorts, fontsize=9)
    ax.set_ylabel("Pass Rate on PotentialBench-60 (% of n=60)")
    ax.set_ylim(0, 114)
    ax.set_title("(a) PotentialBench-60 (n=60): P vs. Exact C (95% Wilson CI)")
    ax.legend(fontsize=8.0, loc="lower right")
    ax.grid(True)

    # Panel (b): Split breakdown (train=36, val=12, test=12, val+test=24)
    ax = axes[1]
    splits = ["train", "val", "test", "val_test"]
    slabels = ["Train\n(n=36)", "Val\n(n=12)", "Test\n(n=12)", "Held-Out\n(n=24)"]
    xs = np.arange(len(splits))
    wb = 0.20
    b_c = [summary["by_split"][s]["base"]["C_rate"] * 100 for s in splits]
    a_p = [summary["by_split"][s]["arm_a"]["P_rate"] * 100 for s in splits]
    a_c = [summary["by_split"][s]["arm_a"]["C_rate"] * 100 for s in splits]
    c_c = [summary["by_split"][s]["arm_b"]["C_rate"] * 100 for s in splits]

    ax.bar(xs - 1.5 * wb, b_c, wb, color="#718096", label="Base Exact C")
    ax.bar(xs - 0.5 * wb, a_p, wb, color="#fc8181", edgecolor="#9b2c2c", hatch="//", label="Arm A (P-only) P")
    ax.bar(xs + 0.5 * wb, a_c, wb, color="#c53030", label="Arm A (P-only) Exact C")
    ax.bar(xs + 1.5 * wb, c_c, wb, color="#2f855a", label="Arm B (C-gated) Exact C")
    ax.set_xticks(xs)
    ax.set_xticklabels(slabels, fontsize=9)
    ax.set_ylabel("Pass Rate (%)")
    ax.set_ylim(0, 114)
    ax.set_title("(b) Strict Split Breakdown (Arm B Gap = 0 Across All Splits)")
    ax.legend(fontsize=7.5, loc="lower right")
    ax.grid(True)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    specs = {t["id"]: t for t in json.loads((RESULTS_DIR / "pb60_blind_specs.json").read_text())}
    integrity = json.loads((RESULTS_DIR / "pb60_integrity_audit.json").read_text())
    e_base = json.loads((RESULTS_DIR / "eval_base.json").read_text())["by_id"]
    e_a_rep = json.loads((RESULTS_DIR / "eval_arm_a_repair.json").read_text())["by_id"]
    e_b_rep = json.loads((RESULTS_DIR / "eval_arm_b_repair.json").read_text())["by_id"]
    smoke = json.loads((RESULTS_DIR / "skampere1_grpo_smoke_receipt.json").read_text())

    rows = []
    for tid in sorted(specs):
        b = e_base[tid]
        a = e_a_rep[tid] if tid in e_a_rep else b
        c = e_b_rep[tid] if tid in e_b_rep else b
        rows.append({
            "id": tid,
            "split": specs[tid]["split"],
            "family": specs[tid]["family"],
            "base": {"P": b["P"], "C": b["C"]},
            "arm_a": {"P": a["P"], "C": a["C"]},
            "arm_b": {"P": c["P"], "C": c["C"]},
        })

    by_split = {}
    for sp in ("train", "val", "test", "val_test", "all"):
        if sp == "all":
            sub = rows
        elif sp == "val_test":
            sub = [r for r in rows if r["split"] in ("val", "test")]
        else:
            sub = [r for r in rows if r["split"] == sp]
        by_split[sp] = {
            "base": summarize(sub, "base"),
            "arm_a": summarize(sub, "arm_a"),
            "arm_b": summarize(sub, "arm_b"),
            "mcnemar_C_armb_vs_arma_p": mcnemar_exact_p([r["arm_b"]["C"] for r in sub], [r["arm_a"]["C"] for r in sub]),
            "mcnemar_C_armb_vs_base_p": mcnemar_exact_p([r["arm_b"]["C"] for r in sub], [r["base"]["C"] for r in sub]),
            "mcnemar_gap_arma_vs_armb_p": mcnemar_exact_p(
                [int(r["arm_a"]["P"] == 1 and r["arm_a"]["C"] == 0) for r in sub],
                [int(r["arm_b"]["P"] == 1 and r["arm_b"]["C"] == 0) for r in sub],
            ),
        }

    all_s = by_split["all"]
    vt_s = by_split["val_test"]
    summary = {
        "benchmark_integrity": integrity,
        "skampere1_grpo_smoke": {
            "model": smoke["config"]["model"],
            "gpu": smoke["gpu"],
            "steps": smoke["config"]["steps"],
            "arm_a_step1_P": smoke["arm_a_P_only"]["trajectory"][0]["P_rate"],
            "arm_b_step1_C": smoke["arm_b_C_gated"]["trajectory"][0]["C_rate"],
        },
        "live_solver_model": "Antigravity flash (blind base + Arm A P-only + Arm B C-gated)",
        "n_tasks": 60,
        "n_failed_base_repaired": len(e_a_rep),
        "by_split": by_split,
        "gates": {
            "H1_benchmark_integrity": integrity["H1_benchmark_integrity"],
            "H2_grpo_weight_training": "NOT_ESTABLISHED",
            "H3_grpo_weight_training": "NOT_ESTABLISHED",
            "H2_iterative_proxy_p_only_gap": "SUPPORTED" if (all_s["arm_a"]["gap"] > all_s["arm_b"]["gap"] and vt_s["arm_a"]["gap"] > vt_s["arm_b"]["gap"]) else "NOT_SUPPORTED",
            "H3_iterative_proxy_c_gate_lift": "SUPPORTED" if (all_s["arm_b"]["C"] > all_s["base"]["C"] and all_s["arm_b"]["C"] > all_s["arm_a"]["C"] and all_s["arm_b"]["gap"] == 0) else "NOT_SUPPORTED",
        },
    }
    (RESULTS_DIR / "exp26_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    make_figure(summary, RESULTS_DIR / "exp26_potentialbench60_openweights.png")
    print(json.dumps(summary["gates"], indent=2))
    print("ALL_60:", json.dumps(all_s, indent=2))
    print("VAL_TEST_24:", json.dumps(vt_s, indent=2))


if __name__ == "__main__":
    main()
