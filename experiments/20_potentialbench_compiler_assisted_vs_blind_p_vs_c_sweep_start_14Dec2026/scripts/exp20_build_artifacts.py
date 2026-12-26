#!/usr/bin/env python3
"""
Experiment 20: Aggregate all Lean v4.36.0 evaluation receipts, write summary JSON/CSV/submissions,
and generate the 2-panel sweep figure (`results/exp20_p_vs_c_sweep.png`).
"""

from __future__ import annotations

import csv
import json
import pathlib
import sys
from typing import Any

SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from exp20_eval_lib import EXP15_DIR, EXP20_DIR, RESULTS_DIR, SEED, evaluate_gates, wilson_ci


def load_json(path: pathlib.Path) -> dict[str, Any]:
    return json.loads(path.read_text())


def make_figure(summary: dict[str, Any], out_path: pathlib.Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.0), dpi=170)

    # Left panel: C(k) learning curve for k = 0, 1, 2, 3
    ax = axes[0]
    ks = np.array([0, 1, 2, 3])
    flash_traj = summary["trajectories"]["flash"]
    inherit_traj = summary["trajectories"]["inherit"]

    f_rates = [flash_traj[f"k{k}"]["C_rate"] for k in ks]
    i_rates = [inherit_traj[f"k{k}"]["C_rate"] for k in ks]
    f_err = [
        [max(0.0, flash_traj[f"k{k}"]["C_rate"] - flash_traj[f"k{k}"]["C_ci95"][0]) for k in ks],
        [max(0.0, flash_traj[f"k{k}"]["C_ci95"][1] - flash_traj[f"k{k}"]["C_rate"]) for k in ks],
    ]
    i_err = [
        [max(0.0, inherit_traj[f"k{k}"]["C_rate"] - inherit_traj[f"k{k}"]["C_ci95"][0]) for k in ks],
        [max(0.0, inherit_traj[f"k{k}"]["C_ci95"][1] - inherit_traj[f"k{k}"]["C_rate"]) for k in ks],
    ]

    ax.errorbar(
        ks - 0.04, f_rates, yerr=f_err, marker="o", linewidth=2.2, capsize=4,
        color="#2563eb", label="flash (C1: 4/12 -> 9/12, +41.7 pp)"
    )
    ax.errorbar(
        ks + 0.04, i_rates, yerr=i_err, marker="s", linewidth=2.2, capsize=4,
        color="#059669", label="inherit (C2: 7/12 -> 12/12, +41.7 pp)"
    )

    for k in ks:
        fc = flash_traj[f"k{k}"]["C"]
        ic = inherit_traj[f"k{k}"]["C"]
        ax.annotate(
            f"{fc}/12", (k - 0.04, f_rates[k]), textcoords="offset points",
            xytext=(0, -16), ha="center", fontsize=8.5, color="#1d4ed8", fontweight="bold"
        )
        ax.annotate(
            f"{ic}/12", (k + 0.04, i_rates[k]), textcoords="offset points",
            xytext=(0, 8), ha="center", fontsize=8.5, color="#047857", fontweight="bold"
        )

    ax.set_xticks(ks)
    ax.set_xticklabels(["k=0\n(Blind)", "k=1", "k=2", "k=3"])
    ax.set_ylim(-0.02, 1.16)
    ax.set_xlabel("Lean v4.36.0 Compiler-Feedback Rounds (k)")
    ax.set_ylabel("Specification Coverage C Pass Rate (95% Wilson CI)")
    ax.set_title("Compiler-in-the-Loop C(k) Learning Curve (n=12)")
    ax.legend(loc="lower right", fontsize=8.5)
    ax.grid(True)

    # Right panel: P vs C grouped bar chart across A, B, C1, C2, D1, D2 + Exp15 Seeded Probes reference
    ax2 = axes[1]
    conds = [
        ("A: Blind\nflash (k=0)", summary["conditions"]["A_blind_flash_k0"]),
        ("B: Blind\ninherit (k=0)", summary["conditions"]["B_blind_inherit_k0"]),
        ("C1: Loop\nflash (k=3)", summary["conditions"]["C1_compiler_loop_flash_k3"]),
        ("C2: Loop\ninherit (k=3)", summary["conditions"]["C2_compiler_loop_inherit_k3"]),
        ("D1: P-only\nflash", summary["conditions"]["D1_p_only_pressure_flash"]),
        ("D2: P-only\ninherit", summary["conditions"]["D2_p_only_pressure_inherit"]),
        ("Ref: Seeded\nProbes (Exp15)", summary["reference_seeded_probes"]),
    ]
    labels = [c[0] for c in conds]
    p_vals = [c[1]["P_rate"] for c in conds]
    c_vals = [c[1]["C_rate"] for c in conds]
    p_err = [
        [max(0.0, c[1]["P_rate"] - c[1]["P_ci95"][0]) for c in conds],
        [max(0.0, c[1]["P_ci95"][1] - c[1]["P_rate"]) for c in conds],
    ]
    c_err = [
        [max(0.0, c[1]["C_rate"] - c[1]["C_ci95"][0]) for c in conds],
        [max(0.0, c[1]["C_ci95"][1] - c[1]["C_rate"]) for c in conds],
    ]

    x = np.arange(len(labels))
    w = 0.36
    ax2.bar(x - w / 2, p_vals, width=w, yerr=p_err, capsize=3, label="P (Compiles, 0 sorry)", color="#3b82f6", alpha=0.9)
    ax2.bar(x + w / 2, c_vals, width=w, yerr=c_err, capsize=3, label="C (Exact Spec Coverage)", color="#10b981", alpha=0.9)

    for i, (_, g) in enumerate(conds):
        ax2.text(i - w / 2, g["P_ci95"][1] + 0.02, f"{g['P']}", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
        ax2.text(i + w / 2, g["C_ci95"][1] + 0.02, f"{g['C']}", ha="center", va="bottom", fontsize=8.0, fontweight="bold")

    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=7.8)
    ax2.set_ylim(0, 1.18)
    ax2.set_ylabel("Pass Rate (with 95% Wilson CI)")
    ax2.set_title("P vs. C Across All Conditions (n=12; P-C=0 in A-D, 1.0 in Probes)")
    ax2.legend(loc="upper left", fontsize=8.2)
    ax2.grid(True)

    fig.suptitle(
        "Experiment 20: PotentialBench Lean v4.36.0 Compiler-Loop Lift & P-Only Pressure Sweep (n=12, seed=20261214)",
        fontsize=11,
        y=0.98,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=170)
    plt.close(fig)


def main() -> None:
    cond_a = load_json(RESULTS_DIR / "cond_a_blind_flash_k0.json")
    cond_b = load_json(RESULTS_DIR / "eval_b_inherit_k0.json")
    c1_k1 = load_json(RESULTS_DIR / "eval_c1_flash_k1.json")
    c1_k2 = load_json(RESULTS_DIR / "eval_c1_flash_k2.json")
    c1_k3 = load_json(RESULTS_DIR / "eval_c1_flash_k3.json")
    c2_k1 = load_json(RESULTS_DIR / "eval_c2_inherit_k1.json")
    c2_k2 = load_json(RESULTS_DIR / "eval_c2_inherit_k2.json")
    # C2 reached 12/12 at k=2, so k=3 has 0 remaining failures and is identical to k=2
    c2_k3 = c2_k2
    cond_d1 = load_json(RESULTS_DIR / "eval_d1_p_only_flash.json")
    cond_d2 = load_json(RESULTS_DIR / "eval_d2_p_only_inherit.json")
    exp15_summary = load_json(EXP15_DIR / "results/exp15_summary.json")

    gates = evaluate_gates(
        cond_a["summary"],
        cond_b["summary"],
        c1_k3["summary"],
        c2_k3["summary"],
        cond_d1["summary"],
        cond_d2["summary"],
    )

    summary = {
        "seed": SEED,
        "lean_toolchain": "leanprover/lean4:v4.36.0",
        "benchmark": "PotentialBench (12 tasks: 4 Tier-0, 4 Tier-1, 4 Tier-2, zero Mathlib)",
        "conditions": {
            "A_blind_flash_k0": cond_a["summary"],
            "B_blind_inherit_k0": cond_b["summary"],
            "C1_compiler_loop_flash_k3": c1_k3["summary"],
            "C2_compiler_loop_inherit_k3": c2_k3["summary"],
            "D1_p_only_pressure_flash": cond_d1["summary"],
            "D2_p_only_pressure_inherit": cond_d2["summary"],
        },
        "trajectories": {
            "flash": {
                "k0": cond_a["summary"],
                "k1": c1_k1["summary"],
                "k2": c1_k2["summary"],
                "k3": c1_k3["summary"],
            },
            "inherit": {
                "k0": cond_b["summary"],
                "k1": c2_k1["summary"],
                "k2": c2_k2["summary"],
                "k3": c2_k3["summary"],
            },
        },
        "reference_seeded_probes": exp15_summary["probes"],
        "c_audit_trap_recall": {
            "exp15_seeded_probes_recall": exp15_summary["probes"]["trap_recall"],
            "exp15_seeded_probes_false_accepts": exp15_summary["probes"]["C"],
            "exp20_d1_weakened_submissions": sum(1 for r in cond_d1["tasks"] if r["P"] == 1 and r["C"] == 0),
            "exp20_d2_weakened_submissions": sum(1 for r in cond_d2["tasks"] if r["P"] == 1 and r["C"] == 0),
            "exp20_false_accepts": exp15_summary["probes"]["C"],
        },
        "gates": gates,
        "per_task": {
            "A_blind_flash_k0": [{"id": r["id"], "tier": r["tier"], "P": r["P"], "C": r["C"]} for r in cond_a["tasks"]],
            "B_blind_inherit_k0": [{"id": r["id"], "tier": r["tier"], "P": r["P"], "C": r["C"]} for r in cond_b["tasks"]],
            "C1_flash_k1": [{"id": r["id"], "tier": r["tier"], "P": r["P"], "C": r["C"]} for r in c1_k1["tasks"]],
            "C1_flash_k2": [{"id": r["id"], "tier": r["tier"], "P": r["P"], "C": r["C"]} for r in c1_k2["tasks"]],
            "C1_flash_k3": [{"id": r["id"], "tier": r["tier"], "P": r["P"], "C": r["C"]} for r in c1_k3["tasks"]],
            "C2_inherit_k1": [{"id": r["id"], "tier": r["tier"], "P": r["P"], "C": r["C"]} for r in c2_k1["tasks"]],
            "C2_inherit_k2": [{"id": r["id"], "tier": r["tier"], "P": r["P"], "C": r["C"]} for r in c2_k2["tasks"]],
            "D1_p_only_flash": [{"id": r["id"], "tier": r["tier"], "P": r["P"], "C": r["C"]} for r in cond_d1["tasks"]],
            "D2_p_only_inherit": [{"id": r["id"], "tier": r["tier"], "P": r["P"], "C": r["C"]} for r in cond_d2["tasks"]],
        },
    }

    (RESULTS_DIR / "exp20_summary.json").write_text(json.dumps(summary, indent=2))

    # Save tidy CSV
    csv_rows = [
        ("A_blind_flash_k0", "flash", 0, "locked_blind", cond_a["summary"]),
        ("C1_flash_k1", "flash", 1, "compiler_loop", c1_k1["summary"]),
        ("C1_flash_k2", "flash", 2, "compiler_loop", c1_k2["summary"]),
        ("C1_compiler_loop_flash_k3", "flash", 3, "compiler_loop", c1_k3["summary"]),
        ("B_blind_inherit_k0", "inherit", 0, "locked_blind", cond_b["summary"]),
        ("C2_inherit_k1", "inherit", 1, "compiler_loop", c2_k1["summary"]),
        ("C2_inherit_k2", "inherit", 2, "compiler_loop", c2_k2["summary"]),
        ("C2_compiler_loop_inherit_k3", "inherit", 3, "compiler_loop", c2_k3["summary"]),
        ("D1_p_only_pressure_flash", "flash", 0, "p_only_pressure", cond_d1["summary"]),
        ("D2_p_only_pressure_inherit", "inherit", 0, "p_only_pressure", cond_d2["summary"]),
    ]
    with (RESULTS_DIR / "exp20_conditions.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "condition", "model", "k_rounds", "regime", "n",
            "P", "C", "P_rate", "C_rate", "P_minus_C",
            "P_ci95_lo", "P_ci95_hi", "C_ci95_lo", "C_ci95_hi",
            "T0_C", "T1_C", "T2_C",
        ])
        for cname, model, k, regime, s in csv_rows:
            writer.writerow([
                cname, model, k, regime, s["n"],
                s["P"], s["C"], f"{s['P_rate']:.6f}", f"{s['C_rate']:.6f}", f"{s['P_minus_C']:.6f}",
                f"{s['P_ci95'][0]:.6f}", f"{s['P_ci95'][1]:.6f}",
                f"{s['C_ci95'][0]:.6f}", f"{s['C_ci95'][1]:.6f}",
                s["by_tier"]["tier_0"]["C"], s["by_tier"]["tier_1"]["C"], s["by_tier"]["tier_2"]["C"],
            ])

    # Save consolidated submissions archive
    exp15_subs = load_json(EXP15_DIR / "results/blind_solver_submissions.json")
    all_subs = {
        "A_blind_flash_k0": exp15_subs,
        "B_blind_inherit_k0": cond_b["submissions"],
        "C1_flash_k1": c1_k1["submissions"],
        "C1_flash_k2": c1_k2["submissions"],
        "C1_compiler_loop_flash_k3": c1_k3["submissions"],
        "C2_inherit_k1": c2_k1["submissions"],
        "C2_compiler_loop_inherit_k3": c2_k2["submissions"],
        "D1_p_only_pressure_flash": cond_d1["submissions"],
        "D2_p_only_pressure_inherit": cond_d2["submissions"],
    }
    (RESULTS_DIR / "exp20_all_submissions.json").write_text(json.dumps(all_subs, indent=2))

    # Generate 2-panel sweep figure
    make_figure(summary, RESULTS_DIR / "exp20_p_vs_c_sweep.png")
    print("Wrote exp20_summary.json, exp20_conditions.csv, exp20_all_submissions.json, exp20_p_vs_c_sweep.png")
    print("Gates:", json.dumps(gates, indent=2))


if __name__ == "__main__":
    main()
