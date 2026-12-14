#!/usr/bin/env python3
"""
Generate gridded PNG figures for Experiment 05 from logs/error_curves.csv and logs/summary.json.
Every data subplot calls ax.grid(True).
"""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


INTERFACE_STYLES = {
    "raw": ("#d62728", "-", "Raw score"),
    "rank_only": ("#ff7f0e", "--", "Rank-only"),
    "rounded_0.01": ("#9467bd", "-.", "Rounded (α=0.01)"),
    "rounded_0.05": ("#8c564b", ":", "Rounded (α=0.05)"),
    "ladder_0.05": ("#1f77b4", "-", "Ladder (η=0.05)"),
    "ladder_0.10": ("#2ca02c", "-", "Ladder (η=0.10)"),
    "ladder_0.20": ("#17becf", "-", "Ladder (η=0.20)"),
    "hard_cap": ("#7f7f7f", "--", "Hard cap (0.10n)"),
}

INTERFACE_ORDER = [
    "raw",
    "rank_only",
    "rounded_0.01",
    "rounded_0.05",
    "ladder_0.05",
    "ladder_0.10",
    "ladder_0.20",
    "hard_cap",
]


def load_curves(csv_path: Path) -> Dict[Tuple[str, int, str, str], Dict[str, np.ndarray]]:
    grouped: Dict[Tuple[str, int, str, str], List[Dict]] = defaultdict(list)
    with csv_path.open("r") as f:
        for row in csv.DictReader(f):
            key = (row["beta"], int(row["n"]), row["analyst"], row["interface"])
            grouped[key].append(row)

    out = {}
    for key, rows in grouped.items():
        rows.sort(key=lambda r: int(r["k"]))
        out[key] = {
            "k": np.array([int(r["k"]) for r in rows]),
            "mean_err": np.array([float(r["mean_err"]) for r in rows]),
            "ci95_lo_err": np.array([float(r["ci95_lo_err"]) for r in rows]),
            "ci95_hi_err": np.array([float(r["ci95_hi_err"]) for r in rows]),
            "mean_gain": np.array([float(r["mean_gain"]) for r in rows]),
            "se_gain": np.array([float(r["se_gain"]) for r in rows]),
        }
    return out


def plot_error_vs_k(
    curves: Dict,
    summary: Dict,
    analyst: str,
    title_prefix: str,
    out_path: Path,
) -> None:
    betas = ["Beta(2,5)", "Beta(2,2)"]
    ns = [107, 214]
    by_cell = {
        (r["beta"], r["n"], r["analyst"], r["interface"]): r
        for r in summary["summary_rows"]
    }

    fig, axes = plt.subplots(2, 2, figsize=(13, 9), sharey=True)
    for row_i, beta in enumerate(betas):
        for col_i, n in enumerate(ns):
            ax = axes[row_i, col_i]
            for iface in INTERFACE_ORDER:
                c = curves[(beta, n, analyst, iface)]
                color, ls, label = INTERFACE_STYLES[iface]
                ax.plot(c["k"], c["mean_err"], color=color, linestyle=ls, linewidth=2.0, label=label)
                ax.fill_between(
                    c["k"],
                    np.clip(c["ci95_lo_err"], 0.0, 1.0),
                    np.clip(c["ci95_hi_err"], 0.0, 1.0),
                    color=color,
                    alpha=0.10,
                )

            ax.axhline(0.10, color="black", linestyle=":", linewidth=1.4, label="Error threshold (0.10)" if (row_i == 0 and col_i == 0) else None)
            ax.axvline(n, color="#444444", linestyle="--", linewidth=1.1, alpha=0.75, label="k = n" if (row_i == 0 and col_i == 0) else None)

            # Annotate Blum & Hardt Thm 3.1 finite-sample bound for eta=0.10 at k=n
            bh_val = by_cell[(beta, n, analyst, "ladder_0.10")]["bh_thm31_finite_at_n"]
            ax.text(
                0.98,
                0.04,
                f"BH Thm 3.1 (η=0.10, k=n): {bh_val:.3f}\n(vacuous vs 0.10)",
                transform=ax.transAxes,
                ha="right",
                va="bottom",
                fontsize=8.5,
                bbox={"boxstyle": "round,pad=0.3", "facecolor": "white", "alpha": 0.85, "edgecolor": "#cccccc"},
            )

            ax.set_title(f"{beta}, holdout n = {n} (200 trials, 95% CI)", fontsize=11)
            ax.set_xlabel("Adaptive queries k")
            if col_i == 0:
                ax.set_ylabel("Leaderboard error max_t |min_{i≤t} R(f_i) − R_t|")
            ax.set_ylim(0.0, 0.48)
            ax.set_xlim(1, 4 * n)
            ax.grid(True, alpha=0.35)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=5, fontsize=9, bbox_to_anchor=(0.5, 0.995))
    fig.suptitle(f"{title_prefix}: Leaderboard Error vs. Adaptive Queries k", fontsize=13, y=1.03)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_breakpoints(summary: Dict, out_path: Path) -> None:
    by_cell = {
        (r["beta"], r["n"], r["analyst"], r["interface"]): r
        for r in summary["summary_rows"]
    }
    betas = ["Beta(2,5)", "Beta(2,2)"]
    ns = [107, 214]
    analysts = [("boosting", "Boosting attack (BH Thm 5.1)"), ("greedy_flip", "Greedy coordinate-flip")]

    fig, axes = plt.subplots(2, 2, figsize=(14, 9), sharey=True)
    x = np.arange(len(INTERFACE_ORDER))
    width = 0.36

    for row_i, (analyst_key, analyst_title) in enumerate(analysts):
        for col_i, beta in enumerate(betas):
            ax = axes[row_i, col_i]
            for j, n in enumerate(ns):
                vals = []
                censored = []
                for iface in INTERFACE_ORDER:
                    r = by_cell[(beta, n, analyst_key, iface)]
                    k_val = r["k_010_mean_curve"]
                    if k_val < 0:
                        vals.append(4.0)
                        censored.append(True)
                    else:
                        vals.append(k_val / n)
                        censored.append(False)

                offset = -width / 2 if j == 0 else width / 2
                bars = ax.bar(
                    x + offset,
                    vals,
                    width=width,
                    label=f"n = {n}",
                    color="#1f77b4" if j == 0 else "#ff7f0e",
                    alpha=0.88,
                )
                for bar, val, is_cens in zip(bars, vals, censored):
                    txt = ">4.0n" if is_cens else f"{val:.2f}n"
                    ax.text(
                        bar.get_x() + bar.get_width() / 2,
                        val + 0.08,
                        txt,
                        ha="center",
                        va="bottom",
                        fontsize=7.5,
                        rotation=90,
                    )

            ax.axhspan(1.0 / 3.0, 3.0, color="#2ca02c", alpha=0.08, label="[n/3, 3n] band" if (row_i == 0 and col_i == 0) else None)
            ax.axhline(1.0, color="black", linestyle="--", linewidth=1.1, label="k = n" if (row_i == 0 and col_i == 0) else None)
            ax.set_xticks(x)
            ax.set_xticklabels([INTERFACE_STYLES[i][2] for i in INTERFACE_ORDER], rotation=30, ha="right", fontsize=8.5)
            ax.set_ylim(0.0, 4.9)
            ax.set_title(f"{analyst_title} — {beta}", fontsize=11)
            if col_i == 0:
                ax.set_ylabel("Break-point k_0.10 / n (capped at >4.0n)")
            ax.grid(True, axis="both", alpha=0.35)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, fontsize=9.5, bbox_to_anchor=(0.5, 0.995))
    fig.suptitle("Break-Point Query Count k_0.10 / n Across Interfaces (200 trials/cell)", fontsize=13, y=1.03)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_true_risk_gain(curves: Dict, out_path: Path) -> None:
    betas = ["Beta(2,5)", "Beta(2,2)"]
    analysts = [("boosting", "Boosting"), ("greedy_flip", "Greedy Flip")]
    n = 107

    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5), sharey=True)
    for row_i, (analyst_key, analyst_label) in enumerate(analysts):
        for col_i, beta in enumerate(betas):
            ax = axes[row_i, col_i]
            for iface in ["raw", "rounded_0.05", "ladder_0.05", "ladder_0.10", "hard_cap"]:
                c = curves[(beta, n, analyst_key, iface)]
                color, ls, label = INTERFACE_STYLES[iface]
                ax.plot(c["k"], c["mean_gain"], color=color, linestyle=ls, linewidth=2.0, label=label)
                ax.fill_between(
                    c["k"],
                    c["mean_gain"] - 1.96 * c["se_gain"],
                    c["mean_gain"] + 1.96 * c["se_gain"],
                    color=color,
                    alpha=0.10,
                )
            ax.axvline(n, color="#444444", linestyle="--", linewidth=1.0, alpha=0.7)
            ax.set_title(f"{analyst_label} — {beta}, n = {n} (true-risk gain, 95% CI)", fontsize=11)
            ax.set_xlabel("Adaptive queries k")
            if col_i == 0:
                ax.set_ylabel("True-risk gain R(f_1) − min_{i≤k} R(f_i)")
            ax.grid(True, alpha=0.35)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=5, fontsize=9.5, bbox_to_anchor=(0.5, 0.995))
    fig.suptitle("Attacker True-Risk Gain vs. Adaptive Queries k (n = 107, 200 trials/cell)", fontsize=13, y=1.03)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    exp_dir = Path(__file__).resolve().parent.parent
    logs_dir = exp_dir / "logs"
    figs_dir = exp_dir / "figures"
    figs_dir.mkdir(parents=True, exist_ok=True)

    curves = load_curves(logs_dir / "error_curves.csv")
    with (logs_dir / "summary.json").open("r") as f:
        summary = json.load(f)

    plot_error_vs_k(
        curves,
        summary,
        "boosting",
        "Boosting Attack (Blum & Hardt Thm 5.1)",
        figs_dir / "error_vs_k_boosting.png",
    )
    plot_error_vs_k(
        curves,
        summary,
        "greedy_flip",
        "Greedy Coordinate-Flipping Analyst",
        figs_dir / "error_vs_k_greedy.png",
    )
    plot_breakpoints(summary, figs_dir / "breakpoints_comparison.png")
    plot_true_risk_gain(curves, figs_dir / "true_risk_gain_vs_k.png")
    print(f"Saved 4 gridded PNG figures in {figs_dir}")


if __name__ == "__main__":
    main()
