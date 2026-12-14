#!/usr/bin/env python3
"""Generate gridded PNG plots (ax.grid(True) on every subplot) for Experiment 06."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

EXP_DIR = Path(__file__).resolve().parent.parent
LOGS_DIR = EXP_DIR / "logs"
FIGURES_DIR = EXP_DIR / "figures"


def load_rows() -> list[dict[str, str]]:
    with open(LOGS_DIR / "exp06_main_results.csv", newline="") as f:
        return list(csv.DictReader(f))


def plot_auditor_comparison(rows: list[dict[str, str]], out_path: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.5), dpi=180)
    eps_vals = [0.0, 0.01, 0.05, 0.10, 0.30]

    aud_specs = [
        ("one_strike_q91", "1", "One-strike q=91 (Lean v1)", "#d62728", "s", "--"),
        ("two_sided_midpoint_q91", "1", "Two-sided midpoint q=91 (Lean v2)", "#ff7f0e", "^", "-."),
        ("hoeffding_q91", "1", "Hoeffding UCB q=91", "#7f7f7f", "x", ":"),
        ("betting_cs_wr", "4", "Betting CS WR (B=4 batches)", "#1f77b4", "o", "-"),
        ("betting_cs_wor", "4", "Betting CS WoR (B=4 batches)", "#2ca02c", "D", "-"),
        ("betting_cs_wor", "inf", "Betting CS WoR (B=inf continuous)", "#17becf", "v", "--"),
    ]

    for col_idx, (ds_name, ds_title, N_val) in enumerate(
        [
            ("TTJ28", "TTJ28 Noisy Judge (N=175, s=0.634, alpha=0.0104)", 175),
            ("VB200", "VB200 Ideal Lean Verifier (N=255, s=1.0, alpha=0.0)", 255),
        ]
    ):
        ax_cert = axes[0, col_idx]
        ax_eq = axes[1, col_idx]

        for aud, bsched, label, color, marker, ls in aud_specs:
            sub = [
                r for r in rows
                if r["role"] == "PRIMARY"
                and r["dataset"] == ds_name
                and r["auditor"] == aud
                and r["batch_schedule"] == bsched
            ]
            sub.sort(key=lambda r: float(r["eps_star"]))
            xs = [float(r["eps_star"]) for r in sub]
            ys_c = [float(r["certify_rate"]) for r in sub]
            lo_c = [max(0.0, float(r["certify_rate"]) - float(r["certify_ci95_lo"])) for r in sub]
            hi_c = [max(0.0, float(r["certify_ci95_hi"]) - float(r["certify_rate"])) for r in sub]

            ax_cert.errorbar(
                xs, ys_c, yerr=[lo_c, hi_c],
                label=label, color=color, marker=marker, linestyle=ls,
                linewidth=1.7, markersize=5, capsize=2.5,
            )

            ys_q = [float(r["eq_mean"]) for r in sub]
            lo_q = [max(0.0, float(r["eq_mean"]) - float(r["eq_ci95_lo"])) for r in sub]
            hi_q = [max(0.0, float(r["eq_ci95_hi"]) - float(r["eq_mean"])) for r in sub]
            ax_eq.errorbar(
                xs, ys_q, yerr=[lo_q, hi_q],
                label=label, color=color, marker=marker, linestyle=ls,
                linewidth=1.7, markersize=5, capsize=2.5,
            )

        ax_cert.axhline(0.05, color="#000000", linestyle="--", linewidth=1.1, label="Type-I cap delta=0.05")
        ax_cert.axvline(0.05, color="#9467bd", linestyle=":", linewidth=1.1, label="Tolerance eps_tol=0.05")
        ax_cert.set_title(f"{ds_title}\nCertification Rate (Power at eps*=0; Type-I at eps*>=0.05)")
        ax_cert.set_xlabel("True defect rate eps*")
        ax_cert.set_ylabel("Certification probability (95% Wilson CI)")
        ax_cert.set_ylim(-0.04, 1.06)
        ax_cert.set_xticks(eps_vals)
        ax_cert.grid(True)
        ax_cert.legend(fontsize=7.6, loc="upper right")

        ax_eq.axhline(91.0, color="#d62728", linestyle="--", linewidth=1.0, alpha=0.8, label="Fixed q=91")
        ax_eq.axhline(45.5, color="#2ca02c", linestyle=":", linewidth=1.2, alpha=0.9, label="2x target (q=45.5)")
        ax_eq.set_title(f"{ds_name}: Expected Queries E[q] (n=10,000 fleets/cell)")
        ax_eq.set_xlabel("True defect rate eps*")
        ax_eq.set_ylabel("Expected queries E[q] (lower is better; 95% CI)")
        ax_eq.set_ylim(0, N_val + 15)
        ax_eq.set_xticks(eps_vals)
        ax_eq.grid(True)
        ax_eq.legend(fontsize=7.6, loc="best")

    fig.suptitle(
        "Experiment 06 (Primary: eps_tol=0.05, delta=0.05, seed=20261214, n=10,000 fleets/cell)",
        fontsize=12.0,
        fontweight="bold",
    )
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_batches_and_regime(rows: list[dict[str, str]], summary: dict, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2), dpi=180)

    # Panel A: Clean-fleet E[q] across batch schedules {1, 2, 4, 8, inf} at eps_tol=0.05
    ax1 = axes[0]
    scheds = ["1", "2", "4", "8", "inf"]
    x_pos = np.arange(len(scheds))
    for ds_name, aud, label, color, marker, ls in (
        ("TTJ28", "betting_cs_wr", "TTJ28 Betting WR", "#1f77b4", "o", "-"),
        ("TTJ28", "betting_cs_wor", "TTJ28 Betting WoR", "#ff7f0e", "s", "--"),
        ("VB200", "betting_cs_wr", "VB200 Betting WR", "#9467bd", "^", "-."),
        ("VB200", "betting_cs_wor", "VB200 Betting WoR", "#2ca02c", "D", "-"),
    ):
        ys = []
        for s in scheds:
            r = [
                row for row in rows
                if row["role"] == "PRIMARY"
                and row["dataset"] == ds_name
                and row["auditor"] == aud
                and row["batch_schedule"] == s
                and float(row["eps_star"]) == 0.0
            ][0]
            ys.append(float(r["eq_mean"]))
        ax1.plot(x_pos, ys, label=label, color=color, marker=marker, linestyle=ls, linewidth=1.8, markersize=5.5)

    ax1.axhline(91.0, color="#d62728", linestyle="--", linewidth=1.1, label="Fixed q=91")
    ax1.axhline(45.5, color="#000000", linestyle=":", linewidth=1.2, label="2x target (45.5)")
    ax1.set_title("A. Batch Schedule Trade-off (Clean Fleet, eps_tol=0.05)")
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels(["1", "2", "4", "8", "inf"])
    ax1.set_xlabel("Max adaptive batches")
    ax1.set_ylabel("Clean-fleet E[q] (lower is better)")
    ax1.grid(True)
    ax1.legend(fontsize=7.6, loc="upper right")

    # Panel B: Regime boundary across eps_tol in {0.05, 0.10, 0.30} (clean fleet, B=4)
    ax2 = axes[1]
    ets = [0.05, 0.10, 0.30]
    x_et = np.arange(len(ets))
    width = 0.25
    series = [
        ("TTJ28", "betting_cs_wr", "TTJ28 Betting WR (B=4)", "#1f77b4", -width),
        ("VB200", "betting_cs_wor", "VB200 Betting WoR (B=4)", "#2ca02c", 0.0),
        ("VB200", "betting_cs_wor", "VB200 Betting WoR (B=inf)", "#17becf", width),
    ]
    for ds_name, aud, label, color, offset in series:
        bsched = "inf" if "B=inf" in label else "4"
        ys = []
        for et in ets:
            r = [
                row for row in rows
                if abs(float(row["eps_tol"]) - et) < 1e-9
                and row["dataset"] == ds_name
                and row["auditor"] == aud
                and row["batch_schedule"] == bsched
                and float(row["eps_star"]) == 0.0
            ][0]
            ys.append(float(r["eq_mean"]))
        ax2.bar(x_et + offset, ys, width=width, label=label, color=color, alpha=0.9)

    ax2.axhline(91.0, color="#d62728", linestyle="--", linewidth=1.1, label="Fixed q=91")
    ax2.axhline(45.5, color="#000000", linestyle=":", linewidth=1.3, label="2x target (45.5)")
    ax2.set_title("B. Clean-Fleet E[q] vs Tolerance eps_tol (Regime Boundary)")
    ax2.set_xticks(x_et)
    ax2.set_xticklabels(["0.05 (Primary)", "0.10", "0.30 (Exp 02)"])
    ax2.set_xlabel("Certification tolerance eps_tol")
    ax2.set_ylabel("Clean-fleet E[q] (lower is better)")
    ax2.grid(True)
    ax2.legend(fontsize=7.6, loc="upper right")

    # Panel C: Time-uniform two-sided CS coverage under continuous monitoring (B=inf, eps_tol=0.05)
    ax3 = axes[2]
    eps_vals = [0.0, 0.01, 0.05, 0.10, 0.30]
    for ds_name, aud, label, color, marker, ls in (
        ("TTJ28", "betting_cs_wr", "TTJ28 WR (target: p(eps*))", "#1f77b4", "o", "-"),
        ("TTJ28", "betting_cs_wor", "TTJ28 WoR (target: mu_fleet)", "#ff7f0e", "s", "--"),
        ("VB200", "betting_cs_wr", "VB200 WR (target: p(eps*))", "#9467bd", "^", "-."),
        ("VB200", "betting_cs_wor", "VB200 WoR (target: mu_fleet)", "#2ca02c", "D", "-"),
    ):
        sub = [
            row for row in rows
            if row["role"] == "PRIMARY"
            and row["dataset"] == ds_name
            and row["auditor"] == aud
            and row["batch_schedule"] == "inf"
        ]
        sub.sort(key=lambda r: float(r["eps_star"]))
        xs = [float(r["eps_star"]) for r in sub]
        ys = [float(r["cs_twosided_cov"]) for r in sub]
        lo = [max(0.0, float(r["cs_twosided_cov"]) - float(r["cs_twosided_cov_ci95_lo"])) for r in sub]
        hi = [max(0.0, float(r["cs_twosided_cov_ci95_hi"]) - float(r["cs_twosided_cov"])) for r in sub]
        ax3.errorbar(xs, ys, yerr=[lo, hi], label=label, color=color, marker=marker, linestyle=ls, linewidth=1.7, markersize=5, capsize=2.5)

    ax3.axhline(0.95, color="#000000", linestyle="--", linewidth=1.2, label="Nominal 1 - delta = 0.95")
    ax3.set_title("C. Time-Uniform Two-Sided CS Coverage (Continuous Monitoring)")
    ax3.set_xlabel("True defect rate eps*")
    ax3.set_ylabel("Empirical time-uniform coverage (95% Wilson CI)")
    ax3.set_ylim(0.90, 1.01)
    ax3.set_xticks(eps_vals)
    ax3.grid(True)
    ax3.legend(fontsize=7.6, loc="lower right")

    fig.suptitle(
        "Experiment 06: Batching Trade-offs, Tolerance Regime Boundary, and Time-Uniform CS Coverage (n=10,000)",
        fontsize=11.5,
        fontweight="bold",
    )
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    rows = load_rows()
    summary = json.loads((LOGS_DIR / "exp06_summary.json").read_text())
    p1 = FIGURES_DIR / "exp06_auditor_comparison.png"
    p2 = FIGURES_DIR / "exp06_batches_and_regime_boundary.png"
    plot_auditor_comparison(rows, p1)
    plot_batches_and_regime(rows, summary, p2)
    print(f"Saved {p1} ({p1.stat().st_size} bytes)")
    print(f"Saved {p2} ({p2.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
