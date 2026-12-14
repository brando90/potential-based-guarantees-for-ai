#!/usr/bin/env python3
"""Generate gridded Matplotlib figures for Experiment 13.

Every data subplot calls ax.grid(True).
Reads logs/summary.json and logs/trajectories.csv; writes figures/*.png.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

EXP_DIR = Path(__file__).resolve().parent.parent
LOGS_DIR = EXP_DIR / "logs"
FIG_DIR = EXP_DIR / "figures"

AUDITOR_STYLES = {
    "det_judge_top_q": {"label": "Det. Judge Top-q (Astra)", "color": "#d62728", "marker": "o", "ls": "-"},
    "uniform_equalizer": {"label": "Uniform Equalizer (WoR)", "color": "#1f77b4", "marker": "s", "ls": "-"},
    "gamma_mixed_exp3": {"label": "gamma-Mixed Exp3 (5 arms)", "color": "#ff7f0e", "marker": "^", "ls": "--"},
    "cover_playout": {"label": "Cover Playout (phi = d_H + C/sqrt(T))", "color": "#2ca02c", "marker": "D", "ls": "-."},
    "ideal_equalizer_reference": {"label": "Ideal Equalizer Ref (s=1, alpha=0)", "color": "#7f7f7f", "marker": "x", "ls": ":"},
}

ADV_TITLES = {
    "oblivious_uniform": "Oblivious Uniform Planter",
    "policy_aware": "Policy-Aware Red-Team Planter",
    "online_adaptive_ewa": "Online Adaptive EWA Planter",
}


def load_summary() -> Dict:
    with (LOGS_DIR / "summary.json").open("r", encoding="utf-8") as f:
        return json.load(f)


def load_trajectories() -> List[Dict]:
    with (LOGS_DIR / "trajectories.csv").open("r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def plot_fig1_miss_rate_by_adversary(summary: Dict) -> None:
    """3x3 grid: rows = B in {1, 3, 10}, cols = 3 adversaries; x = q in {10, 25, 50}, y = episode miss rate."""
    cells = summary["cells"]
    b_vals = summary["config"]["B_values"]
    q_vals = summary["config"]["q_values"]
    advs = summary["config"]["adversaries"]

    fig, axes = plt.subplots(len(b_vals), len(advs), figsize=(14.5, 10.5), sharex=True, sharey=True)

    for r_i, b_val in enumerate(b_vals):
        for c_i, adv in enumerate(advs):
            ax = axes[r_i, c_i]
            sub = {c["q"]: c for c in cells if c["adversary"] == adv and c["B"] == b_val}

            # Exact hypergeometric floor curve
            exact_y = [sub[q]["exact_hypergeom_miss_prob"] for q in q_vals]
            ax.plot(q_vals, exact_y, color="black", lw=2.2, ls="-", label="Exact C(N-B,q)/C(N,q)", zorder=5)

            for aud, st in AUDITOR_STYLES.items():
                means = [sub[q]["auditors"][aud]["miss_rate_mean"] for q in q_vals]
                los = [sub[q]["auditors"][aud]["miss_rate_ci95"][0] for q in q_vals]
                his = [sub[q]["auditors"][aud]["miss_rate_ci95"][1] for q in q_vals]
                yerr = np.array([[m - lo for m, lo in zip(means, los)], [hi - m for m, hi in zip(means, his)]])
                ax.errorbar(
                    q_vals,
                    means,
                    yerr=yerr,
                    color=st["color"],
                    marker=st["marker"],
                    linestyle=st["ls"],
                    lw=1.6,
                    ms=5.5,
                    capsize=3,
                    label=st["label"],
                )

            if adv == "policy_aware":
                ax.axhline(0.90, color="#d62728", ls=":", lw=1.1, alpha=0.75)

            ax.grid(True, alpha=0.35)
            ax.set_ylim(-0.03, 1.05)
            ax.set_xticks(q_vals)
            if r_i == 0:
                ax.set_title(ADV_TITLES[adv], fontsize=11, fontweight="bold")
            if c_i == 0:
                ax.set_ylabel(f"B = {b_val} defects\nEpisode Miss Rate (lower better)", fontsize=9.5)
            if r_i == len(b_vals) - 1:
                ax.set_xlabel("Audit Budget q (out of N=255 specs)", fontsize=9.5)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=9, frameon=True, bbox_to_anchor=(0.5, 0.01))
    fig.suptitle(
        "Exp 13: Per-Episode Miss Rate vs. Exact Minimax C(N-B, q)/C(N, q) (N=255, T=200, R=500, 95% CI)",
        fontsize=12.5,
        fontweight="bold",
        y=0.985,
    )
    fig.tight_layout(rect=[0.0, 0.08, 1.0, 0.96])
    fig.savefig(FIG_DIR / "fig1_miss_rate_by_adversary.png", dpi=180)
    plt.close(fig)


def plot_fig2_cumulative_recall(trajs: List[Dict]) -> None:
    """2x3 grid: rows = (B=3, q=25) and (B=10, q=50), cols = 3 adversaries."""
    configs = [(3, 25), (10, 50)]
    advs = ["oblivious_uniform", "policy_aware", "online_adaptive_ewa"]

    fig, axes = plt.subplots(2, 3, figsize=(14.5, 7.6), sharex=True, sharey=False)
    for r_i, (b_val, q_val) in enumerate(configs):
        for c_i, adv in enumerate(advs):
            ax = axes[r_i, c_i]
            rows = [
                row
                for row in trajs
                if row["adversary"] == adv and int(row["B"]) == b_val and int(row["q"]) == q_val
            ]
            eps = [int(row["episode"]) for row in rows]
            for aud, st in AUDITOR_STYLES.items():
                vals = [float(row[f"{aud}_cum_recall"]) for row in rows]
                ax.plot(eps, vals, color=st["color"], ls=st["ls"], lw=1.8, label=st["label"])

            # Expected uniform recall = q / N
            ax.axhline(q_val / 255.0, color="black", ls=":", lw=1.3, label="Uniform floor q/N")
            ax.grid(True, alpha=0.35)
            if r_i == 0:
                ax.set_title(ADV_TITLES[adv], fontsize=11, fontweight="bold")
            if c_i == 0:
                ax.set_ylabel(f"B={b_val}, q={q_val}\nCumulative Defect Recall", fontsize=9.5)
            if r_i == 1:
                ax.set_xlabel("Episode t (1..200)", fontsize=9.5)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=9, frameon=True, bbox_to_anchor=(0.5, 0.01))
    fig.suptitle(
        "Exp 13: Cumulative Defect Recall Over T=200 Episodes (N=255, Mean Across R=500 Seeded Runs)",
        fontsize=12.5,
        fontweight="bold",
        y=0.985,
    )
    fig.tight_layout(rect=[0.0, 0.09, 1.0, 0.955])
    fig.savefig(FIG_DIR / "fig2_cumulative_recall_trajectories.png", dpi=180)
    plt.close(fig)


def plot_fig3_exp3_regret_and_cover_bound(summary: Dict) -> None:
    """2-panel figure: (left) Exp3 cumulative regret vs theoretical bound; (right) Cover expected mistake vs phi(y)."""
    cells = summary["cells"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.4))

    # Left panel: Exp3 regret across all 27 cells grouped by adversary
    adv_colors = {
        "oblivious_uniform": "#1f77b4",
        "policy_aware": "#d62728",
        "online_adaptive_ewa": "#ff7f0e",
    }
    x_pos = np.arange(len(cells))
    means = [c["exp3_regret"]["mean"] for c in cells]
    los = [c["exp3_regret"]["ci95"][0] for c in cells]
    his = [c["exp3_regret"]["ci95"][1] for c in cells]
    colors = [adv_colors[c["adversary"]] for c in cells]
    yerr = np.array([[m - lo for m, lo in zip(means, los)], [hi - m for m, hi in zip(means, his)]])

    ax1.bar(x_pos, means, color=colors, alpha=0.82, width=0.75)
    ax1.errorbar(x_pos, means, yerr=yerr, fmt="none", ecolor="black", elinewidth=1.0, capsize=2)
    theo = cells[0]["exp3_regret"]["theoretical_bound"]
    ax1.axhline(theo, color="black", ls="--", lw=1.8, label=f"Exp3 Bound 2*sqrt((e-1)TK ln K) = {theo:.1f}")
    ax1.axhline(0.0, color="gray", lw=0.8)
    ax1.grid(True, alpha=0.35)
    ax1.set_xticks([4, 13, 22])
    ax1.set_xticklabels(["Oblivious\n(9 cells)", "Policy-Aware\n(9 cells)", "Adaptive EWA\n(9 cells)"], fontsize=9.5)
    ax1.set_ylabel("Cumulative Regret vs. Best Fixed Arm (episodes)", fontsize=9.5)
    ax1.set_title("gamma-Mixed Exp3 Regret (T=200, K=5, R=500)", fontsize=10.5, fontweight="bold")
    ax1.legend(loc="upper right", fontsize=8.5)

    # Right panel: Cover expected mistake fraction vs phi(y) across sampled trajectories from all 27 cells
    for adv, col in adv_colors.items():
        phis = []
        exps = []
        for c in cells:
            if c["adversary"] != adv:
                continue
            for pt in c["cover_guarantee"]["sample_points"]:
                phis.append(pt["phi"])
                exps.append(pt["expected_mistake_frac"])
        ax2.scatter(phis, exps, s=16, alpha=0.55, color=col, label=ADV_TITLES[adv])

    lim_hi = max(0.60, max(c["cover_guarantee"]["phi_mean"] for c in cells) + 0.08)
    diag = np.linspace(0.0, lim_hi, 100)
    ax2.plot(diag, diag, color="black", ls="--", lw=1.8, label="Cover Bound: E[mistake] = phi(y)")
    ax2.grid(True, alpha=0.35)
    ax2.set_xlim(0.0, lim_hi)
    ax2.set_ylim(0.0, lim_hi)
    ax2.set_xlabel("Potential Bound phi(y) = d_H(y) + C / sqrt(T)", fontsize=9.5)
    ax2.set_ylabel("Cover Expected Mistake Fraction (lower better)", fontsize=9.5)
    n_viol = summary["verdicts"]["H3"]["cover_total_violations"]
    n_tot = summary["verdicts"]["H3"]["cover_total_trajectories"]
    ax2.set_title(f"Cover Playout Guarantee: {n_viol}/{n_tot} Bound Violations", fontsize=10.5, fontweight="bold")
    ax2.legend(loc="upper left", fontsize=8.5)

    fig.suptitle(
        "Exp 13: Bandit Regret (Exp3) and Individual-Sequence Potential Guarantee (Cover 1965)",
        fontsize=12,
        fontweight="bold",
        y=0.985,
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.95])
    fig.savefig(FIG_DIR / "fig3_exp3_regret_and_cover_bound.png", dpi=180)
    plt.close(fig)


def plot_fig4_empirical_cint10(summary: Dict) -> None:
    """Bar chart of empirical CINT10 per-class sensitivities & valid FPR (flag_le_3)."""
    cut3 = summary["empirical_cint10"]["flag_le_3"]
    judges = [
        ("gpt-6-astra", "GPT-6 Astra"),
        ("claude-opus-5-5", "Claude Opus 5.5"),
        ("ensemble_or_astra_opus", "Ensemble OR"),
        ("ensemble_and_astra_opus", "Ensemble AND"),
    ]
    cats = ["BUG", "WEAK", "OVERC", "VAC", "Valid FPR"]
    x = np.arange(len(cats))
    width = 0.19

    fig, ax = plt.subplots(figsize=(10.5, 5.0))
    colors = ["#1f77b4", "#2ca02c", "#ff7f0e", "#9467bd"]
    for idx, (j_key, j_label) in enumerate(judges):
        blk = cut3[j_key]
        vals = [blk["sensitivities"][c] for c in ["BUG", "WEAK", "OVERC", "VAC"]] + [blk["valid_fpr_alpha"]]
        bars = ax.bar(x + (idx - 1.5) * width, vals, width=width, label=j_label, color=colors[idx], alpha=0.88)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2.0, v + 0.015, f"{v:.2f}", ha="center", va="bottom", fontsize=7.5)

    ax.grid(True, axis="y", alpha=0.35)
    ax.set_xticks(x)
    ax.set_xticklabels(["BUG\n(n=34-37)", "WEAK\n(n=55-57)", "OVERC\n(n=36-37)", "VAC\n(n=36-38)", "Valid FPR alpha\n(n=140-148)"])
    ax.set_ylim(0.0, 1.12)
    ax.set_ylabel("Empirical Flag Rate (cutoff score <= 3)", fontsize=10)
    ax.set_title(
        "Empirical CINT10 Per-Class Judge Sensitivities and Valid FPR (Source: empirical_dt_results.json)",
        fontsize=11,
        fontweight="bold",
    )
    ax.legend(loc="upper left", fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig4_empirical_cint10_sensitivities.png", dpi=180)
    plt.close(fig)


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    summary = load_summary()
    trajs = load_trajectories()
    plot_fig1_miss_rate_by_adversary(summary)
    plot_fig2_cumulative_recall(trajs)
    plot_fig3_exp3_regret_and_cover_bound(summary)
    plot_fig4_empirical_cint10(summary)
    print("Generated 4 gridded figures in", FIG_DIR)


if __name__ == "__main__":
    main()
