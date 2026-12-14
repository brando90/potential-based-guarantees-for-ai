#!/usr/bin/env python3
"""Generate gridded Matplotlib figures for Experiment 04 from logs/replay_summary.json."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

EXP_DIR = Path(__file__).resolve().parent.parent
SUMMARY_PATH = EXP_DIR / "logs" / "replay_summary.json"
FIG_DIR = EXP_DIR / "figures"

POLICY_STYLES = {
    "uniform": {"label": "Uniform", "color": "#6b7280", "marker": "o", "ls": "--"},
    "Exp3.S": {"label": "Exp3.S", "color": "#2563eb", "marker": "s", "ls": "-"},
    "discounted_UCB": {"label": "Discounted UCB", "color": "#d97706", "marker": "^", "ls": "-"},
    "IGW": {"label": "IGW (arm features)", "color": "#059669", "marker": "D", "ls": "-"},
    "oracle_best_arm": {"label": "Oracle best arm", "color": "#dc2626", "marker": "*", "ls": ":"},
}


def main() -> int:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    data = json.loads(SUMMARY_PATH.read_text())
    budgets = data["budgets"]
    primary = data["primary_replay"]
    cover = data["cover_primary"]
    stability = data["split_half_stability"]

    by_pb = {(r["policy"], r["budget"]): r for r in primary}
    cov_pb = {(r["policy"], r["budget"]): r for r in cover}

    # ------------------------------------------------------------------
    # Figure 1: Yield per attempt and Yield ratio vs Uniform
    # ------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.8), dpi=160)

    for pol, st in POLICY_STYLES.items():
        ys = np.array([by_pb[(pol, b)]["yield_per_attempt"] for b in budgets])
        lo = np.array([by_pb[(pol, b)]["yield_ci95_lo"] for b in budgets])
        hi = np.array([by_pb[(pol, b)]["yield_ci95_hi"] for b in budgets])
        ax1.errorbar(
            budgets, ys, yerr=[ys - lo, hi - ys],
            label=st["label"], color=st["color"], marker=st["marker"],
            linestyle=st["ls"], linewidth=2.0, markersize=6, capsize=3,
        )
    ax1.set_title("A. Mixed-Group Yield per Attempt (n = 2,000 replays)")
    ax1.set_xlabel("Attempt Budget (T)")
    ax1.set_ylabel("Mixed Specification Groups / Attempt (higher is better)")
    ax1.set_xticks(budgets)
    ax1.grid(True)
    ax1.legend(loc="upper left", fontsize=8.5)

    for pol in ("Exp3.S", "discounted_UCB", "IGW", "oracle_best_arm"):
        st = POLICY_STYLES[pol]
        rs = np.array([by_pb[(pol, b)]["yield_ratio_vs_uniform"] for b in budgets])
        lo = np.array([by_pb[(pol, b)]["ratio_ci95_lo"] for b in budgets])
        hi = np.array([by_pb[(pol, b)]["ratio_ci95_hi"] for b in budgets])
        ax2.errorbar(
            budgets, rs, yerr=[rs - lo, hi - rs],
            label=st["label"], color=st["color"], marker=st["marker"],
            linestyle=st["ls"], linewidth=2.0, markersize=6, capsize=3,
        )
    ax2.axhline(1.0, color="#6b7280", linestyle="--", linewidth=1.2, label="Uniform baseline (1.0x)")
    ax2.axhline(1.5, color="#111827", linestyle="-.", linewidth=1.4, label="H2 threshold (1.5x)")
    ax2.set_title("B. Yield Ratio vs. Uniform (with 95% Bootstrap CI)")
    ax2.set_xlabel("Attempt Budget (T)")
    ax2.set_ylabel("Yield Ratio (Policy / Uniform, higher is better)")
    ax2.set_xticks(budgets)
    ax2.grid(True)
    ax2.legend(loc="upper left", fontsize=8.5)

    fig.suptitle(
        "Experiment 04: Offline Bandit Replay on Anarres Vero Formal-Verification Receipts (8 arms, seed=20261214)",
        fontsize=11.5, y=1.01,
    )
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig1_bandit_yield_and_regret.png", bbox_inches="tight")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Figure 2: Signal-Repo Budget Share & 50/50 Split-Half Stability
    # ------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.8), dpi=160)

    for pol, st in POLICY_STYLES.items():
        ss = np.array([by_pb[(pol, b)]["signal_repo_budget_share"] for b in budgets])
        lo = np.array([by_pb[(pol, b)]["signal_share_ci95_lo"] for b in budgets])
        hi = np.array([by_pb[(pol, b)]["signal_share_ci95_hi"] for b in budgets])
        ax1.errorbar(
            budgets, ss, yerr=[ss - lo, hi - ss],
            label=st["label"], color=st["color"], marker=st["marker"],
            linestyle=st["ls"], linewidth=2.0, markersize=6, capsize=3,
        )
    ax1.axhline(0.5, color="#6b7280", linestyle=":", linewidth=1.2)
    ax1.set_title("A. Budget Share on 2 Signal-Bearing Repositories")
    ax1.set_xlabel("Attempt Budget (T)")
    ax1.set_ylabel("Fraction of Attempts on Signal Repos (range [0, 1])")
    ax1.set_xticks(budgets)
    ax1.set_ylim(0.4, 1.05)
    ax1.grid(True)
    ax1.legend(loc="lower right", fontsize=8.5)

    crits = ["mixed_count", "mixed_rate", "rho_per_mtok"]
    crit_labels = ["Mixed-Group\nCount (Primary)", "Mixed-Group\nRate", "Token-Norm.\nRho (/Mtok)"]
    x = np.arange(len(crits))
    w = 0.25
    exact_vals = [stability[c]["exact_independent_agreement"] for c in crits]
    mc_vals = [stability[c]["mc_independent_agreement"] for c in crits]
    mc_lo = [mc_vals[i] - stability[c]["mc_independent_ci95"][0] for i, c in enumerate(crits)]
    mc_hi = [stability[c]["mc_independent_ci95"][1] - mc_vals[i] for i, c in enumerate(crits)]
    sync_vals = [stability[c]["synchronized_agreement"] for c in crits]

    ax2.bar(x - w, exact_vals, width=w, label="Exact indep. (n=1,296)", color="#2563eb")
    ax2.bar(x, mc_vals, width=w, yerr=[mc_lo, mc_hi], capsize=3, label="MC indep. (n=2,000, 95% CI)", color="#059669")
    ax2.bar(x + w, sync_vals, width=w, label="Synchronized (n=3)", color="#d97706")
    ax2.axhline(0.80, color="#dc2626", linestyle="--", linewidth=1.6, label="H3 stability gate (0.80)")
    ax2.set_title("B. 50/50 Split-Half Best-Arm Stability (Concentration Fragility)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(crit_labels)
    ax2.set_ylabel("Best-Arm Agreement Rate (range [0, 1])")
    ax2.set_ylim(0.0, 1.05)
    ax2.grid(True)
    ax2.legend(loc="lower right", fontsize=8.0)

    fig.suptitle(
        "Experiment 04: Signal Concentration vs. Split-Half Best-Arm Fragility (4 Development Repos)",
        fontsize=11.5, y=1.01,
    )
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig2_concentration_and_stability.png", bbox_inches="tight")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Figure 3: Cover (1965) Potential-Based Per-Sequence Mistake Bound
    # ------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.8), dpi=160)

    for pol, st in POLICY_STYLES.items():
        losses = [cov_pb[(pol, b)]["mean_cover_expected_loss"] for b in budgets]
        phis = [cov_pb[(pol, b)]["mean_cover_phi_bound"] for b in budgets]
        ax1.plot(
            budgets, losses, label=f"{st['label']}", color=st["color"],
            marker=st["marker"], linestyle=st["ls"], linewidth=2.0, markersize=6,
        )
        # Overlay phi(y) as open circles to show exact equality (0 violations)
        ax1.scatter(budgets, phis, facecolors="none", edgecolors=st["color"], s=65, linewidths=1.2)
    ax1.axhline(0.50, color="#111827", linestyle="-.", linewidth=1.3, label="Vacuity threshold (0.50)")
    ax1.set_title("A. Cover Equalizer E[Loss] = E[phi(y)] (0/40,000 violations)")
    ax1.set_xlabel("Sequence Horizon / Attempt Budget (T)")
    ax1.set_ylabel("Expected Mistake Fraction (lower is better)")
    ax1.set_xticks(budgets)
    ax1.set_ylim(0.0, 0.70)
    ax1.grid(True)
    ax1.legend(loc="lower left", fontsize=8.0)

    for pol, st in POLICY_STYLES.items():
        nv = [100.0 * cov_pb[(pol, b)]["non_vacuous_fraction"] for b in budgets]
        ax2.plot(
            budgets, nv, label=st["label"], color=st["color"],
            marker=st["marker"], linestyle=st["ls"], linewidth=2.0, markersize=6,
        )
    ax2.set_title("B. Fraction of Sequences with Non-Vacuous Bound (phi(y) < 0.50)")
    ax2.set_xlabel("Sequence Horizon / Attempt Budget (T)")
    ax2.set_ylabel("Non-Vacuous Sequences (%)")
    ax2.set_xticks(budgets)
    ax2.set_ylim(-5.0, 108.0)
    ax2.grid(True)
    ax2.legend(loc="lower right", fontsize=8.5)

    fig.suptitle(
        "Experiment 04: Cover (1965) Per-Sequence Potential Mistake Bound on Signal Indicator Sequences",
        fontsize=11.5, y=1.01,
    )
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig3_cover_potential_bound.png", bbox_inches="tight")
    plt.close(fig)

    print("Saved 3 figures to", FIG_DIR)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
