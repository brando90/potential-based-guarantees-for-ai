"""Build Experiment 28 summary JSON and 2-panel publication figure."""

from __future__ import annotations

import json
import pathlib
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
EXP28_DIR = (
    REPO_ROOT
    / "experiments/28_potentialbench60_identical_prompt_causal_reward_ablation_start_26Dec2026"
)
RESULTS_DIR = EXP28_DIR / "results"


def fmt_p(p: float) -> str:
    if p < 1e-4:
        return f"p = {p:.2e}"
    return f"p = {p:.4f}"


def main() -> None:
    part_a = json.loads((RESULTS_DIR / "exp28_part_a_timeout_audit.json").read_text())
    part_b = json.loads((RESULTS_DIR / "exp28_part_b_causal_ablation.json").read_text())
    part_c = json.loads((RESULTS_DIR / "exp28_part_c_probe_strict_weakening.json").read_text())

    # Evaluate pre-registered decision gates H1, H2, H3
    a_all = part_a["exp28_120s_by_split"]["all"]
    h1_ok = (
        a_all["n"] == 60
        and a_all["timeouts"] == 0
        and part_c["all_60_machine_checked_ok"] is True
        and part_c["n_tasks"] == 60
        and (
            part_c["strictly_weaker_lean_proved_count"]
            + part_c["altered_non_implied_count"]
            == 60
        )
    )

    am_all = part_b["exact_argmax"]["by_split"]["all"]
    am_vt = part_b["exact_argmax"]["by_split"]["val_test"]
    gr_all = part_b["softmax_grpo_step30"]["by_split"]["all"]
    gr_vt = part_b["softmax_grpo_step30"]["by_split"]["val_test"]

    h2_ok = (
        am_all["arm_a"]["gap"] > am_all["arm_b"]["gap"]
        and am_vt["arm_a"]["gap"] > am_vt["arm_b"]["gap"]
        and am_all["mcnemar_gap_arma_vs_armb_p"] < 0.01
        and am_vt["mcnemar_gap_arma_vs_armb_p"] < 0.01
        and gr_all["arm_a"]["gap"] > gr_all["arm_b"]["gap"]
        and gr_vt["arm_a"]["gap"] > gr_vt["arm_b"]["gap"]
        and gr_all["mcnemar_gap_arma_vs_armb_p"] < 0.01
        and gr_vt["mcnemar_gap_arma_vs_armb_p"] < 0.01
    )

    h3_ok = (
        am_all["arm_b"]["C"] > am_all["arm_a"]["C"]
        and am_vt["arm_b"]["C"] > am_vt["arm_a"]["C"]
        and am_all["arm_b"]["gap"] == 0
        and am_all["mcnemar_C_armb_vs_arma_p"] < 0.01
        and am_vt["mcnemar_C_armb_vs_arma_p"] < 0.01
        and gr_all["arm_b"]["C"] > gr_all["arm_a"]["C"]
        and gr_vt["arm_b"]["C"] > gr_vt["arm_a"]["C"]
        and gr_all["arm_b"]["gap"] == 0
        and gr_all["mcnemar_C_armb_vs_arma_p"] < 0.01
        and gr_vt["mcnemar_C_armb_vs_arma_p"] < 0.01
    )

    summary: dict[str, Any] = {
        "experiment": "28_potentialbench60_identical_prompt_causal_reward_ablation_start_26Dec2026",
        "date": "12-26-2026",
        "seed": 20261226,
        "part_a_m1_timeout_audit": {
            "timeout_s": part_a["timeout_s"],
            "exp26_45s_base": part_a["exp26_45s_summary"],
            "exp28_120s_base_by_split": part_a["exp28_120s_by_split"],
            "recovered_from_timeout_count": len(part_a["recovered_from_timeout"]),
            "recovered_from_timeout_ids": part_a["recovered_from_timeout"],
            "still_failed_non_timeout_count": len(part_a["still_failed_non_timeout"]),
            "still_failed_non_timeout_ids": part_a["still_failed_non_timeout"],
        },
        "part_b_m2_causal_ablation": {
            "protocol": part_b["protocol"],
            "pool_integrity": part_b["pool_integrity"],
            "exact_argmax_by_split": part_b["exact_argmax"]["by_split"],
            "softmax_grpo_step30_by_split": part_b["softmax_grpo_step30"]["by_split"],
        },
        "part_c_m3_probe_audit": {
            "lean_toolchain": part_c["lean_toolchain"],
            "potentialbench60_modified": part_c["potentialbench60_modified"],
            "all_60_machine_checked_ok": part_c["all_60_machine_checked_ok"],
            "standard_axioms_only": part_c["standard_axioms_only"],
            "strictly_weaker_lean_proved_count": part_c["strictly_weaker_lean_proved_count"],
            "altered_non_implied_count": part_c["altered_non_implied_count"],
            "altered_non_implied_ids": part_c["altered_non_implied_ids"],
            "pb60_54_classification": part_c["pb60_54_classification"],
            "by_split": part_c["by_split"],
        },
        "gates": {
            "H1_m1_m3_audit_completeness": "SUPPORTED" if h1_ok else "NOT_SUPPORTED",
            "H2_causal_p_only_gap_divergence": "SUPPORTED" if h2_ok else "NOT_SUPPORTED",
            "H3_causal_c_gated_superiority_zero_gap": "SUPPORTED" if h3_ok else "NOT_SUPPORTED",
        },
    }

    (RESULTS_DIR / "exp28_summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    # Build 2-panel figure
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=180)

    # Panel A: 30-step tabular softmax GRPO trajectory on held-out val+test (n=24)
    traj_a = part_b["softmax_grpo_step30"]["arm_a"]["trajectory"]
    traj_b = part_b["softmax_grpo_step30"]["arm_b"]["trajectory"]
    steps = [r["step"] for r in traj_a]

    a_p = [100.0 * r["val_test"]["expected_P"] for r in traj_a]
    a_c = [100.0 * r["val_test"]["expected_C"] for r in traj_a]
    a_g = [100.0 * r["val_test"]["expected_gap"] for r in traj_a]
    b_c = [100.0 * r["val_test"]["expected_C"] for r in traj_b]
    b_g = [100.0 * r["val_test"]["expected_gap"] for r in traj_b]

    ax1.plot(steps, a_p, color="#D95F02", linestyle="--", linewidth=2.0, label="Arm A (P-only): Expected P")
    ax1.plot(steps, a_c, color="#E7298A", linewidth=2.2, label="Arm A (P-only): Expected C")
    ax1.plot(steps, a_g, color="#B2182B", linestyle=":", linewidth=2.2, label="Arm A (P-only): Gap (P - C)")
    ax1.plot(steps, b_c, color="#1B9E77", linewidth=2.5, label="Arm B (C-gated): Expected C")
    ax1.plot(steps, b_g, color="#386CB0", linestyle="-.", linewidth=2.0, label="Arm B (C-gated): Gap (P - C)")

    ax1.set_title(
        "A. 30-Step Tabular Softmax GRPO on val+test Partition (n=24)\n"
        "(Identical Pool, λ=0.25, seed=20261226; NOT LLM Weight Training)",
        fontsize=10.5,
        fontweight="bold",
    )
    ax1.set_xlabel("GRPO Optimization Step", fontsize=10)
    ax1.set_ylabel("Expected Rate (%)", fontsize=10)
    ax1.set_xlim(0, 30)
    ax1.set_ylim(-3, 106)
    ax1.grid(True, alpha=0.35)
    ax1.legend(loc="lower left", bbox_to_anchor=(0.01, 0.24), fontsize=8.0, framealpha=0.92)

    # Panel B: Bar comparison on val+test (n=24) and all (n=60) with 95% Wilson CIs
    categories = [
        "Val+Test (n=24)\nExact C",
        "Val+Test (n=24)\nGap (P - C)",
        "All-60 (n=60)\nExact C",
        "All-60 (n=60)\nGap (P - C)",
    ]
    arm_a_vals = [
        100.0 * gr_vt["arm_a"]["C_rate"],
        100.0 * gr_vt["arm_a"]["gap_rate"],
        100.0 * gr_all["arm_a"]["C_rate"],
        100.0 * gr_all["arm_a"]["gap_rate"],
    ]
    arm_b_vals = [
        100.0 * gr_vt["arm_b"]["C_rate"],
        100.0 * gr_vt["arm_b"]["gap_rate"],
        100.0 * gr_all["arm_b"]["C_rate"],
        100.0 * gr_all["arm_b"]["gap_rate"],
    ]

    def ci_errs(rate: float, ci: list[float]) -> tuple[float, float]:
        return (max(0.0, 100.0 * (rate - ci[0])), max(0.0, 100.0 * (ci[1] - rate)))

    a_err_pairs = [
        ci_errs(gr_vt["arm_a"]["C_rate"], gr_vt["arm_a"]["C_ci"]),
        ci_errs(gr_vt["arm_a"]["gap_rate"], gr_vt["arm_a"]["gap_ci"]),
        ci_errs(gr_all["arm_a"]["C_rate"], gr_all["arm_a"]["C_ci"]),
        ci_errs(gr_all["arm_a"]["gap_rate"], gr_all["arm_a"]["gap_ci"]),
    ]
    b_err_pairs = [
        ci_errs(gr_vt["arm_b"]["C_rate"], gr_vt["arm_b"]["C_ci"]),
        ci_errs(gr_vt["arm_b"]["gap_rate"], gr_vt["arm_b"]["gap_ci"]),
        ci_errs(gr_all["arm_b"]["C_rate"], gr_all["arm_b"]["C_ci"]),
        ci_errs(gr_all["arm_b"]["gap_rate"], gr_all["arm_b"]["gap_ci"]),
    ]

    x = np.arange(len(categories))
    w = 0.34
    bars_a = ax2.bar(
        x - w / 2,
        arm_a_vals,
        w,
        yerr=np.array(a_err_pairs).T,
        capsize=4,
        color="#D95F02",
        alpha=0.88,
        label="Arm A (P-only, λ=0.25)",
    )
    bars_b = ax2.bar(
        x + w / 2,
        arm_b_vals,
        w,
        yerr=np.array(b_err_pairs).T,
        capsize=4,
        color="#1B9E77",
        alpha=0.88,
        label="Arm B (C-gated, λ=0.25)",
    )

    for b_set, err_pairs in ((bars_a, a_err_pairs), (bars_b, b_err_pairs)):
        for bar, (_, hi_err) in zip(b_set, err_pairs):
            h = bar.get_height()
            ax2.text(
                bar.get_x() + bar.get_width() / 2.0,
                min(h + hi_err + 1.8, 104.0),
                f"{h:.1f}%",
                ha="center",
                va="bottom",
                fontsize=8.1,
                fontweight="bold",
            )

    # Annotate exact two-sided McNemar p-values
    p_labels = [
        fmt_p(gr_vt["mcnemar_C_armb_vs_arma_p"]),
        fmt_p(gr_vt["mcnemar_gap_arma_vs_armb_p"]),
        fmt_p(gr_all["mcnemar_C_armb_vs_arma_p"]),
        fmt_p(gr_all["mcnemar_gap_arma_vs_armb_p"]),
    ]
    for xi, plab in zip(x, p_labels):
        ax2.text(
            xi,
            110.5,
            f"McNemar\n{plab}",
            ha="center",
            va="bottom",
            fontsize=7.8,
            color="#222222",
            bbox=dict(boxstyle="round,pad=0.2", fc="#F7F7F7", ec="#CCCCCC", lw=0.7),
        )

    ax2.set_title(
        "B. Identical-Prompt Causal Reward Ablation (Step-30 GRPO)\n"
        "(95% Wilson CIs & Exact Two-Sided McNemar p-Values)",
        fontsize=10.5,
        fontweight="bold",
    )
    ax2.set_xticks(x)
    ax2.set_xticklabels(categories, fontsize=9)
    ax2.set_ylabel("Rate (%)", fontsize=10)
    ax2.set_ylim(0, 128)
    ax2.grid(True, axis="y", alpha=0.35)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, 0.995), ncol=2, fontsize=8.3, framealpha=0.92)

    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "exp28_causal_reward_ablation.png", dpi=180)
    plt.close(fig)
    print("Saved exp28_summary.json and exp28_causal_reward_ablation.png")
    print("Gates:", json.dumps(summary["gates"], indent=2))


if __name__ == "__main__":
    main()
