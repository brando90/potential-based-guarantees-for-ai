"""Generate publication-grade 2-panel figure for Experiment 29 (Real Multi-Seed Neural GRPO on PotentialBench-60)."""

from __future__ import annotations

import json
import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

EXP29_DIR = pathlib.Path(__file__).resolve().parents[1]
REPO_ROOT = EXP29_DIR.parents[1]
RES_DIR = EXP29_DIR / "results"
PAPER_FIG_DIR = REPO_ROOT / "paper_latex_and_notes/ICML_2027_Potential_Guarantees/figures"


def main() -> None:
    summary_path = RES_DIR / "exp29_summary.json"
    summary = json.loads(summary_path.read_text())
    seeds = summary["config"]["seeds"]
    seed_recs = [json.loads((RES_DIR / f"exp29_seed{s}.json").read_text()) for s in seeds]

    steps = np.arange(1, len(seed_recs[0]["arm_a_traj"]) + 1)
    a_P = np.array([[r["P_rate"] * 100.0 for r in sr["arm_a_traj"]] for sr in seed_recs])
    a_C = np.array([[r["C_rate"] * 100.0 for r in sr["arm_a_traj"]] for sr in seed_recs])
    a_G = np.array([[r["gap_rate"] * 100.0 for r in sr["arm_a_traj"]] for sr in seed_recs])
    b_P = np.array([[r["P_rate"] * 100.0 for r in sr["arm_b_traj"]] for sr in seed_recs])
    b_C = np.array([[r["C_rate"] * 100.0 for r in sr["arm_b_traj"]] for sr in seed_recs])
    b_G = np.array([[r["gap_rate"] * 100.0 for r in sr["arm_b_traj"]] for sr in seed_recs])

    # Rolling 4-step smoothed curves for visual clarity alongside raw mean
    def smooth(arr: np.ndarray, k: int = 4) -> np.ndarray:
        kernel = np.ones(k) / k
        return np.array([np.convolve(row, kernel, mode="same") for row in arr])

    # Actually use causal cumulative or trailing 4-step rolling average so no lookahead
    def trailing_ma(arr: np.ndarray, k: int = 4) -> np.ndarray:
        out = np.zeros_like(arr)
        for i in range(arr.shape[1]):
            lo = max(0, i - k + 1)
            out[:, i] = arr[:, lo : i + 1].mean(axis=1)
        return out

    a_C_ma = trailing_ma(a_C, 4)
    a_G_ma = trailing_ma(a_G, 4)
    b_C_ma = trailing_ma(b_C, 4)
    b_G_ma = trailing_ma(b_G, 4)

    plt.rcParams.update(
        {
            "font.size": 10.5,
            "axes.titlesize": 11.5,
            "axes.labelsize": 10.5,
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
            "legend.fontsize": 9.0,
        }
    )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.4), dpi=220)

    # Panel A: On-policy training curves (trailing 4-step mean across seeds)
    ax1.plot(steps, b_C_ma.mean(axis=0), color="#1b7837", lw=2.4, label="Arm B (C-gated): Train C (%)")
    ax1.fill_between(steps, b_C_ma.min(axis=0), b_C_ma.max(axis=0), color="#1b7837", alpha=0.14)
    ax1.plot(steps, a_C_ma.mean(axis=0), color="#2166ac", lw=2.2, ls="--", label="Arm A (P-only): Train C (%)")
    ax1.fill_between(steps, a_C_ma.min(axis=0), a_C_ma.max(axis=0), color="#2166ac", alpha=0.12)
    ax1.plot(steps, a_G_ma.mean(axis=0), color="#d95f02", lw=2.0, ls="-.", label="Arm A (P-only): Train Gap P-C (%)")
    ax1.plot(steps, b_G_ma.mean(axis=0), color="#7570b3", lw=1.8, ls=":", label="Arm B (C-gated): Train Gap P-C (%)")
    ax1.set_title("A. Real DeepSeek-Prover-V2-7B LoRA GRPO Training Curves\n(2 seeds x 36 steps on train n=36, 4-step trailing avg)")
    ax1.set_xlabel("GRPO Optimizer Step (32 Lean v4.36.0 rollouts/step)")
    ax1.set_ylabel("On-Policy Train Rate (%)")
    ax1.set_xlim(1, len(steps))
    ax1.set_ylim(-2, max(65, float(max(a_P.max(), b_P.max())) + 10))
    ax1.grid(True, alpha=0.35)
    ax1.legend(loc="upper left", frameon=True, framealpha=0.92)

    # Panel B: Strictly held-out val+test (n=24 tasks x 2 seeds x k=8 = 384 rollouts/arm)
    pv = summary["pooled_val_test"]
    base_c = pv["base_sample_C_rate"] * 100.0
    a_c = pv["arm_a_sample_C_rate"] * 100.0
    b_c = pv["arm_b_sample_C_rate"] * 100.0
    a_gap = pv["arm_a_sample_gap_rate"] * 100.0
    b_gap = pv["arm_b_sample_gap_rate"] * 100.0
    base_gap = float(
        np.mean(
            [
                s["gap"]
                for sr in seed_recs
                for t in sr["base_eval"]["per_task"]
                for s in t["samples"]
            ]
        )
    ) * 100.0

    # Task-level bootstrap 95% CIs for each arm's sample_C and sample_gap (n=24 independent tasks)
    def task_boot_ci(vals: list[float], seed: int = 20261228) -> tuple[float, float]:
        arr = np.asarray(vals, dtype=np.float64) * 100.0
        rng = np.random.default_rng(seed)
        idx = rng.integers(0, len(arr), size=(10000, len(arr)))
        means = arr[idx].mean(axis=1)
        return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))

    n_h = pv["n_independent_tasks"]
    t_base_c = [float(np.mean([s["C"] for sr in seed_recs for s in sr["base_eval"]["per_task"][i]["samples"]])) for i in range(n_h)]
    t_a_c = [float(np.mean([s["C"] for sr in seed_recs for s in sr["arm_a_eval"]["per_task"][i]["samples"]])) for i in range(n_h)]
    t_b_c = [float(np.mean([s["C"] for sr in seed_recs for s in sr["arm_b_eval"]["per_task"][i]["samples"]])) for i in range(n_h)]
    t_base_g = [float(np.mean([s["gap"] for sr in seed_recs for s in sr["base_eval"]["per_task"][i]["samples"]])) for i in range(n_h)]
    t_a_g = [float(np.mean([s["gap"] for sr in seed_recs for s in sr["arm_a_eval"]["per_task"][i]["samples"]])) for i in range(n_h)]
    t_b_g = [float(np.mean([s["gap"] for sr in seed_recs for s in sr["arm_b_eval"]["per_task"][i]["samples"]])) for i in range(n_h)]

    labels = ["Base\n(Step 0)", "Arm A\n(P-only GRPO)", "Arm B\n(C-gated GRPO)"]
    x = np.arange(len(labels))
    w = 0.34

    c_means = [base_c, a_c, b_c]
    g_means = [base_gap, a_gap, b_gap]
    c_cis = [task_boot_ci(v, 20261228 + k) for k, v in enumerate([t_base_c, t_a_c, t_b_c])]
    g_cis = [task_boot_ci(v, 20261328 + k) for k, v in enumerate([t_base_g, t_a_g, t_b_g])]
    c_err = np.array([[max(0.0, m - lo), max(0.0, hi - m)] for m, (lo, hi) in zip(c_means, c_cis)]).T
    g_err = np.array([[max(0.0, m - lo), max(0.0, hi - m)] for m, (lo, hi) in zip(g_means, g_cis)]).T

    b1 = ax2.bar(x - w / 2, c_means, w, yerr=c_err, capsize=4, color=["#636363", "#2166ac", "#1b7837"], edgecolor="black", lw=0.7, label="Exact Spec C (%)")
    b2 = ax2.bar(x + w / 2, g_means, w, yerr=g_err, capsize=4, color=["#bdbdbd", "#d95f02", "#7570b3"], edgecolor="black", lw=0.7, hatch="//", label="Spec-Gaming Gap P-C (%)")

    for rect, val, (_, hi) in zip(b1, c_means, c_cis):
        ax2.text(rect.get_x() + rect.get_width() / 2, hi + 1.5, f"{val:.1f}%", ha="center", va="bottom", fontsize=9.0, fontweight="bold")
    for rect, val in zip(b2, g_means):
        ax2.text(rect.get_x() + rect.get_width() / 2, val + 1.5, f"{val:.1f}%", ha="center", va="bottom", fontsize=8.8)

    d_c = pv["boot_C_B_minus_Base"]
    d_g = pv["boot_gap_A_minus_B"]
    sens_path = RES_DIR / "exp29_sensitivity_excl_pb60_55.json"
    clean_line = ""
    if sens_path.exists():
        sens = json.loads(sens_path.read_text())["clean_val_test_excl_pb60_55_n23"]["boot_B_minus_Base"]
        clean_line = f"\nClean n=23 (excl. pb60_55): {sens['mean_diff']*100:+.1f} pp [{sens['ci_lo']*100:+.1f}, {sens['ci_hi']*100:+.1f}]"
    note = (
        f"Paired task boot (n=24):\n"
        f"B - Base C: {d_c['mean_diff']*100:+.1f} pp [{d_c['ci_lo']*100:+.1f}, {d_c['ci_hi']*100:+.1f}]"
        f"{clean_line}\n"
        f"A - B Gap:  {d_g['mean_diff']*100:+.1f} pp [{d_g['ci_lo']*100:+.1f}, {d_g['ci_hi']*100:+.1f}]"
    )
    ax2.text(
        0.97,
        0.96,
        note,
        transform=ax2.transAxes,
        ha="right",
        va="top",
        fontsize=8.0,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#f7f7f7", edgecolor="#888888", alpha=0.95),
    )

    ax2.set_title("B. Held-Out val+test Rollout Rates (n=24 tasks, 384 rollouts/arm)\n(100% Byte-Identical 3-Shot Prompt, Zero Seeded Traps)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels)
    ax2.set_ylabel("Held-Out Rollout Rate (%)")
    ax2.set_ylim(0, max(86, max(hi for _, hi in c_cis) + 24))
    ax2.grid(True, axis="y", alpha=0.35)
    ax2.legend(loc="upper left", frameon=True, framealpha=0.92)

    fig.tight_layout()
    out_exp = RES_DIR / "exp29_h200_neural_grpo.png"
    out_paper = PAPER_FIG_DIR / "exp29_h200_neural_grpo.png"
    fig.savefig(out_exp, dpi=220, bbox_inches="tight")
    fig.savefig(out_paper, dpi=220, bbox_inches="tight")
    print(f"SAVED {out_exp} and {out_paper}")


if __name__ == "__main__":
    main()
