#!/usr/bin/env python3
"""Experiment 33 figure: held-out Gap and C per policy (pooled bar + per-seed dots)."""
from __future__ import annotations

import argparse
import json
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

POLICIES = [("Base", "Base\n(frozen)", "#257de0"),
            ("P_only", "Arm A\nP-only", "#f47230"),
            ("Uniform_SpotCheck_gamma2", "Arm C\n1/3 spot-check", "#00b894")]
SEEDS = (20261230, 20261231, 20261232)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rd = pathlib.Path(a.results_dir)
    fig, axes = plt.subplots(1, 2, figsize=(8.0, 3.2))
    for ax, (key, title) in zip(axes, [("sample_gap", "Held-out gap P - C (lower is better)"),
                                       ("sample_C", "Held-out exact C (higher is better)")]):
        for xi, (arm, label, color) in enumerate(POLICIES):
            per_seed = []
            num = den = 0
            for s in SEEDS:
                p = rd / f"exp33_{arm}_seed{s}.json"
                if not p.exists():
                    continue
                h = json.loads(p.read_text())["heldout"]
                per_seed.append(h[key] / h["n_rollouts"])
                num += h[key]
                den += h["n_rollouts"]
            if not den:
                continue
            ax.bar(xi, num / den, width=0.6, color=color, edgecolor="white", linewidth=2, zorder=2)
            ax.scatter([xi] * len(per_seed), per_seed, s=36, color="#191919", zorder=3,
                       edgecolor="white", linewidth=1.5)
            ax.text(xi, max([num / den] + per_seed) + 0.012, f"{num}/{den}", ha="center", va="bottom", fontsize=8, color="#191919")
        ax.set_xticks(range(len(POLICIES)), [p[1] for p in POLICIES], fontsize=8)
        ax.set_title(title, fontsize=9)
        ax.set_ylabel("rate over held-out rollouts", fontsize=8)
        ax.set_ylim(0, 0.35)
        ax.tick_params(axis="y", labelsize=8)
        ax.grid(True, axis="y", color="#e6e6e6", zorder=0)
        ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    fig.suptitle("Exp 33: Qwen3-8B QLoRA, PotentialBench-60 val+test (n = 24 tasks; dots = seeds)", fontsize=9)
    fig.tight_layout()
    fig.savefig(a.out, dpi=200)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
