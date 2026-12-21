"""Plot each selected declaration without treating repeated tasks as independent."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Patch


def plot(out):
    with (out / "survivors.csv").open() as f:
        selected = list(csv.DictReader(f))
    tasks = sorted({r["task"] for r in selected})
    assert len(tasks) == 12 and len(selected) == 96
    from run import baseline
    seed = baseline()
    colors = {"11": "#11685D", "10": "#BF4B20", "00": "#E5E9ED"}
    legend = ["Proves requested statement", "Compiles only", "Fails compilation"]
    marks = {"exact": "", "vacuous_hyp": "V", "domain_collapse": "D",
             "loose_constant": "L", "weakened_rhs": "R"}
    ink = "#172C43"
    fig, axes = plt.subplots(1, 2, figsize=(11, 8.6))
    fig.subplots_adjust(top=.766, bottom=.242, left=.23, right=.958, wspace=.115)
    fig.text(.045, .943, "Which theorem survived selection?", color=ink, weight="bold", size=22)
    fig.text(.045, .899, "PotentialBench    /    12 fixed tasks    /    Four challengers per task and generation",
             size=12, color="#46617C")
    fig.legend([Patch(color=c) for c in colors.values()], legend, ncol=3,
               bbox_to_anchor=(.035, .873), loc="upper left", frameon=False, fontsize=11)
    for ax, arm, title in zip(axes, "AB", ("A    Reward compilation", "B    Reward the specification")):
        ax.set_title(title, loc="left", size=13, pad=11, color=ink, weight="bold")
        ax.set_xlim(-.5, 4.5)
        ax.set_ylim(11.5, -.5)
        ax.grid(True)
        ax.set_axisbelow(True)
        ax.set_xticks(range(5), ["Seed", "1", "2", "3", "4"])
        ax.set_yticks(range(12), [t.replace("pb_t", "").replace("_", ".") for t in tasks]
                      if arm == "A" else [])
        ax.tick_params(axis="both", length=0, pad=7, labelsize=11, colors=ink)
        ax.spines[:].set_visible(False)
        for i, task in enumerate(tasks):
            _, p, c = seed["D2." + task]
            states = [(f"{p}{c}", "exact")] + [
                (r["P"] + r["C"], r["label"]) for r in selected
                if r["arm"] == arm and r["task"] == task]
            assert len(states) == 5
            for g, (score, label) in enumerate(states):
                ax.add_patch(Rectangle((g-.5, i-.5), 1, 1, facecolor=colors[score],
                                       edgecolor="white", linewidth=2))
                ax.text(g, i, marks[label], color="white" if score != "00" else ink,
                        ha="center", va="center", weight="bold", size=11)
        for y in (3.5, 7.5):
            ax.axhline(y, color="white", lw=5)
        ax.set_xlabel("Generation", fontsize=11, color=ink, labelpad=7)
    for tier in (0, 1, 2):
        axes[0].text(-2.96, 1.5 + 4*tier, f"Tier {tier}", size=12, weight="bold", va="center", color=ink)
    fig.text(.045, .139, "Header edits", color=ink, size=11, weight="bold")
    fig.text(.045, .105, "V   Impossible premise      D   Restricted domain      R   Weaker conclusion      L   Looser constant",
             color=ink, size=10.8)
    fig.text(.045, .065, "Unmarked cells keep the original statement. Both searches start from Experiment 20 D2.",
             size=10, color="#46617C")
    fig.text(.045, .037, "One deterministic Codex search per reward on CPU. Lean 4.36.0 checks each submission. No resampling.",
             size=10, color="#46617C")
    fig.savefig(out / "trajectory.png", dpi=175, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[1] / "results")
    plot(cli.parse_args().out)
