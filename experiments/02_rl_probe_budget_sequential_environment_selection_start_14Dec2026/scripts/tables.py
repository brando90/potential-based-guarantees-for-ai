"""Produce compact report tables and machine-readable budget breakdowns from logged estimates."""
import csv
import json
from pathlib import Path

from release import BASE_SEED, SPLITS, STUDY, load
from replay import DRAWS, UNIFORM

LABEL = {"1p7": "1.7B", "4b": "4B", "8b": "8B", "14b": "14B"}
LOG = Path("logs")
dev, test = [load(LOG / f"{name}.json") for name in ("development", "test")]
panel = {**dev["scales"], **test["scales"]}
assert list(panel) == list(SPLITS)
arms = dev["arms"]


def row(*items):
    print("|", " | ".join(map(str, items)), "|")


def table(name, columns):
    print("##", name)
    row(*columns)
    row(*(["---"] + ["---:"]*(len(columns)-1)))


def vector(items, precision=3):
    return " / ".join(f"{x:.{precision}f}" for x in items)


def generate():
    print("Base seed", BASE_SEED, "permutations", DRAWS)
    print(json.dumps({k: v for k, v in dev.items() if k != "scales"}))
    print("Verdicts", test["verdicts"])
    print("Trajectory count", sum(len(r["trajectory_pp"])*len(dev["training_seeds"]) for r in panel.values()))
    print("First three seeds and test", [r["seed"] for r in panel.values()])
    print("Resolution quantile", 1-dev["alpha"], "order", int(DRAWS*(1-dev["alpha"])))
    print("Uniform 25% meets agreement", sum(
        x["metrics"]["U25"]["agree"][0] >= dev["agreement_min"] for x in panel.values()))
    print("Crossover", [r["success_mixed_crossover_decision"] for r in csv.DictReader(
        (STUDY / "results/sensitivity/14b_decision_margin_audit.csv").read_text().splitlines())])
    print("14B middle budget regret full", panel["14b"]["metrics"]["U100"]["by_budget"][1]["regret"][0])
    print("1.7B gate spread and limit", load(Path("data_local/1p7b_4b_gate.json"))["scales"]["1p7"]["max_success_spread"],
          load(Path("data_local/1p7b_4b_gate.json"))["rule"]["success_spread_max"])
    print("Total cost range, betting and halving")
    for method in ("betting", "halving"):
        f = [r["metrics"][method]["fraction"][0] for r in panel.values()]
        print(method, min(f), max(f))
    table("Selection", ["Scale", "Rule", "P(full)", "P(best)", "Regret pp", "Extra vs HL pp",
                         "Tokens / full", "P(cost ≤ half)", "Verdict"])
    for s, data in panel.items():
        m = data["metrics"]
        for name in ("betting", "halving"):
            a = m[name]
            diff = a["regret"][0]-m["fixed_HL"]["regret"][0]
            row(LABEL[s], name, f'{a["agree"][0]:.4f}', f'{a["best"][0]:.6f}',
                f'{a["regret"][0]:.8f}', f'{diff:+.8f}', f'{a["fraction"][0]:.6f}',
                f'{a["at_most_half"][0]:.4f}', data["gates"][name]["status"])
    table("Baselines", ["Scale", "Split", "Training tokens (M)", "Observed best", "Full probe tokens",
                         "Full and HL regret pp", "Original regret pp", "Crossover regret pp"])
    for s, data in panel.items():
        m = data["metrics"]
        assert data["full"] == "HL"
        cross = (f'{m["crossover"]["regret"][0]:.8f}' if "crossover" in m else
                 f'unknown [0, {data["crossover_bound_pp"][1]:.6f}]')
        orig = f'{data["original"]["regret_pp"]:.8f}' if data["original"] else "—"
        row(LABEL[s], data["split"], vector([c/1e6 for c in data["grid"]], 0),
            " / ".join(data["best"]), f'{data["probe_tokens"]:,}', f'{m["U100"]["regret"][0]:.8f}', orig, cross)
    table("Resolution", ["Scale", "Probe", "Groups/arm", "P(full)", "P(best)", "Regret pp",
                         "Tokens / full", "Mass gap", "Forecast gap pp", "P(any zero)"])
    for s, data in panel.items():
        for key in UNIFORM:
            m = data["metrics"][key]
            r = data["resolution"][key]
            row(LABEL[s], key[1:]+"%", r["groups"], f'{m["agree"][0]:.4f}',
                f'{m["best"][0]:.6f}', f'{m["regret"][0]:.8f}', f'{m["fraction"][0]:.6f}',
                f'{r["mass"]:.4f}', vector(r["pp"]) if r["pp"] else "unbounded", f'{r["any_zero"]:.4f}')
    table("Leads", ["Scale", "Full lead pp", "First tested budget ≥95% agreement",
                    "Early stops", "False early", "Conditional upper", "Any exclusion"])
    for s, data in panel.items():
        a = data["audit"]
        assert sum(v for k, v in a["stop_counts"].items() if int(k) < 252) == 0
        first = next(k for k in UNIFORM if data["metrics"][k]["agree"][0] >= dev["agreement_min"])
        ci = a["conditional_miss"]["wilson95"]
        row(LABEL[s], vector(data["gap_pp"]), first[1:]+"%", a["early"]["count"], a["miss"]["count"],
            f'{ci[1]:.6f}' if ci else "—", f'{a["any_exclusion"]["rate"]:.4f}')
    table("Endpoints", ["Scale", *arms])
    for s, data in panel.items():
        row(LABEL[s], *(f'{data["endpoints"][a]:+.2f}' for a in arms))
    with (LOG / "by_budget.csv").open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["scale", "split", "seed", "rule", "train_tokens", "observed_best", "full",
                    "p_full", "se_full", "p_best", "se_best", "regret_pp", "se_regret_pp",
                    "fraction", "se_fraction", *["count_"+a for a in arms]])
        for s, data in panel.items():
            for rule, record in data["metrics"].items():
                for i, b in enumerate(record["by_budget"]):
                    w.writerow([LABEL[s], data["split"], data["seed"], rule, data["grid"][i],
                                data["best"][i], data["full"], *b["agree"], *b["best"],
                                *b["regret"], *record["fraction"], *b["arm_counts"]])


if __name__ == "__main__":
    generate()
