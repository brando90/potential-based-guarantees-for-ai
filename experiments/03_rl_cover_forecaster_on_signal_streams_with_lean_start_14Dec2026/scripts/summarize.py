"""Verify saved aggregates and format the numerical tables without rerunning the replay."""

import csv
import hashlib
from math import isclose, isqrt
from statistics import fmean

from cover import D, HALF, N, SEED, correction, minority
from replay import LOGS, MODELS, REPEATS
from streams import CELLS, SCALES

receipt = (LOGS / "replay.txt").read_text()


def read(name):
    path = LOGS / name
    assert hashlib.sha256(path.read_bytes()).hexdigest() in receipt
    with path.open() as file:
        return list(csv.DictReader(file))


def mean(rows, field):
    return fmean(float(r[field]) for r in rows)


def table(*items):
    print("|", " | ".join(map(str, items)), "|")


cells = read("cells.csv")
totals = read("totals.csv")
print("seed", SEED, "n", N, "half", HALF, "chance 1/2")
print("C=1/2, sqrt(n) =", isqrt(N), "C/sqrt(n) =", 1 / (2 * isqrt(N)))
print("whole c", correction(N) / D, "phase c", correction(HALF) / D)
families = {f: [r for r in cells if r["family"] == f]
            for f in ("original", "random", "greedy", "selected")}
for f, rows in families.items():
    assert len(rows) == len(SCALES) * len(CELLS)
    assert {(r["scale"], r["cell"]) for r in rows} == {(s, c) for s in SCALES for c in CELLS}
    assert all(int(r["orders"]) == (REPEATS if f in ("random", "greedy") else 1) for r in rows)
for total in totals:
    f = total["family"]
    rows = families.get(f, [r for r in cells if r["family"] != "selected"])
    for key in ("orders", *(m + suffix for m in MODELS
                            for suffix in ("_strict", "_unequal", "_violations", "_hard_above"))):
        assert int(total[key]) == sum(int(r[key]) for r in rows)
    for key in ("whole_loss", "phase_loss", "whole_realized", "phase_realized", "hedge", "regret"):
        expected = sum(float(r[key]) * int(r["orders"]) for r in rows) / int(total["orders"])
        assert isclose(float(total[key]), expected, abs_tol=1e-14, rel_tol=0)

print("in input order, mixed = positive mass in",
      sum(r["mixed"] == r["admitted"] for r in families["original"]), "cells")
print("total positives", sum(int(r["admitted"]) for r in families["original"]))
print("original Hedge minus whole", mean(families["original"], "hedge")
      - mean(families["original"], "whole_loss"))
print("original phase minus whole", mean(families["original"], "phase_loss")
      - mean(families["original"], "whole_loss"))
print("cell counts with reduced phase minority compared with global minority")
for f, rows in families.items():
    print(f, sum(float(r["phase_phi_min"]) < float(r["whole_phi_min"])
                 + (correction(HALF) - correction(N)) / D - 1e-12 for r in rows))
print("per-cell details in released order, counts of strict bounds across all orders")
table("Scale", "Cell", "Positive", "Whole φ = loss", "Phase φ = loss", "Hedge",
      "Hard whole", "Hard phase", "Below ½ each")
for rows in zip(*families.values()):
    original, random, greedy, selected = rows
    assert len({r["bit_sha256"] for r in rows}) == 1
    assert float(selected["phase_loss"]) == float(greedy["phase_loss_max"])
    assert all(r["detail_order_matches"] == "True" for r in rows)
    k = int(original["admitted"])
    for r in rows:
        assert float(r["whole_phi_min"]) == float(r["whole_phi_max"]) == (
            minority(N, k) / N + correction(N) / D)
        for m in MODELS:
            assert int(r[m + "_unequal"]) == 0 and r[m + "_strict"] == r["orders"]
    count = sum(int(r["orders"]) for r in rows[:3])
    table(original["scale"].replace("p", ".").upper(), original["cell"], k,
          *(f"{float(original[x]):.6f}" for x in
            ("whole_loss", "phase_loss", "hedge", "whole_realized", "phase_realized")),
          f"{count:,}/{count:,}")
print("family means, sampled exceedances and realized rates")
table("Order", "Replays", "Whole", "Phase", "Hedge", "Best law", "Regret",
      "Hard whole", "Above", "Hard phase", "Above")
for f in [*families, "all"]:
    rows = families.get(f, [totals[-1]])
    table(f, f"{sum(int(r['orders']) for r in rows):,}",
          *(f"{mean(rows, x):.6f}" for x in ("whole_loss", "phase_loss", "hedge", "best",
                                               "regret", "whole_realized")),
          f"{sum(int(r['whole_hard_above']) for r in rows):,}",
          f"{mean(rows,'phase_realized'):.6f}", f"{sum(int(r['phase_hard_above']) for r in rows):,}")
print("aggregate checks passed")
