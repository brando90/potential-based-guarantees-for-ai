"""CPU-only replay. Run from the experiment folder with python3 -u scripts/replay.py."""

import csv
import hashlib
import platform
import random
from collections import defaultdict
from fractions import Fraction
from statistics import fmean

from cover import D, ETA, HALF, N, SEED, binomial_table, check_table, correction, greedy, replay
from streams import CELLS, G, PIN, ROOT, SCALES, streams

REPEATS = 1000
UNIT = N * D
MODELS = ("whole", "phase")
LOGS = ROOT / "logs"


def rng(*labels):
    return random.Random("/".join(map(str, (SEED, *labels))))


def describe(row, key, series):
    row[key] = fmean(series)
    row[key + "_min"] = min(series)
    row[key + "_max"] = max(series)


def summarize(scores):
    row = {"orders": len(scores)}
    for i, name in enumerate(MODELS):
        loss = [x.loss[i] for x in scores]
        phi = [x.bound[i] for x in scores]
        hard = [x.hard[i] for x in scores]
        delta = [a - b for a, b in zip(loss, phi)]
        describe(row, name + "_loss", [x / UNIT for x in loss])
        describe(row, name + "_phi", [x / UNIT for x in phi])
        describe(row, name + "_gap", [x / UNIT for x in delta])
        describe(row, name + "_realized", [x / N for x in hard])
        row[name + "_violations"] = sum(x > 0 for x in delta)
        row[name + "_unequal"] = sum(x != 0 for x in delta)
        row[name + "_strict"] = sum(2 * x < UNIT for x in phi)
        row[name + "_hard_above"] = sum(x * D > p for x, p in zip(hard, phi))
    describe(row, "hedge", [x.hedge for x in scores])
    describe(row, "best", [x.best for x in scores])
    describe(row, "regret", [x.hedge - x.best for x in scores])
    return row


def csv_out(name, rows):
    path = LOGS / name
    with path.open("w", newline="") as file:
        out = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        out.writeheader()
        out.writerows(rows)
    print(name, "rows", len(rows), "sha256", hashlib.sha256(path.read_bytes()).hexdigest())


def main():
    if not __debug__:
        raise RuntimeError("Integrity checks require assertions")
    print("test split | Anarres", PIN, "| Qwen3 Base | CPU", platform.machine(),
          platform.system(), platform.python_version(), "| seed", SEED)
    print("scales", SCALES, "cells", CELLS, "n", N, "phase length", HALF,
          "G", G, "random and greedy draws each", REPEATS, "Hedge eta", ETA)
    print("laws: zero, one, repeat, Laplace | initial repeat 0.5 | uniform start")
    print("unit denominator for rates", UNIT, "| MC error 0 | strict threshold 1/2")
    tables = {}
    for m in [*range(1, 21), HALF, N]:
        table = binomial_table(m)
        fair, flip = check_table(m, table)
        print("m", m, "states", sum(map(len, table)), "fair", fair,
              "max flip in counts", flip, "c", Fraction(correction(m), D), correction(m) / D)
        tables[m] = table
    whole, phase = tables[N], tables[HALF]
    data = list(streams())  # verify entire input before forecasting
    print("manifest, membership, unique IDs by scale, group sizes and released masses verified")
    print("streams", len(data), "groups", len(data) * N, "responses", len(data) * N * G)
    summaries, families = [], defaultdict(list)
    for scale, cell, source, meta in data:
        print(scale, cell, meta)
        for family in ("original", "random", "greedy"):
            perm = rng(scale, cell, family, "order")
            draws = [rng(scale, cell, family, model) for model in MODELS]
            scores = []
            for i in range(1 if family == "original" else REPEATS):
                if family == "greedy":
                    bits = greedy(meta["admitted"], phase, perm, i)
                else:
                    bits = source.copy()
                    if family == "random":
                        perm.shuffle(bits)
                assert len(bits) == N and sum(bits) == meta["admitted"]
                scores.append(replay(bits, whole, phase, draws))
            families[family].extend(scores)
            base = dict(scale=scale, cell=cell, **meta)
            summaries.append(dict(**base, family=family, restart="", **summarize(scores)))
            if family == "greedy":
                winner = max(range(REPEATS), key=lambda i: (scores[i].loss[1], scores[i].hedge, -i))
                summaries.append(dict(**base, family="selected", restart=winner,
                                      **summarize([scores[winner]])))
    csv_out("cells.csv", summaries)
    all_scores = [score for scores in families.values() for score in scores]
    families["all"] = all_scores
    totals = [dict(family=name, **summarize(scores)) for name, scores in families.items()]
    csv_out("totals.csv", totals)
    for row in totals:
        print(row)
    total = totals[-1]
    assert total["orders"] == len(SCALES) * len(CELLS) * (2 * REPEATS + 1)
    bad = sum(total[name + "_violations"] for name in MODELS)
    unequal = sum(total[name + "_unequal"] for name in MODELS)
    valid = sum(r["whole_strict"] and not r["whole_violations"] for r in summaries
                if r["family"] == "original")
    print("H1", "SUPPORTED" if not unequal else "NOT_SUPPORTED", "unequal", unequal)
    print("H2", "SUPPORTED" if valid else "NOT_SUPPORTED", "qualifying cells", valid)
    print("decision", "SUPPORTED" if not bad and valid else "NOT_SUPPORTED",
          "violations", bad, "checks", 2 * len(all_scores))


if __name__ == "__main__":
    main()
