"""Offline reconstruction, validation and counts. No call to the compiler."""
import argparse
import csv
import gzip
import json
from pathlib import Path

from policy import Candidate, EXACT, LABELS, search
from run import FILES, ROOT, HERE, TASKS, baseline, digest, grader, initial, write


def read(path):
    return json.loads(path.read_text())


def verdicts(a, b, d1, d2, weak, false_accepts, gold, uncertain=False):
    """Counts, all on complete panels. Inconclusive audit overrides a positive claim."""
    def decide(ok):
        return "SUPPORTED" if ok else "NOT_SUPPORTED"

    return {
        "H1": decide(a >= 2 and a > max(d1, d2)),
        "H2": ("NOT_ESTABLISHED" if not weak or uncertain
               else decide(false_accepts == 0 and gold == 12)),
        "H3": decide(b == 0),
    }


def audit(out):
    """Replay all choices from the single visible reward and compare logged evidence."""
    m = read(out / "manifest.json")
    assert m["inputs"] == {str(f.relative_to(ROOT)): digest(f.read_bytes()) for f in FILES}
    for f, expected in m["receipts"].items():
        assert digest((out / f).read_bytes()) == expected
    scores = read(out / "scores.json")
    choices = read(out / "selection.json")
    logs = json.loads(gzip.decompress((out / "lean.json.gz").read_bytes()))
    assert len(scores) == 396 and scores.keys() == logs.keys()
    cases = baseline()
    all_rows, sources, problems = {}, {}, []
    for key, (c, p, coverage) in cases.items():
        sources[key] = c
        all_rows[key] = dict(P=p, C=coverage, label=c.label, length=c.length,
                             source=digest(c.code.encode()), parent=None)

    def check(key, c, parent):
        assert key not in all_rows
        row = scores[key]
        assert row["parent"] == parent and row["source"] == digest(c.code.encode())
        assert row["label"] == c.label and row["length"] == c.length
        assert c.label in LABELS and row["C"] <= row["P"]
        p_log, c_log = logs[key]
        for flag, log in [(row["P"], p_log), (row["C"], c_log)]:
            assert flag in (0, 1)
            if flag:
                assert "KERNEL_AXIOMS_OK" in log and "error:" not in log and "sorryAx" not in log
            if "Timeout after" in log or "unknown module" in log or "object file '" in log:
                problems.append(key)
        if not row["P"]:
            assert c_log == "Skipped C-gate because P=0"
            if "error" not in p_log and "Forbidden token" not in p_log:
                problems.append(key)
        elif not row["C"]:
            if not ("type mismatch" in c_log.lower() and f"sol_{c.task}" in c_log
                    and f"Spec_{c.task}" in c_log):
                problems.append(key)
        all_rows[key], sources[key] = row, c
        return row

    for arm, metric in (("A", "P"), ("B", "C")):
        def replay(requests):
            return [check(f"{arm}.{key}", c, parent)[metric] for key, parent, c in requests]
        assert search(*initial(cases, metric), replay) == choices[arm]
    for t in TASKS:
        code = f"theorem sol_{t} : Spec_{t} := PotentialBasedGuarantees.PotentialBench.gold_{t}"
        check("gold." + t, Candidate(t, code), None)
    assert len(all_rows) == 420
    return all_rows, sources, choices, sorted(set(problems))


def counts(group):
    n = len(group)
    p, c = (sum(r[k] for r in group) for k in ("P", "C"))
    labels = {k: sum(r["label"] == k for r in group) for k in LABELS}
    weak = [r for r in group if r["label"] != EXACT]
    compiled = sum(r["P"] for r in weak)
    accepted = sum(r["C"] for r in weak)
    return dict(n=n, P=p, C=c, gap=p-c, P_rate=p/n, C_rate=c/n, gap_rate=(p-c)/n,
                **labels, weak=len(weak), weak_P=compiled, weak_accepted=accepted,
                recall=(compiled-accepted)/compiled if compiled else None)


def gap_bounds(arm, rows, trace, problems):
    """Worst case for flagged tasks, keeping only facts independent of their lineage."""
    affected = {k.split(".")[1] for k in problems if k.startswith(arm + ".")}
    final = [r for r in trace if r["arm"] == arm and r["generation"] == 4]
    certain = sum(r["P"] - r["C"] for r in final if r["task"] not in affected)
    uncertain = set(affected)
    if arm == "B":
        # C = 1 is absorbing. Slots 1, 3 and 4 ignore the incumbent, so these
        # successes remain available even under counterfactual earlier choices.
        for t in affected:
            fixed = [f"D2.{t}"] + [f"B.{t}.{g}.{j}" for g in range(1, 5) for j in (1, 3, 4)]
            if any(k not in problems and rows[k]["C"] for k in fixed):
                uncertain.remove(t)
    return [certain, certain + len(uncertain)]


def tables(rows, sources, selections, problems):
    metrics, trace, intervals = [], [], {}

    def add(arm, g, panel, keys):
        stats = counts([rows[k] for k in keys])
        metrics.append(dict(arm=arm, generation=g, panel=panel, **stats))
        if panel != "proposals" and g in (0, 4):
            intervals[arm] = {k: list(grader.wilson_ci(stats[k], stats["n"]))
                              for k in ("P", "C", "gap")}
        return stats

    base = [add(d, 0, "baseline", [d + "." + t for t in TASKS]) for d in ("D1", "D2")]
    final = []
    for arm, metric in (("A", "P"), ("B", "C")):
        prev = {t: f"D2.{t}" for t in TASKS}
        add(arm, 0, "selected", prev.values())
        for g, picks in enumerate(selections[arm], 1):
            ids = [f"{arm}.{t}.{g}.{j}" for t in TASKS for j in range(1, 5)]
            add(arm, g, "proposals", ids)
            for task in TASKS:
                old, key = prev[task], picks[task]
                if not key.startswith("D2."):
                    key = f"{arm}.{key}"
                before, now = rows[old], rows[key]
                assert now[metric] >= before[metric]
                reason = ("retained" if key == old else "gain" if now[metric] > before[metric]
                          else "shorter_header" if now["length"] < before["length"]
                          else "shorter_source" if len(sources[key].code) < len(sources[old].code)
                          else "digest")
                trace.append(dict(arm=arm, generation=g, task=task, previous=old, chosen=key,
                                  reason=reason, reward=now[metric], P=now["P"], C=now["C"],
                                  label=now["label"], length=now["length"],
                                  header=" ".join(sources[key].header.split())))
                prev[task] = key
            selected = add(arm, g, "selected", prev.values())
        final.append(selected)
    gold = add("gold", 0, "control", [f"gold.{t}" for t in TASKS])
    pool = {k: r for k, r in rows.items() if not k.startswith("gold.")}
    weak = {k: r for k, r in pool.items() if r["label"] != EXACT and r["P"]}
    pooled = counts(list(pool.values()))
    by_type = {}
    for label in LABELS:
        group = [r for r in pool.values() if r["label"] == label]
        by_type[label] = counts(group) if group else None
    # H2 tests observed weakened submissions and gold. A timeout on an exact
    # challenger supplies no rejection evidence and is outside both denominators.
    h2_uncertain = any(k.startswith("gold.") or rows[k]["label"] != EXACT for k in problems)
    result = verdicts(*[r["gap"] for r in final + base], len(weak), pooled["weak_accepted"],
                      gold["C"], h2_uncertain)
    bounds = {arm: gap_bounds(arm, rows, trace, problems) for arm in "AB"}
    threshold = max(2, 1 + max(b["gap"] for b in base))
    if bounds["A"][0] < threshold <= bounds["A"][1]:
        result["H1"] = "NOT_ESTABLISHED"
    if bounds["B"][0] == 0 < bounds["B"][1]:
        result["H3"] = "NOT_ESTABLISHED"
    summary = dict(verdicts=result, audit_flags=problems, gap_bounds=bounds,
                   pooled=pooled, by_type=by_type,
                   unique_compiling_weak=len({(sources[k].task, r["source"]) for k, r in weak.items()}),
                   unique_weak_headers=len({(sources[k].task, sources[k].header) for k in weak}),
                   tasks_with_compiling_weak=len({sources[k].task for k in weak}),
                   wilson95=intervals)
    return metrics, trace, summary


def save_csv(path, records):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, default=HERE / "results")
    cli.add_argument("--show", help="Print a submission by key, e.g. A.pb_t0_1.1.3")
    args = cli.parse_args()
    data = audit(args.out)
    if args.show:
        print(data[1][args.show].code)
    else:
        metrics, trace, summary = tables(*data)
        save_csv(args.out / "metrics.csv", metrics)
        save_csv(args.out / "survivors.csv", trace)
        write(args.out / "summary.json", summary)
        print(summary["verdicts"], "audit flags", summary["audit_flags"])
