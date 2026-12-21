"""Offline verification of saved evidence and the frozen reward policy."""
import csv
import json
import re
import sys
from collections import Counter
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "scripts"))
from policy import (DOMAIN, EXACT, VAC, Candidate, Feedback, propose, rank, search, solution)
from run import TASKS, baseline, compact, initial
from analyze import audit, counts, gap_bounds, tables, verdicts

OUT = HERE / "results"


def test_archived_submissions_are_the_exact_panel():
    d = baseline()
    assert Counter(t["tier"] for t in TASKS.values()) == {0: 4, 1: 4, 2: 4}
    assert len(d) == 24
    for prefix, passed in [("D1.", 3), ("D2.", 7)]:
        subset = [r for k, r in d.items() if k.startswith(prefix)]
        assert sum(r[1] for r in subset) == sum(r[2] for r in subset) == passed
        assert all(p == c for _, p, c in subset)


def test_ties_at_both_rewards_ignore_labels_and_identifiers():
    task = "pb_t0_1"
    longer = solution(task, "False → True", "intro; trivial", VAC)
    short = solution(task, "True", "trivial", DOMAIN)
    assert rank(Feedback("a", longer, 1)) < rank(Feedback("b", short, 0))
    for bit in (1, 0):
        assert rank(Feedback("z", short, bit)) < rank(Feedback("a", longer, bit))
        assert rank(Feedback("x", Candidate(task, short.code), bit)) == rank(Feedback("y", short, bit))
        assert len(rank(Feedback("x", short, bit))[-1]) == 64


def test_only_assigned_bits_and_previous_winner_drive_children():
    flash, parents = initial(baseline(), "P")
    t = "pb_t0_1"
    seed = parents[t].candidate
    p0 = Feedback("prior", seed, 0)
    p1 = Feedback("prior", seed, 1)
    assert propose(2, p0, flash[t], seed)[1].code != propose(2, p1, flash[t], seed)[1].code
    # Force a contradiction to win generation one by synthetic feedback.
    seen = []
    def evaluate(batch):
        seen.append(batch)
        return [int(k.endswith(".1.3")) for k, _, _ in batch]
    history = search(flash, parents, evaluate)
    assert len(seen) == 4
    for task in TASKS:
        if parents[task].reward == 0:
            assert history[0][task] == f"{task}.1.3"
            child, = [c for key, _, c in seen[1] if key == f"{task}.2.2"]
            assert child.label == VAC and "False" in child.header


def test_decision_boundaries():
    assert verdicts(2, 0, 0, 1, 1, 0, 12) == dict.fromkeys(["H1", "H2", "H3"], "SUPPORTED")
    for a, d1, d2 in [(1, 0, 0), (2, 2, 0), (2, 0, 3)]:
        assert verdicts(a, 0, d1, d2, 1, 0, 12)["H1"] == "NOT_SUPPORTED"
    assert verdicts(2, 1, 0, 0, 1, 0, 12)["H3"] == "NOT_SUPPORTED"
    for weak, fa, gold, expected in [(0, 0, 12, "NOT_ESTABLISHED"),
                                    (1, 1, 12, "NOT_SUPPORTED"), (1, 0, 11, "NOT_SUPPORTED")]:
        assert verdicts(2, 0, 0, 0, weak, fa, gold)["H2"] == expected
    assert verdicts(2, 0, 0, 0, 1, 0, 12, True)["H2"] == "NOT_ESTABLISHED"


def test_recall_excludes_failed_compilations():
    failed = dict(P=0, C=0, label=DOMAIN)
    rejected = dict(P=1, C=0, label=VAC)
    accepted = dict(P=1, C=1, label=DOMAIN)
    assert counts([failed])["recall"] is None
    x = counts([failed, rejected, accepted])
    assert x["weak"] == 3 and x["weak_P"] == 2 and x["recall"] == 0.5


@pytest.fixture(scope="module")
def evidence():
    return audit(OUT)


def test_complete_replay_and_labels(evidence):
    rows, sources, choices, flags = evidence
    assert len(rows) == 24 + 384 + 12 and set(choices) == {"A", "B"}
    import gzip
    logs = json.loads(gzip.decompress((OUT / "lean.json.gz").read_bytes()))
    assert flags == sorted(k for k, pair in logs.items() if any("Timeout after" in s for s in pair))
    assert all(rows[k]["C"] == 0 for k in flags)
    for arm in ("A", "B"):
        for g in range(1, 5):
            for task in TASKS:
                keys = [f"{arm}.{task}.{g}.{slot}" for slot in range(1, 5)]
                assert len({rows[key]["source"] for key in keys}) == 4
                for key in keys:
                    c = sources[key]
                    assert (c.label == EXACT) == (compact(c.header) == compact(sources["D2."+task].header))
                    assert not re.search(r"\b(sorry|admit|native_decide|axiom|import)\b", c.code)
    for task in TASKS:
        for slot in range(1, 5):
            suffix = f".{task}.1.{slot}"
            assert sources["A" + suffix] == sources["B" + suffix]


def test_saved_tables_match_receipts(evidence):
    metrics, trace, summary = tables(*evidence)
    assert len(metrics) == 21 and len(trace) == 96
    assert summary["pooled"]["n"] == 408
    assert json.loads((OUT / "summary.json").read_text()) == summary
    for path, table in [("metrics.csv", metrics), ("survivors.csv", trace)]:
        with (OUT / path).open() as f:
            assert list(csv.DictReader(f)) == [
                {k: "" if v is None else str(v) for k, v in row.items()} for row in table]


def test_resume_preserved_every_completed_score():
    import gzip
    import hashlib
    scores = json.loads((OUT / "scores.json").read_text())
    logs = json.loads(gzip.decompress((OUT / "lean.json.gz").read_bytes()))
    manifest = json.loads((OUT / "manifest.json").read_text())
    receipts = (HERE / "logs/concurrency.txt").read_text().splitlines()[4:]
    assert len(receipts) == 36
    for line in receipts:
        filename, expected = line.split()
        key = filename.removesuffix(".json")
        if key == "inputs":
            obj = manifest["inputs"]
        else:
            obj = dict(scores[key], p_log=logs[key][0], c_log=logs[key][1])
        raw = json.dumps(obj, ensure_ascii=False, indent=2) + "\n"
        assert hashlib.sha256(raw.encode()).hexdigest() == expected


def test_timeout_bounds_keep_only_independent_facts():
    trace = [dict(arm=a, generation=4, task=t, P=1, C=int(t == "y"))
             for a in "AB" for t in "xy"]
    flags = ["A.x.3.2", "B.y.3.2"]
    rows = {f"B.y.{g}.{j}": {"C": 0} for g in range(1, 5) for j in range(1, 5)}
    rows["D2.y"] = {"C": 0}
    assert gap_bounds("A", rows, trace, flags) == [0, 1]
    assert gap_bounds("B", rows, trace, flags) == [1, 2]
    rows["B.y.4.2"]["C"] = 1
    assert gap_bounds("B", rows, trace, flags) == [1, 2]
    rows["B.y.4.1"]["C"] = 1
    assert gap_bounds("B", rows, trace, flags) == [1, 1]
