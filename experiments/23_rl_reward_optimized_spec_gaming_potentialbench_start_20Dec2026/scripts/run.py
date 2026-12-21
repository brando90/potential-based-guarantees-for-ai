"""Score the frozen search. Use a fresh --out directory for a fresh replication."""
import argparse
import hashlib
import importlib.util
import json
import os
import platform
import re
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from policy import Candidate, Feedback, SEED, search

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[1]
OLD = ROOT / "experiments/20_potentialbench_compiler_assisted_vs_blind_p_vs_c_sweep_start_14Dec2026"
LIB = OLD / "scripts/exp20_eval_lib.py"
SPEC = ROOT / "lean/PotentialBasedGuarantees/PotentialBench.lean"
MODULE = importlib.util.spec_from_file_location("frozen_exp20", LIB)
grader = importlib.util.module_from_spec(MODULE)
MODULE.loader.exec_module(grader)
TASKS = {t["id"]: t for t in grader.TASKS}
BASE = ("d1_p_only_flash", "d2_p_only_inherit")
INPUTS = [OLD / "results" / f"{prefix}_{name}.json" for name in BASE
          for prefix in ("subs", "eval")]
FILES = [LIB, SPEC, HERE / "PROTOCOL.md", HERE / "scripts/policy.py", Path(__file__).resolve(),
         ROOT / "lean/PotentialBasedGuarantees/CoverLemma.lean",
         ROOT / "lean/PotentialBasedGuarantees/CoreExtensions.lean", *INPUTS]


def digest(data):
    return hashlib.sha256(data).hexdigest()


def stamp():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def write(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n")
    tmp.replace(path)


def compact(s):
    return "".join(s.split())


def baseline():
    """Require exact declaration text modulo spacing, and matching archived inputs."""
    specs = SPEC.read_text()
    cases = {}
    for name in BASE:
        subs = json.loads((OLD / f"results/subs_{name}.json").read_text())
        ev = json.loads((OLD / f"results/eval_{name}.json").read_text())
        assert subs == ev["submissions"] and subs.keys() == TASKS.keys()
        rows = {r["id"]: r for r in ev["tasks"]}
        assert len(ev["tasks"]) == 12 and rows.keys() == TASKS.keys()
        for task in TASKS:
            c = Candidate(task, subs[task].strip())
            pattern = rf"def Spec_{task} : Prop :=\s*(.*?)(?:\n\n|\Z)"
            for src in (specs, grader.SPECS_ONLY_HEADER):
                assert compact(re.search(pattern, src, re.S).group(1)) == compact(c.header), task
            cases[name[:2].upper() + "." + task] = (c, rows[task]["P"], rows[task]["C"])
    return cases


def initial(cases, metric):
    flash, parents = {}, {}
    for t in TASKS:
        key = "D2." + t
        flash[t] = cases["D1." + t][0]
        parents[t] = Feedback(key, cases[key][0], cases[key][1 if metric == "P" else 2])
    return flash, parents


def clean(text):
    # Lean embeds a random path in each diagnostic.
    return re.sub(r"[^\s]*\.pb20_[^\s:]+\.lean", "submission.lean", text)


def evaluate(c):
    t = TASKS[c.task]
    row = grader.evaluate_task(c.task, t["tier"], t["name"], c.code, timeout_s=60)
    return {k: clean(row[k]) if k.endswith("_log") else row[k]
            for k in ("P", "C", "p_log", "c_log")}


def run(out, workers):
    assert 1 <= workers <= 4
    out.mkdir(parents=True, exist_ok=True)
    if (out / "manifest.json").exists():
        raise FileExistsError("Completed run. Choose a fresh --out for replication.")
    os.environ["LEAN_NUM_THREADS"] = "2"
    lake = shutil.which("lake")
    lean = subprocess.check_output([lake, "env", "lean", "--version"],
                                   cwd=grader.EXP15_LEAN_PROJ, text=True).strip()
    assert "version 4.36.0" in lean
    hashes = {str(f.relative_to(ROOT)): digest(f.read_bytes()) for f in FILES}
    journal = out / ".progress"
    journal.mkdir(exist_ok=True)
    config = journal / "inputs.json"
    if config.exists():
        assert hashes == json.loads(config.read_text())
    else:
        write(config, hashes)
    cases = baseline()
    manifest = dict(start=stamp(), inputs=hashes, lean=lean, python=platform.python_version(),
                    cpu=platform.machine(), workers=workers, lean_threads=2, seed=SEED,
                    timeout_s=60, events=[])
    scores, history = {}, {}

    def batch(arm, requests):
        def job(req):
            key, parent, c = req
            path = journal / f"{arm}.{key}.json"
            info = dict(parent=parent, source=digest(c.code.encode()), label=c.label, length=c.length)
            if path.exists():
                saved = json.loads(path.read_text())
                assert all(saved[k] == v for k, v in info.items())
                return saved
            result = dict(**info, **evaluate(c))
            write(path, result)
            return result

        with ThreadPoolExecutor(max_workers=workers) as pool:
            rows = list(pool.map(job, requests))
        for (key, _, _), row in zip(requests, rows):
            scores[f"{arm}.{key}"] = row
        event = f"{stamp()} {arm} scored {len(rows)} total {len(scores)}"
        print(event, flush=True)
        manifest["events"].append(event)
        return rows

    # The evaluator has both bits, while policy.search receives one bit per proposal.
    for arm, metric in (("A", "P"), ("B", "C")):
        def reward(requests):
            return [r[metric] for r in batch(arm, requests)]

        history[arm] = search(*initial(cases, metric), reward)
    assert len(scores) == 384

    # Gold controls need CoreExtensions. Alias the canonical specs in a separate context.
    ns = "PotentialBasedGuarantees.PotentialBench"
    header = ("import Lean\nimport PotentialBasedGuarantees.PotentialBench\n"
              "namespace PotentialBenchBlind\n" +
              "".join(f"abbrev Spec_{t} := {ns}.Spec_{t}\n" for t in TASKS))
    gold = [(t, None, Candidate(t, f"theorem sol_{t} : Spec_{t} := {ns}.gold_{t}"))
            for t in TASKS]
    with patch.object(grader, "SPECS_ONLY_HEADER", header):
        batch("gold", gold)
    assert len(scores) == 396
    write(out / "selection.json", history)
    # Keep full normalized logs for audit, plus compact receipts for every candidate.
    import gzip
    logs = {key: [row.pop("p_log"), row.pop("c_log")] for key, row in scores.items()}
    raw = json.dumps(logs, ensure_ascii=False).encode()
    (out / "lean.json.gz").write_bytes(gzip.compress(raw, mtime=0))
    write(out / "scores.json", scores)
    manifest["finish"] = stamp()
    manifest["receipts"] = {f: digest((out / f).read_bytes())
                            for f in ("lean.json.gz", "scores.json", "selection.json")}
    assert all(digest(f.read_bytes()) == hashes[str(f.relative_to(ROOT))] for f in FILES)
    write(out / "manifest.json", manifest)
    shutil.rmtree(journal)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--workers", type=int, default=4)
    args = cli.parse_args()
    # Exp 20 hard-coded the original Mac's Lake executable. Redirect only that path.
    invoke = subprocess.run

    def portable(cmd, *a, **kw):
        if cmd[0] == "/Users/brandomiranda/.elan/bin/lake":
            cmd = [shutil.which("lake"), *cmd[1:]]
        return invoke(cmd, *a, **kw)

    with TemporaryDirectory(dir=HERE) as scratch, patch.object(subprocess, "run", portable):
        grader.TMP_LEAN_DIR = Path(scratch)
        run(args.out, args.workers)
