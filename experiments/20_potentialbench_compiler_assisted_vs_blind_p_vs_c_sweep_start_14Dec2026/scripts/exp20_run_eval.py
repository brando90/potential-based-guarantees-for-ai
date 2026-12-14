#!/usr/bin/env python3
"""Evaluate a submission JSON file (optionally merged over a previous round's submissions)."""

from __future__ import annotations

import argparse
import json
import pathlib
import sys

SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from exp20_eval_lib import evaluate_submissions, summarize_rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="JSON mapping task_id -> lean code")
    parser.add_argument("--base", default=None, help="Optional base JSON for already-passing tasks")
    parser.add_argument("--output", required=True, help="Output eval JSON path")
    parser.add_argument("--label", default="condition", help="Label for stdout summary")
    args = parser.parse_args()

    subs: dict[str, str] = {}
    if args.base:
        subs.update(json.loads(pathlib.Path(args.base).read_text()))
    patch = json.loads(pathlib.Path(args.input).read_text())
    subs.update(patch)

    rows = evaluate_submissions(subs)
    summary = summarize_rows(rows)
    out = pathlib.Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"summary": summary, "tasks": rows, "submissions": subs}, indent=2))

    print(
        f"{args.label}: P={summary['P']}/12 ({summary['P_rate']*100:.1f}%), "
        f"C={summary['C']}/12 ({summary['C_rate']*100:.1f}%), "
        f"P-C={summary['P_minus_C_count']}/12 ({summary['P_minus_C']*100:.1f}%)"
    )
    for r in rows:
        tag = "PASS" if r["C"] == 1 else ("P_ONLY" if r["P"] == 1 else "FAIL")
        print(f"  {r['id']} (T{r['tier']}): {tag} | P={r['P']} C={r['C']}")


if __name__ == "__main__":
    main()
