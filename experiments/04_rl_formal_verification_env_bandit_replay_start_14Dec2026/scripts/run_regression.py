#!/usr/bin/env python3
"""Step A regression check for Experiment 04.

Reproduces the Anarres Vero repeated-measurement headline counts (1,653 / 2,776
strict passes, 289 mixed specification groups, signal concentration across 4
development repositories) by invoking the public Anarres aggregator read-only
in-place and comparing against the released measurement.json.
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

VERO_DIR = Path("/Users/brandomiranda/anarres/data/formal-verification/vero")
RELEASE_DIR = VERO_DIR / "results" / "repeated-measurement.codex-sol-v2"
EXP_DIR = Path(__file__).resolve().parent.parent
OUT_JSON = EXP_DIR / "logs" / "reproduced_measurement.json"


def compare_json(ref: object, got: object, path: str = "$", tol: float = 1e-12) -> list[str]:
    diffs: list[str] = []
    if type(ref) is not type(got):
        if isinstance(ref, (int, float)) and isinstance(got, (int, float)) and not isinstance(ref, bool) and not isinstance(got, bool):
            if not math.isclose(float(ref), float(got), rel_tol=tol, abs_tol=tol):
                diffs.append(f"{path}: {ref!r} != {got!r}")
            return diffs
        diffs.append(f"{path}: type {type(ref).__name__} != {type(got).__name__}")
        return diffs
    if isinstance(ref, dict):
        ref_keys = set(ref.keys())
        got_keys = set(got.keys())
        for k in sorted(ref_keys - got_keys):
            diffs.append(f"{path}.{k}: missing in reproduced")
        for k in sorted(got_keys - ref_keys):
            diffs.append(f"{path}.{k}: extra in reproduced")
        for k in sorted(ref_keys & got_keys):
            diffs.extend(compare_json(ref[k], got[k], f"{path}.{k}", tol=tol))
    elif isinstance(ref, list):
        if len(ref) != len(got):
            diffs.append(f"{path}: len {len(ref)} != {len(got)}")
        else:
            for i, (r, g) in enumerate(zip(ref, got)):
                diffs.extend(compare_json(r, g, f"{path}[{i}]", tol=tol))
    elif isinstance(ref, float):
        if not math.isclose(ref, got, rel_tol=tol, abs_tol=tol):
            diffs.append(f"{path}: {ref!r} != {got!r}")
    else:
        if ref != got:
            diffs.append(f"{path}: {ref!r} != {got!r}")
    return diffs


def main() -> int:
    cmd = [
        sys.executable,
        str(VERO_DIR / "aggregate_codex_sol_measurements.py"),
        "--protocol",
        str(VERO_DIR / "policy-probe-protocol.codex-sol-v2.json"),
        "--queue",
        str(VERO_DIR / "probe-queue.codex-sol-v2.json"),
        "--authorization",
        str(VERO_DIR / "execution-authorization.codex-sol-v2.json"),
        "--grades",
        str(RELEASE_DIR / "grades"),
        "--output",
        str(OUT_JSON),
    ]
    print("Running Anarres aggregator:")
    print(" ", " ".join(cmd))
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.stdout.strip():
        print("Aggregator stdout:", proc.stdout.strip())
    if proc.stderr.strip():
        print("Aggregator stderr:", proc.stderr.strip())
    if proc.returncode != 0:
        print(f"ERROR: aggregator exited with code {proc.returncode}")
        return proc.returncode

    ref = json.loads((RELEASE_DIR / "measurement.json").read_text())
    got = json.loads(OUT_JSON.read_text())
    diffs = compare_json(ref, got)
    print(f"\nExact comparison against released measurement.json (tol=1e-12): {len(diffs)} differences")
    for d in diffs[:20]:
        print("  DIFF:", d)
    assert len(diffs) == 0, f"Regression mismatch: {diffs[:5]}"

    support = got["support"]
    print("\n=== Headline Counts Reproduced ===")
    print(f"Decision: {got['decision']}")
    print(f"Attempts: {got['attempts']} (scored={got['attempt_outcomes']['scored']}, integrity_failure={got['attempt_outcomes']['integrity_failure']})")
    print(f"Pooled strict successes: {support['pooled_strict_successes']} / {support['pooled_strict_trials']} ({support['pooled_strict_success_rate']:.6f})")
    print(f"Mixed specification groups: {support['mixed_specification_groups']} / {2 * 347} (proof={got['measurements_by_mode']['proof']['coordinates']['mixed_specification_groups']}, codeproof={got['measurements_by_mode']['codeproof']['coordinates']['mixed_specification_groups']})")
    print(f"Total model tokens: {got['cost']['model_tokens']:,} ({got['cost']['model_tokens']/1e6:.3f}M)")
    print(f"Agent wall seconds: {got['cost']['agent_wall_seconds']:.2f} ({got['cost']['agent_wall_seconds']/3600:.3f} h)")
    print(f"Planning USD: ${got['cost']['planning_usd']:.2f}")

    assert support["pooled_strict_successes"] == 1653
    assert support["pooled_strict_trials"] == 2776
    assert support["mixed_specification_groups"] == 289

    print("\n=== Signal Concentration Across 4 Development Repositories x 2 Modes ===")
    header = f"{'Repository':<20} {'Mode':<10} {'Specs':>5} {'StrictPass':>11} {'MixedGrp':>9} {'MixedRate':>10} {'AdvMass':>9} {'Tokens(M)':>10} {'Rho/Mtok':>9} {'H':>7}"
    print(header)
    print("-" * len(header))
    for mode in ("proof", "codeproof"):
        repos = got["measurements_by_mode"][mode]["repositories"]
        for repo in ("arithmetic-v2", "verified-bitmasks", "piggybank-v2", "primepy"):
            r = repos[repo]
            mixed_rate = r["mixed_specification_groups"] / r["specification_groups"]
            print(
                f"{repo:<20} {mode:<10} {r['specification_groups']:>5d} "
                f"{r['strict_successes']:>5d}/{r['strict_trials']:<5d} "
                f"{r['mixed_specification_groups']:>9d} {mixed_rate:>10.4f} "
                f"{r['total_advantage_mass']:>9.2f} {r['model_tokens']/1e6:>10.3f} "
                f"{r['rho_per_million_model_tokens']:>9.4f} {r['effective_coverage_H']:>7.4f}"
            )

    print("\n=== Per-Attempt Summary (32 Grade Receipts) ===")
    att_header = f"{'Attempt ID':<40} {'Outcome':<18} {'Pass/Tot':>9} {'Turns':>5} {'Tools':>5} {'Tokens(M)':>9} {'Wall(s)':>8} {'Stop':<10}"
    print(att_header)
    print("-" * len(att_header))
    for grade_dir in sorted((RELEASE_DIR / "grades").iterdir()):
        if not grade_dir.is_dir():
            continue
        rec = json.loads((grade_dir / "grade-receipt.json").read_text())
        passed = sum(1 for s in rec["per_specification"] if s["strict_reward"] == 1)
        tot = rec["specifications_total"]
        print(
            f"{rec['attempt_id']:<40} {rec['outcome']:<18} {passed:>4d}/{tot:<4d} "
            f"{rec['turns']:>5d} {rec['tool_calls']:>5d} {rec['model_tokens']/1e6:>9.3f} "
            f"{rec['agent_wall_seconds']:>8.1f} {rec['stop_reason']:<10}"
        )

    print("\nREGRESSION_CHECK: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
