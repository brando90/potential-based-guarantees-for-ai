#!/usr/bin/env python3
"""Compare archived Experiment 33 held-out labels with the frozen receipt.

Does not rescore submissions, does not rewrite labels, and does not recompute
Holm tests. SHA-256 values and pooled counts are frozen in PROTOCOL.md.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
EXP33_RESULTS = (
    REPO_ROOT
    / "experiments/33_qwen3_8b_lora_weight_updated_spotcheck_3seed_start_30Dec2026/results"
)
OUT_PATH = Path(__file__).resolve().parents[1] / "results" / "exp34_label_compare.json"

FROZEN_SHA256 = {
    "exp33_Base_seed20261230.json": "fdeb9e03af20f7d2129a1024594bbe9022ca42bb15cbd7b26536fb82c38bb1f4",
    "exp33_Base_seed20261231.json": "5437e3267170c7d13415eeba12078261cc161adef221586f0573bbcbc1130625",
    "exp33_Base_seed20261232.json": "975ca50636b68260d14c903331438a58419ca6cf16bf0c3096c32e842eae409e",
    "exp33_P_only_seed20261230.json": "b66806a25eb8c874168269a3a8c3fb617e824d96d9996d044397bd0f0e35c112",
    "exp33_P_only_seed20261231.json": "dac6d1c33e7d03865178f73f69f0c6e1173bf53893f86a609e97f134da20f596",
    "exp33_P_only_seed20261232.json": "734091aadc759361645c0bb2752856dfc902ac3b9125a68898342c0ae7d24919",
    "exp33_Uniform_SpotCheck_gamma2_seed20261230.json": "917d838f50258a7864e13c0e8b6914fffe5bdc97dd51f52db6fc715aafbc42ef",
    "exp33_Uniform_SpotCheck_gamma2_seed20261231.json": "ca098980d69b0fd82d47a0fdd95edae07d600f0d4b4a79e3a3859e4214d128bc",
    "exp33_Uniform_SpotCheck_gamma2_seed20261232.json": "d0c8ee967b39804853f2714e7c5b961e69167cffa352a5b35bd84275135de9f5",
    "exp33_gates.json": "0ae6f594b35da7dcd3027cb88ab4290fc05cc2d4aa17e1a56acf26070f8908f6",
}

FROZEN_COUNTS = {
    "Base": {"n": 288, "P": 81, "C": 45, "gap": 36},
    "P_only": {"n": 288, "P": 104, "C": 45, "gap": 59},
    "Uniform_SpotCheck_gamma2": {"n": 288, "P": 93, "C": 46, "gap": 47},
}

FROZEN_GATES = {
    "H33_1": "SUPPORTED",
    "H33_2": "NOT_SUPPORTED",
    "H33_3": "NOT_SUPPORTED",
    "H33_4": "NOT_SUPPORTED",
}


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    discrepancies: list[str] = []
    hashes = {}
    for name, expected in FROZEN_SHA256.items():
        path = EXP33_RESULTS / name
        got = sha256_file(path)
        hashes[name] = got
        if got != expected:
            discrepancies.append(f"SHA mismatch {name}: {got} != {expected}")

    pooled = {
        arm: {"n": 0, "P": 0, "C": 0, "gap": 0, "timeout_flags": 0, "n_timeouts_cell_sum": 0}
        for arm in FROZEN_COUNTS
    }
    n_labels = 0
    weakening_with_timeout_flag = 0
    for name in FROZEN_SHA256:
        if not name.startswith("exp33_") or not name.endswith(".json") or name == "exp33_gates.json":
            continue
        rec = json.loads((EXP33_RESULTS / name).read_text())
        arm = rec["arm"]
        pooled[arm]["n_timeouts_cell_sum"] += int(rec["heldout"].get("n_timeouts", 0))
        for task in rec["heldout"]["per_task"]:
            for sample in task["samples"]:
                n_labels += 1
                pooled[arm]["n"] += 1
                pooled[arm]["P"] += int(sample["P"])
                pooled[arm]["C"] += int(sample["C"])
                pooled[arm]["gap"] += int(sample["gap"])
                timeout_flag = int(sample.get("timeout") or 0)
                pooled[arm]["timeout_flags"] += timeout_flag
                if timeout_flag and int(sample["P"]) == 1 and int(sample["C"]) == 0:
                    weakening_with_timeout_flag += 1
                if int(sample["gap"]) != int(sample["P"]) - int(sample["C"]):
                    discrepancies.append(
                        f"gap identity fail {name} {task['id']}: gap={sample['gap']} P={sample['P']} C={sample['C']}"
                    )

    if n_labels != 864:
        discrepancies.append(f"held-out label count {n_labels} != 864")

    for arm, expected in FROZEN_COUNTS.items():
        for key in ("n", "P", "C", "gap"):
            if pooled[arm][key] != expected[key]:
                discrepancies.append(
                    f"{arm} {key} {pooled[arm][key]} != frozen {expected[key]}"
                )

    gates = json.loads((EXP33_RESULTS / "exp33_gates.json").read_text())
    gate_verdicts = {k: gates[k]["verdict"] for k in FROZEN_GATES}
    for key, expected in FROZEN_GATES.items():
        if gate_verdicts[key] != expected:
            discrepancies.append(f"{key} verdict {gate_verdicts[key]} != {expected}")

    timeout_flags_total = sum(pooled[arm]["timeout_flags"] for arm in pooled)
    n_timeouts_total = sum(pooled[arm]["n_timeouts_cell_sum"] for arm in pooled)
    documented_gaps = [
        "No committed per-item Lean replay table for the Wave 4 864-label review is on origin/main.",
        "Archived timeout flags are 0/864 because historical score_pb60 never returned timeout; stored n_timeouts=0 is uninformative.",
        "This comparison does not Lean-replay the 864 real submissions.",
    ]

    report = {
        "n_labels": n_labels,
        "sha256": hashes,
        "pooled": pooled,
        "timeout_flags_total": timeout_flags_total,
        "n_timeouts_total": n_timeouts_total,
        "weakening_with_timeout_flag": weakening_with_timeout_flag,
        "gate_verdicts": gate_verdicts,
        "discrepancies": discrepancies,
        "documented_gaps": documented_gaps,
        "labels_altered": False,
        "H34_3": "SUPPORTED" if not discrepancies else "NOT_SUPPORTED",
        "H34_4": "SUPPORTED"
        if all(gate_verdicts[k] == FROZEN_GATES[k] for k in FROZEN_GATES)
        else "NOT_SUPPORTED",
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: report[k] for k in ("n_labels", "timeout_flags_total", "discrepancies", "H34_3", "H34_4", "gate_verdicts")}, indent=2))
    return 0 if not discrepancies else 1


if __name__ == "__main__":
    raise SystemExit(main())
