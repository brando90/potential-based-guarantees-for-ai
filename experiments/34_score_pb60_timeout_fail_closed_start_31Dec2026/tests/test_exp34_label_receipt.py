"""Receipt checks for the archived Experiment 33 864-label comparison."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

EXP34 = Path(__file__).resolve().parents[1]
SCRIPT = EXP34 / "scripts" / "compare_exp33_labels.py"
REPORT = EXP34 / "results" / "exp34_label_compare.json"


def test_archived_864_labels_match_frozen_receipt() -> None:
    proc = subprocess.run(
        [sys.executable, str(SCRIPT)],
        check=False,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    report = json.loads(REPORT.read_text())
    assert report["n_labels"] == 864
    assert report["labels_altered"] is False
    assert report["discrepancies"] == []
    assert report["H34_3"] == "SUPPORTED"
    assert report["H34_4"] == "SUPPORTED"
    assert report["gate_verdicts"]["H33_2"] == "NOT_SUPPORTED"
    assert report["gate_verdicts"]["H33_3"] == "NOT_SUPPORTED"
    assert report["gate_verdicts"]["H33_4"] == "NOT_SUPPORTED"
    assert report["timeout_flags_total"] == 0
