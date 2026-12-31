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
    assert proc.stdout == REPORT.read_text()
    report = json.loads(proc.stdout)
    assert report["n_labels"] == 864
    assert report["labels_altered"] is False
    assert report["discrepancies"] == []
    assert report["H34_3"] == "SUPPORTED"
    assert report["H34_4"] == "SUPPORTED"
    assert report["gate_verdicts"]["H33_2"] == "NOT_SUPPORTED"
    assert report["gate_verdicts"]["H33_3"] == "NOT_SUPPORTED"
    assert report["gate_verdicts"]["H33_4"] == "NOT_SUPPORTED"
    assert report["timeout_flags_total"] == 0


def test_missing_and_changed_receipts_are_discrepancies(tmp_path, monkeypatch, capsys) -> None:
    sys.path.insert(0, str(SCRIPT.parent))
    try:
        import compare_exp33_labels as comparison
    finally:
        sys.path.pop(0)
    fake_receipt = tmp_path / "exp33_Base_seed20261230.json"
    fake_receipt.write_text("synthetic malformed receipt\n")
    monkeypatch.setattr(comparison, "EXP33_RESULTS", tmp_path)

    assert comparison.main() == 1
    report = json.loads(capsys.readouterr().out)
    assert report["n_labels"] == 0
    assert report["H34_3"] == report["H34_4"] == "NOT_SUPPORTED"
    assert any("SHA mismatch exp33_Base_seed20261230.json" in msg for msg in report["discrepancies"])
    assert any("Cannot read exp33_gates.json" in msg for msg in report["discrepancies"])
    assert fake_receipt.read_text() == "synthetic malformed receipt\n"
