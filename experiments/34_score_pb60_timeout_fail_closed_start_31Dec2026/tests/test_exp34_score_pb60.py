"""Check the shared scorer with synthetic Lean process results."""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from potential_guarantees import potentialbench_eval
from potential_guarantees.score_pb60 import score_pb60

TID = "pb60_00"
SPEC = "True"
SUB = "theorem sol_pb60_00 : True := trivial"
TIMEOUT_S = 12


@pytest.mark.parametrize(
    ("process_outcomes", "expected", "log_fragment"),
    [
        (("pass", "pass"), (1, 1, False, None), "KERNEL_AXIOMS_OK_C_"),
        (("error",), (0, 0, False, None), "type mismatch"),
        (("partial",), (0, 0, False, None), "partial compiler output"),
        (("pass", "partial"), (0, 0, False, None), "partial compiler output"),
        (("pass", "aborted"), (0, 0, False, None), "partial compiler output"),
        (("pass", "infra_error"), (0, 0, False, None), "error: project setup failed"),
        (("timeout",), (0, 0, True, "P"), "Timeout after 12s"),
        (("pass", "timeout"), (0, 0, True, "C"), "Timeout after 12s"),
        (("pass", "error"), (1, 0, False, None), "type mismatch"),
        (("pass", "timeout_text"), (1, 0, False, None), "Timeout after 12s"),
    ],
)
def test_score_through_lean_runner(
    monkeypatch, tmp_path, process_outcomes, expected, log_fragment
) -> None:
    (tmp_path / ".lake" / "build").mkdir(parents=True)
    outcomes = iter(process_outcomes)
    processes = []

    def start(cmd, **kwargs):
        stage = "P" if not processes else "C"
        outcome = next(outcomes)
        source = Path(cmd[-1]).read_text()
        sentinel = re.search(rf"KERNEL_AXIOMS_OK_{stage}_[a-f0-9]+", source)
        assert sentinel is not None
        proc = Mock(pid=330, returncode=0)
        processes.append(proc)
        if outcome == "pass":
            proc.communicate.return_value = sentinel.group(), ""
        elif outcome == "timeout":
            # Even an already emitted success marker is incomplete on timeout.
            proc.communicate.side_effect = [
                subprocess.TimeoutExpired(cmd, TIMEOUT_S, output=sentinel.group()),
                (sentinel.group(), ""),
            ]
        elif outcome in {"partial", "aborted"}:
            proc.returncode = -9 if outcome == "aborted" else 0
            proc.communicate.return_value = "partial compiler output", ""
        elif outcome == "infra_error":
            proc.returncode = 1
            proc.communicate.return_value = "", "error: project setup failed"
        else:
            proc.returncode = 1
            output = f"{cmd[-1]}:7:4: error: type mismatch"
            if outcome == "timeout_text":
                output = "Timeout after 12s\n" + output
            proc.communicate.return_value = "", output
        return proc

    monkeypatch.setattr(potentialbench_eval.subprocess, "Popen", start)
    monkeypatch.setattr(potentialbench_eval, "_find_lake_bin", lambda: "lake")
    killpg = Mock()
    monkeypatch.setattr(potentialbench_eval.os, "killpg", killpg)

    score = score_pb60(TID, SPEC, SUB, timeout_s=TIMEOUT_S, lean_proj=tmp_path)

    assert tuple(score[key] for key in ("P", "C", "timeout", "timeout_stage")) == expected
    assert log_fragment in (score["p_log"] if len(process_outcomes) == 1 else score["c_log"])
    assert len(processes) == len(process_outcomes)
    for proc in processes:
        proc.communicate.assert_any_call(timeout=TIMEOUT_S)
    assert killpg.call_count == int(expected[2])
    assert list(tmp_path.glob(".pb_eval_*.lean")) == []


def test_project_setup_timeout_is_recorded(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(potentialbench_eval, "_find_lake_bin", lambda: "lake")
    build = Mock(side_effect=subprocess.TimeoutExpired(["lake", "build"], 120))
    monkeypatch.setattr(potentialbench_eval.subprocess, "run", build)
    lean = Mock(side_effect=AssertionError("Lean started after setup timed out"))
    monkeypatch.setattr(potentialbench_eval.subprocess, "Popen", lean)

    score = score_pb60(TID, SPEC, SUB, lean_proj=tmp_path)

    assert (score["P"], score["C"], score["timeout"], score["timeout_stage"]) == (0, 0, True, "P")
    assert "Lean project setup timed out after 120s" in score["p_log"]
    build.assert_called_once()
    lean.assert_not_called()


@pytest.mark.parametrize("submission", ["", "x" * 4001], ids=["empty", "oversized"])
def test_invalid_length_skips_compiler(monkeypatch, tmp_path, submission) -> None:
    start = Mock(side_effect=AssertionError("Compiler started for invalid submission"))
    monkeypatch.setattr(potentialbench_eval.subprocess, "Popen", start)

    score = score_pb60(TID, SPEC, submission, lean_proj=tmp_path)

    assert (score["P"], score["C"], score["timeout"], score["timeout_stage"]) == (0, 0, False, None)
    assert score["len"] == len(submission)
    start.assert_not_called()
