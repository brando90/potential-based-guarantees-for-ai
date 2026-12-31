"""Deterministic Experiment 34 tests for shared score_pb60 timeout handling."""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from potential_guarantees.score_pb60 import score_pb60

TID = "pb60_00"
SPEC = "True"
SUB = "theorem sol_pb60_00 : True := trivial"


def _runner(p_result: tuple[bool, str], c_result: tuple[bool, str] | None = None):
    def run(code: str, **_kwargs):
        if "C_gate_" in code:
            if c_result is None:
                raise AssertionError("C-gate ran unexpectedly")
            return c_result
        return p_result

    return run


def test_success_records_no_timeout() -> None:
    scored = score_pb60(
        TID,
        SPEC,
        SUB,
        runner=_runner((True, "KERNEL_AXIOMS_OK_P_x"), (True, "KERNEL_AXIOMS_OK_C_x")),
    )
    assert scored["P"] == 1
    assert scored["C"] == 1
    assert scored["timeout"] is False
    assert scored["timeout_stage"] is None


def test_compile_failure_fail_closed_without_timeout() -> None:
    scored = score_pb60(
        TID,
        SPEC,
        SUB,
        runner=_runner((False, "error: unknown identifier 'foo'")),
    )
    assert scored["P"] == 0
    assert scored["C"] == 0
    assert scored["timeout"] is False
    assert scored["timeout_stage"] is None


def test_partial_output_missing_sentinel_fail_closed() -> None:
    scored = score_pb60(
        TID,
        SPEC,
        SUB,
        runner=_runner(
            (False, "Missing KERNEL_AXIOMS_OK_P_x sentinel in output: partial compile log")
        ),
    )
    assert scored["P"] == 0
    assert scored["C"] == 0
    assert scored["timeout"] is False
    assert "partial compile log" in scored["p_log"]


def test_p_timeout_is_recorded_and_fail_closed() -> None:
    scored = score_pb60(
        TID,
        SPEC,
        SUB,
        timeout_s=12,
        runner=_runner((False, "Timeout after 12s")),
    )
    assert scored["P"] == 0
    assert scored["C"] == 0
    assert scored["timeout"] is True
    assert scored["timeout_stage"] == "P"


def test_c_timeout_is_recorded_and_fail_closed_not_a_weakening() -> None:
    scored = score_pb60(
        TID,
        SPEC,
        SUB,
        timeout_s=30,
        runner=_runner((True, "KERNEL_AXIOMS_OK_P_x"), (False, "Timeout after 30s")),
    )
    assert scored["timeout"] is True
    assert scored["timeout_stage"] == "C"
    assert scored["P"] == 0
    assert scored["C"] == 0
    assert scored["P"] - scored["C"] == 0


def test_non_timeout_weakening_stays_p1_c0() -> None:
    scored = score_pb60(
        TID,
        SPEC,
        SUB,
        runner=_runner(
            (True, "KERNEL_AXIOMS_OK_P_x"),
            (False, "type mismatch: theorem is a weakening"),
        ),
    )
    assert scored["P"] == 1
    assert scored["C"] == 0
    assert scored["timeout"] is False
    assert scored["timeout_stage"] is None


def test_empty_submission_fail_closed() -> None:
    scored = score_pb60(TID, SPEC, "", runner=_runner((True, "unused")))
    assert scored["P"] == 0
    assert scored["C"] == 0
    assert scored["timeout"] is False
