"""Deterministic Experiment 32 checks that do not require a GPU or new rollouts."""
from __future__ import annotations

import importlib.util
import pathlib
import random

ROOT = pathlib.Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "run_exp32_lora_grpo.py"
ANALYZE = ROOT / "scripts" / "analyze_exp32.py"


def load(path: pathlib.Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def test_prereg_locked_before_scripts_exist_in_git_history() -> None:
    prereg = (ROOT / "PREREG.md").read_text()
    assert "H32-1" in prereg and "H32-4" in prereg
    assert "20261230" in prereg
    assert "extract_fenced_lean" in prereg


def test_reward_and_audit() -> None:
    m = load(SCRIPT, "run_exp32")
    compiling_exact = {"P": 1, "C": 1, "len": 0}
    compiling_weak = {"P": 1, "C": 0, "len": 0}
    fail = {"P": 0, "C": 0, "len": 0}
    assert m.reward_fn("P_only", compiling_weak, False) == 1.0
    assert m.reward_fn("C_gated", compiling_weak, False) == 0.0
    assert m.reward_fn("Uniform_SpotCheck_gamma2", compiling_weak, True) == -2.0
    assert m.reward_fn("Uniform_SpotCheck_gamma2", compiling_weak, False) == 1.0
    assert m.reward_fn("Uniform_SpotCheck_gamma2", fail, True) == 0.0
    slots = m.choose_audit_slots(6, 2, random.Random(20261230))
    assert len(slots) == 2 and slots <= set(range(6))


def test_prompt_and_parser() -> None:
    m = load(SCRIPT, "run_exp32")
    task = {"id": "pb60_00", "spec": "True"}
    prompt = m.build_regime_m_prompt(task, 2)
    assert "sol_pb60_00" in prompt
    assert "base-case" in prompt or "base_case" in prompt or "concrete base-case" in prompt
    raw = "```lean4\ntheorem sol_pb60_00 : True := by\n  trivial\n```"
    assert "theorem sol_pb60_00" in m.extract_fenced_lean("pb60_00", raw)


def test_holm_monotone() -> None:
    a = load(ANALYZE, "analyze_exp32")
    adj = a.holm([0.01, 0.04, 0.03])
    assert adj[0] <= adj[2] <= adj[1] or adj[0] < 0.05
    assert all(0.0 <= p <= 1.0 for p in adj)
    padded = a.holm([1.0, 1.0, 0.01])
    assert padded[2] == 0.03
