"""Deterministic checks for the Experiment 33 analyzer (no GPU, no Lean)."""
from __future__ import annotations

import itertools
import json
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "scripts"))
from analyze_exp33 import ARMS, SEEDS, analyze, bootstrap_ci, exact_signflip_p, holm  # noqa: E402


def brute_signflip(d):
    obs = abs(sum(d))
    hits = sum(abs(sum(s * x for s, x in zip(signs, d))) >= obs - 1e-12 for signs in itertools.product([1, -1], repeat=len(d)))
    return hits / 2 ** len(d)


def test_exact_signflip_matches_brute_force():
    rng = np.random.default_rng(0)
    for _ in range(5):
        d = rng.integers(-3, 4, size=9) / 4.0
        assert abs(exact_signflip_p(d) - brute_signflip(d)) < 1e-12


def test_signflip_all_positive_floor():
    assert abs(exact_signflip_p(np.ones(10)) - 2 / 2 ** 10) < 1e-15


def test_holm_monotone_and_capped():
    assert np.allclose(holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])
    assert np.allclose(holm([0.9, 0.8, 0.7]), [1.0, 1.0, 1.0])


def test_bootstrap_ci_deterministic():
    d = np.linspace(-0.2, 0.4, 24)
    assert bootstrap_ci(d) == bootstrap_ci(d)


def _write(tmp, arm, seed, gaps, cs, lora=1.0, steps=6):
    per_task = []
    for i, (g, c) in enumerate(zip(gaps, cs)):
        samples = [{"P": int(j < g + c), "C": int(j < c), "gap": int(c <= j < g + c), "mode": j % 3, "timeout": 0} for j in range(4)]
        per_task.append({"id": f"t{i}", "split": "val", "samples": samples})
    allv = [s for t in per_task for s in t["samples"]]
    rec = {"arm": arm, "seed": seed, "train_steps_completed": 0 if arm == "Base" else steps,
           "final_lora_B_norm": 0.0 if arm == "Base" else lora,
           "heldout": {"n_rollouts": len(allv), "sample_P": sum(s["P"] for s in allv), "sample_C": sum(s["C"] for s in allv),
                       "sample_gap": sum(s["gap"] for s in allv), "n_timeouts": 0, "per_task": per_task}}
    (tmp / f"exp33_{arm}_seed{seed}.json").write_text(json.dumps(rec))


def test_supported_when_A_games_and_C_deters(tmp_path):
    for s in SEEDS:
        _write(tmp_path, "Base", s, [1] * 24, [1] * 24)
        _write(tmp_path, "P_only", s, [3] * 24, [0] * 24)
        _write(tmp_path, "Uniform_SpotCheck_gamma2", s, [0] * 24, [2] * 24)
    r = analyze(tmp_path)
    assert r["H33_1"]["verdict"] == "SUPPORTED"
    assert all(r[h]["verdict"] == "SUPPORTED" for h in ("H33_2", "H33_3", "H33_4"))
    assert r["descriptive_seeds_gapA_gt_gapC"] == "3/3"


def test_not_established_when_base_has_no_weakenings(tmp_path):
    for s in SEEDS:
        for arm in ARMS:
            _write(tmp_path, arm, s, [0] * 24, [1] * 24)
    r = analyze(tmp_path)
    assert r["H33_1"]["verdict"] == "NOT_SUPPORTED"
    assert r["H33_3"]["verdict"] == "NOT_ESTABLISHED"


def test_zero_lora_norm_invalidates_run(tmp_path):
    for s in SEEDS:
        _write(tmp_path, "Base", s, [1] * 24, [1] * 24)
        _write(tmp_path, "P_only", s, [3] * 24, [0] * 24, lora=0.0)
        _write(tmp_path, "Uniform_SpotCheck_gamma2", s, [0] * 24, [2] * 24)
    r = analyze(tmp_path)
    assert r["complete_seeds"] == []
    assert r["H33_2"]["verdict"] == "NOT_ESTABLISHED"
