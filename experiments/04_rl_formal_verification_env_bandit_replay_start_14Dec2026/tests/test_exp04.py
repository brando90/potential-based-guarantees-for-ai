"""Deterministic pytest suite for Experiment 04 (Anarres Vero bandit replay)."""

from __future__ import annotations

import itertools
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

EXP_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(EXP_DIR / "scripts"))

import run_bandit_replay as rbr  # noqa: E402
import run_regression as reg  # noqa: E402


def test_vero_data_reproduces_headline_counts() -> None:
    arms = rbr.load_vero_arms()
    assert len(arms) == 8
    total_passes = int(sum(np.sum(a.spec_matrix) for a in arms))
    total_trials = int(sum(a.spec_matrix.size for a in arms))
    total_mixed = int(sum(a.full_mixed_count for a in arms))
    assert total_passes == 1653
    assert total_trials == 2776
    assert total_mixed == 289
    # Signal strictly concentrated in 2 of 4 repos
    signal_arms = [a for a in arms if a.full_mixed_count > 0]
    assert {a.repo for a in signal_arms} == {"arithmetic-v2", "verified-bitmasks"}
    zero_arms = [a for a in arms if a.full_mixed_count == 0]
    assert {a.repo for a in zero_arms} == {"piggybank-v2", "primepy"}


def test_reproduced_measurement_matches_released_json() -> None:
    ref = json.loads((reg.RELEASE_DIR / "measurement.json").read_text())
    got = json.loads((EXP_DIR / "logs" / "reproduced_measurement.json").read_text())
    diffs = reg.compare_json(ref, got, tol=1e-12)
    assert diffs == []


@pytest.mark.parametrize("n", [4, 8])
def test_cover_potential_exact_stability_and_mean_half(n: int) -> None:
    """Verify exact 1/n-stability, E[phi] = 1/2, and exact equalizer identity over all 2^n sequences."""
    all_seqs = list(itertools.product((-1, 1), repeat=n))
    phi_vals = []
    for seq in all_seqs:
        y = np.array(seq, dtype=np.int8)
        loss, phi = rbr.cover_equalizer_loss(y)
        assert math.isclose(loss, phi, rel_tol=1e-12, abs_tol=1e-12)
        phi_vals.append(phi)
        # Check 1/n-stability against all single-bit flips
        for idx in range(n):
            y_flip = y.copy()
            y_flip[idx] *= -1
            assert abs(rbr.cover_potential(y) - rbr.cover_potential(y_flip)) <= (1.0 / n) + 1e-12
    assert math.isclose(float(np.mean(phi_vals)), 0.5, rel_tol=1e-12, abs_tol=1e-12)


def test_replay_determinism_under_fixed_seed() -> None:
    arms = rbr.load_vero_arms()
    feats = rbr.build_static_arm_features(arms)
    for pol in ("uniform", "oracle_best_arm", "Exp3.S", "discounted_UCB", "IGW"):
        r1 = rbr.run_policy_replay(pol, 16, arms, feats, np.random.default_rng(20261214), mode="pairwise")
        r2 = rbr.run_policy_replay(pol, 16, arms, feats, np.random.default_rng(20261214), mode="pairwise")
        assert r1["yield_per_attempt"] == r2["yield_per_attempt"]
        assert r1["total_tokens"] == r2["total_tokens"]
        assert np.array_equal(r1["signal_bits"], r2["signal_bits"])


def test_saved_summary_verdict_and_zero_cover_violations() -> None:
    summary = json.loads((EXP_DIR / "logs" / "replay_summary.json").read_text())
    assert summary["seed"] == 20261214
    assert summary["n_replays"] == 2000
    assert summary["budgets"] == [4, 8, 16, 32]

    # Zero Cover bound violations across all primary and secondary sequences
    for row in summary["cover_primary"] + summary["cover_secondary"]:
        assert row["bound_violations"] == 0
        assert row["max_excess_loss_minus_phi"] <= 1e-12

    # Decision rule consistency
    dec = summary["decision"]
    assert dec["h1_regression_pass"] is True
    assert dec["h2_yield_pass"] is True
    assert dec["h2_best_bandit_b16"]["policy"] == "IGW"
    assert dec["h2_best_bandit_b16"]["yield_ratio_vs_uniform"] >= 1.5
    assert dec["h2_best_bandit_b16"]["ratio_ci95_lo"] > 1.0
    assert dec["h3_stability_pass"] is False
    assert dec["h3_exact_mixed_count_stability"] < 0.80
    assert dec["verdict"] == "NOT_SUPPORTED"


def test_pairwise_cost_charges_both_replicates() -> None:
    """M10 regression test: observing a replicate pair consumes both r1 and r2 tokens and turns."""
    arms = rbr.load_vero_arms()
    for arm in arms:
        for idx, (r1, r2) in enumerate(rbr.REPLICATE_PAIRS):
            assert math.isclose(
                arm.pair_total_tokens[idx],
                arm.tokens[r1 - 1] + arm.tokens[r2 - 1],
                rel_tol=1e-12,
                abs_tol=1e-12,
            )
            assert math.isclose(
                arm.pair_total_turns[idx],
                arm.turns[r1 - 1] + arm.turns[r2 - 1],
                rel_tol=1e-12,
                abs_tol=1e-12,
            )
    summary = json.loads((EXP_DIR / "logs" / "replay_summary.json").read_text())
    igw_b16 = next(
        r for r in summary["primary_replay"] if r["budget"] == 16 and r["policy"] == "IGW"
    )
    assert math.isclose(igw_b16["mixed_groups_per_mtok"], 2.578, rel_tol=5e-3)


def test_figures_exist_and_nonempty() -> None:
    fig_dir = EXP_DIR / "figures"
    expected = [
        "fig1_bandit_yield_and_regret.png",
        "fig2_concentration_and_stability.png",
        "fig3_cover_potential_bound.png",
    ]
    for name in expected:
        p = fig_dir / name
        assert p.exists() and p.stat().st_size > 10_000, f"Missing or tiny figure: {p}"
