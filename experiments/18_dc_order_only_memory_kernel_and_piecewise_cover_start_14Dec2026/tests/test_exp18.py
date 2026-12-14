"""Deterministic unit and regression tests for Experiment 18."""
from __future__ import annotations

from collections import Counter
from fractions import Fraction
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

EXP_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(EXP_ROOT / "scripts"))

import exp18_run as exp18  # noqa: E402


def test_exp03_dataset_and_balanced_multiset():
    cfg = exp18.DEFAULT_CONFIG
    a, b, k, answers, pools, splits = exp18.build_exp03_dataset(cfg)
    assert len(answers) == 117
    assert len(splits["test"]) == 1872
    assert int((k[splits["test"]] == 0).sum()) == 936
    assert int((k[splits["test"]] == 2).sum()) == 936

    train_ids = exp18.exp03_balanced_training_ids(cfg, pools, seed=2101)
    assert len(train_ids) == 4680
    assert len(set(train_ids.tolist())) == 4680
    assert int((k[train_ids] == 0).sum()) == 2340
    assert int((k[train_ids] == 2).sum()) == 2340
    assert set(train_ids.tolist()).isdisjoint(set(splits["test"].tolist()))


def test_ordering_multiset_invariance_and_block_structure():
    cfg = exp18.DEFAULT_CONFIG
    a, b, k, _answers, pools, _splits = exp18.build_exp03_dataset(cfg)
    train_ids = exp18.exp03_balanced_training_ids(cfg, pools, seed=2101)

    epochs = 6
    batch_size = cfg["e2_batch_size"]
    expected_counts = Counter({int(i): epochs for i in train_ids})

    schedules = {}
    for ord_name in cfg["orderings"]:
        sched = exp18.build_ordering_batches(
            ord_name, train_ids, a, b, k, epochs=epochs, batch_size=batch_size, seed=2101
        )
        assert sched.shape == (epochs * (len(train_ids) // batch_size), batch_size)
        assert Counter(sched.reshape(-1).tolist()) == expected_counts, f"Multiset mismatch for {ord_name}"
        schedules[ord_name] = sched

    # Blocked orders must separate easy (k=0) and hard (k=2) into exact halves
    half_steps = schedules["blocked_easy_to_hard"].shape[0] // 2
    e2h = schedules["blocked_easy_to_hard"]
    h2e = schedules["blocked_hard_to_easy"]
    assert np.all(k[e2h[:half_steps]] == 0)
    assert np.all(k[e2h[half_steps:]] == 2)
    assert np.all(k[h2e[:half_steps]] == 2)
    assert np.all(k[h2e[half_steps:]] == 0)


def test_cover_exact_potential_and_piecewise_advantage():
    # Exhaustive check on n = 4 (all 16 binary sequences)
    n_small = 4
    d_shift = n_small + 1
    D = 1 << d_shift
    w_tab = exp18.build_cover_table(n_small, d_shift)
    h_tab = exp18.build_cover_table(n_small // 2, d_shift)

    for row in w_tab:
        for p in row:
            assert 0 <= p <= D

    for mask in range(1 << n_small):
        bits = [(mask >> i) & 1 for i in range(n_small)]
        sc = exp18.score_cover_stream(bits, w_tab, h_tab, d_shift)
        assert sc["whole_violation"] == 0
        assert sc["piece_violation"] == 0

    # Phased stream of length 32: [0]*16 + [1]*16 -> 2-partition Cover strictly beats whole Cover
    n_med = 32
    d_med = n_med + 1
    w32 = exp18.build_cover_table(n_med, d_med)
    h16 = exp18.build_cover_table(n_med // 2, d_med)
    phased = [0] * 16 + [1] * 16
    sc_phased = exp18.score_cover_stream(phased, w32, h16, d_med)
    assert sc_phased["whole_violation"] == 0
    assert sc_phased["piece_violation"] == 0
    assert sc_phased["piece_bound"] < sc_phased["whole_bound"]
    assert sc_phased["piece_loss"] < sc_phased["whole_loss"]


def test_hedge_zero_violations_on_bounded_losses():
    rng = np.random.default_rng(20261214)
    for _ in range(25):
        losses = rng.uniform(0.0, 1.0, size=(200, 6))
        res = exp18.run_hedge_on_loss_matrix(losses)
        assert res["violation"] == 0
        assert res["regret"] <= res["theory_bound"] + 1e-12


def test_exponential_memory_kernel_fit_recovery():
    lags = np.array([400, 800, 1200, 1600, 2000, 2400, 2800], dtype=np.float64)
    true_amp = 18.0
    true_hl = 750.0
    kappas = true_amp * (2.0 ** (-lags / true_hl))
    fit = exp18.fit_exponential_half_life(lags, kappas)
    assert abs(fit["half_life_updates"] - true_hl) < 1e-3
    assert abs(fit["amplitude"] - true_amp) < 1e-3
    assert fit["r2"] > 0.999999
    assert fit["spearman_rho_vs_lag"] == -1.0


def test_saved_artifacts_and_json_integrity():
    results_dir = EXP_ROOT / "results"
    summary_path = results_dir / "exp18_summary.json"
    e2_csv = results_dir / "exp18_e2_order_only.csv"
    e3_csv = results_dir / "exp18_e3_memory_kernel.csv"
    e5_csv = results_dir / "exp18_e5_cover_permutations.csv"
    fig_path = results_dir / "exp18_memory_kernel_and_piecewise_cover.png"

    assert summary_path.exists(), "Missing exp18_summary.json"
    assert e2_csv.exists(), "Missing exp18_e2_order_only.csv"
    assert e3_csv.exists(), "Missing exp18_e3_memory_kernel.csv"
    assert e5_csv.exists(), "Missing exp18_e5_cover_permutations.csv"
    assert fig_path.exists() and fig_path.stat().st_size > 10_000, "Missing or tiny PNG figure"

    # Hard constraint: zero .pt checkpoints saved anywhere under Exp 18
    assert list(EXP_ROOT.rglob("*.pt")) == [], "Found forbidden .pt checkpoint file!"

    e2_df = pd.read_csv(e2_csv)
    e3_df = pd.read_csv(e3_csv)
    e5_df = pd.read_csv(e5_csv)
    assert len(e2_df) == 8 * 4 * 5  # 160 trajectories
    assert len(e3_df) == 8 * 4 * 8  # 256 trajectories (1 baseline + 7 bursts)
    assert len(e5_df) == 2 * 500    # 2 streams x 500 permutations
    assert not e2_df.isna().any().any()
    assert not e3_df.isna().any().any()
    assert not e5_df.isna().any().any()

    summary = json.loads(summary_path.read_text())
    assert summary["runtime"]["e2_trajectories"] == 160
    assert summary["runtime"]["e3_trajectories"] == 256
    assert summary["part_c_e5"]["gate_h3"]["zero_cover_violations"] is True
    assert summary["part_c_e5"]["gate_h3"]["zero_hedge_violations"] is True
    assert summary["part_c_e5"]["gate_h3"]["piecewise_beats_whole_on_phased"] is True
