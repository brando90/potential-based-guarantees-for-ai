"""Deterministic verification tests for Experiment 10."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

EXP_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(EXP_ROOT / "scripts"))

from analyze_exp10 import interpolate_qstar, interpolate_qstar_batch  # noqa: E402
from exp10_core import (  # noqa: E402
    DEFAULT_CONFIG,
    advance,
    build_dataset,
    build_model,
    build_tensors,
    carry_cells,
    column_addition,
    evaluate_cells,
    training_ids,
    verify_splits_and_marginals,
)


def test_fresh_seeds_disjoint_from_exp06():
    exp06_seeds = {6101, 6202, 6303, 6404, 6505, 6606, 6707, 6808}
    exp10_seeds = set(DEFAULT_CONFIG["seeds"])
    assert len(exp10_seeds) == 8
    assert exp10_seeds.isdisjoint(exp06_seeds)


def test_splits_and_carry_marginal_invariance():
    checks = verify_splits_and_marginals(DEFAULT_CONFIG)
    assert checks["eligible_answers"] == 180
    assert checks["train_size"] == 7200
    assert checks["test_size"] == 2880
    assert checks["calibration_size"] == 1440
    assert checks["probe_size"] == 1440
    assert checks["split_overlap"] == 0
    assert checks["ones_carry_rate"] == 0.5
    assert checks["tens_carry_rate"] == 0.5
    assert checks["hundreds_carry_rate"] == 0.0


def test_column_addition_and_carry_cells_oracle():
    a = np.array([123, 109, 190, 199, 555])
    b = np.array([234, 1, 10, 1, 555])
    for x, y in zip(a, b):
        assert column_addition(int(x), int(y), 3) == int(x + y)
    cell, stratum, c0, c1, c2 = carry_cells(a, b)
    # 123+234=357 (0,0)->0; 109+1=110 (1,0)->1; 190+10=200 (0,1)->2; 199+1=200 (1,1)->3; 555+555=1110 invalid->-1
    assert cell.tolist() == [0, 1, 2, 3, -1]
    assert stratum.tolist() == [2, 1, 1, 2, -1]
    assert c0.tolist() == [False, True, False, True, True]
    assert c1.tolist() == [False, False, True, True, True]
    assert c2.tolist() == [False, False, False, False, True]


def test_interpolate_qstar_exact_and_batch():
    qs = np.array([0.1, 0.2, 0.5, 0.8, 0.9])
    leads = np.array([-20.0, -10.0, 0.0, 10.0, 20.0])
    assert abs(interpolate_qstar(qs, leads) - 0.5) < 1e-12

    leads2 = np.array([-30.0, -20.0, -5.0, 10.0, 20.0])
    # crosses between 0.5 (-5) and 0.8 (+10): 0.5 + (5/15)*0.3 = 0.6
    assert abs(interpolate_qstar(qs, leads2) - 0.6) < 1e-12

    leads_no_cross = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    assert np.isnan(interpolate_qstar(qs, leads_no_cross))

    batch = np.stack([leads, leads2, leads_no_cross], axis=0)
    out = interpolate_qstar_batch(qs, batch)
    assert abs(out[0] - 0.5) < 1e-12
    assert abs(out[1] - 0.6) < 1e-12
    assert np.isnan(out[2])


def test_deterministic_short_training_step():
    cfg = dict(DEFAULT_CONFIG)
    a, b, cell_arr, _stratum, _answers, pools, splits = build_dataset(cfg)
    x_all, y_all = build_tensors(a, b)
    test_ids = splits["test"]
    x_test, y_test = x_all[test_ids], y_all[test_ids]
    masks = [torch.from_numpy(cell_arr[test_ids] == cid) for cid in range(4)]
    ids = training_ids(cfg, pools, cfg["seeds"][0], 0.5)
    tx, ty = x_all[ids], y_all[ids]

    def run_once():
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)
        torch.manual_seed(cfg["seeds"][0])
        net = build_model(32)
        advance(net, tx, ty, cfg, torch.Generator().manual_seed(999), 20)
        return evaluate_cells(net, x_test, y_test, masks)

    r1 = run_once()
    r2 = run_once()
    assert r1 == r2


def test_outputs_complete_and_no_weight_checkpoints():
    logs_dir = EXP_ROOT / "logs"
    meta = json.loads((logs_dir / "run_metadata.json").read_text())
    assert meta["completed_trajectories"] == meta["expected_trajectories"] == 200
    assert meta["cell_rows"] == 200 * 61 * 4
    assert meta["stratum_rows"] == 200 * 61 * 2

    summary = json.loads((logs_dir / "analysis_summary.json").read_text())
    assert summary["bootstrap_seed"] == 20261214
    assert summary["n_seeds"] == 8
    assert summary["n_checkpoints"] == 61
    assert summary["widths"] == [32, 64, 128, 256, 384]
    assert summary["primary_pure_compositional"]["verdict"] in ("SUPPORTED", "NOT_SUPPORTED")

    # Verify figures exist
    assert (EXP_ROOT / "figures" / "alignment_rise_and_fall.png").exists()
    assert (EXP_ROOT / "figures" / "peak_time_and_qstar.png").exists()

    # Verify no bulky .pt / .pth weight checkpoints exist anywhere in the experiment folder
    pt_files = list(EXP_ROOT.rglob("*.pt")) + list(EXP_ROOT.rglob("*.pth"))
    assert len(pt_files) == 0, f"Found unexpected model weight checkpoints: {pt_files}"
