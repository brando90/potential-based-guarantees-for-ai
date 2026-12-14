"""Timing gate benchmark: 1 trajectory on CPU vs Apple MPS for widths 32 and 384."""
from __future__ import annotations

import json
import time
from pathlib import Path
import torch

from exp10_core import (
    DEFAULT_CONFIG,
    EXP_ROOT,
    advance,
    build_dataset,
    build_model,
    build_tensors,
    evaluate_cells,
    save_json,
    training_ids,
)


def time_one(width: int, device_str: str, threads: int = 1) -> float:
    cfg = dict(DEFAULT_CONFIG)
    if device_str == "cpu":
        torch.set_num_threads(threads)
    device = torch.device(device_str)
    a, b, cell_arr, _stratum, _answers, pools, splits = build_dataset(cfg)
    x_all, y_all = build_tensors(a, b)
    seed = cfg["seeds"][0]
    train_warm = training_ids(cfg, pools, seed, 0.5)
    train_q = training_ids(cfg, pools, seed, 0.1)

    test_ids = splits["test"]
    x_test = x_all[test_ids].to(device)
    y_test = y_all[test_ids].to(device)
    cell_masks = [torch.from_numpy(cell_arr[test_ids] == cid).to(device) for cid in range(4)]

    tx_warm = x_all[train_warm].to(device)
    ty_warm = y_all[train_warm].to(device)
    tx_q = x_all[train_q].to(device)
    ty_q = y_all[train_q].to(device)

    torch.manual_seed(seed)
    net = build_model(width).to(device)

    t0 = time.perf_counter()
    advance(net, tx_warm, ty_warm, cfg, torch.Generator().manual_seed(seed + 20000), cfg["warmup_steps"])
    records = [evaluate_cells(net, x_test, y_test, cell_masks)]

    def on_step(step: int):
        if step % cfg["eval_every"] == 0:
            records.append(evaluate_cells(net, x_test, y_test, cell_masks))

    advance(net, tx_q, ty_q, cfg, torch.Generator().manual_seed(seed + 10000), cfg["max_steps"], on_step=on_step)
    if device_str == "mps":
        torch.mps.synchronize()
    elapsed = time.perf_counter() - t0
    assert len(records) == 61
    return elapsed


def main():
    results = {}
    for width in [32, 128, 384]:
        for label, dev, thr in [("cpu_t1", "cpu", 1), ("cpu_t2", "cpu", 2), ("mps", "mps", 1)]:
            if dev == "mps" and not torch.backends.mps.is_available():
                continue
            dt = time_one(width, dev, thr)
            results[f"w{width}_{label}_sec"] = round(dt, 3)
            print(f"width={width:3d} {label:6s}: {dt:.3f}s", flush=True)

    # Extrapolate 8-worker CPU parallel wall time for 5 widths x 5 mixtures x 8 seeds = 200 trajectories
    # Each seed runs 5 mixtures sequentially per width (sharing 1 warmup per width).
    # Conservative upper bound using measured 32, 128, 384 and interpolating 64, 256:
    t32 = results["w32_cpu_t1_sec"]
    t128 = results["w128_cpu_t1_sec"]
    t384 = results["w384_cpu_t1_sec"]
    t64_est = 0.5 * (t32 + t128)
    t256_est = 0.5 * (t128 + t384)
    # 8 seeds in parallel across 8 workers -> wall time ≈ 1 seed's 5 mixtures * sum(width_times)
    est_5widths_8workers_sec = 5.0 * (t32 + t64_est + t128 + t256_est + t384)
    est_3widths_8workers_sec = 5.0 * (t32 + t64_est + t128)
    summary = {
        "benchmarks_sec": results,
        "extrapolated_5widths_200traj_8workers_cpu_sec": round(est_5widths_8workers_sec, 1),
        "extrapolated_5widths_200traj_8workers_cpu_min": round(est_5widths_8workers_sec / 60.0, 2),
        "extrapolated_3widths_120traj_8workers_cpu_sec": round(est_3widths_8workers_sec, 1),
        "extrapolated_3widths_120traj_8workers_cpu_min": round(est_3widths_8workers_sec / 60.0, 2),
        "extrapolated_200traj_1core_w32_sec": round(200.0 * t32, 1),
    }
    save_json(EXP_ROOT / "logs" / "timing_benchmark.json", summary)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
