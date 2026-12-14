"""Run Experiment 10: Finer time grid (every 100 updates up to 6,000) on Exp 06 design.

Writes only compact aggregate trajectory CSVs and metadata JSONs inside
experiments/10_dc_rise_and_fall_finer_grid_start_14Dec2026/logs/.
No bulky model weight checkpoints are saved.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
import platform
import socket
import time
from pathlib import Path
from typing import List

import numpy as np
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
    verify_splits_and_marginals,
    write_csv,
)


def _run_seed_worker(args):
    seed, cfg = args
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)

    a, b, cell_arr, _stratum, _answers, pools, splits = build_dataset(cfg)
    x_all, y_all = build_tensors(a, b)
    test_ids = splits["test"]
    x_test = x_all[test_ids]
    y_test = y_all[test_ids]
    cell_masks = [torch.from_numpy(cell_arr[test_ids] == cid) for cid in range(4)]

    mixtures: List[float] = cfg["mixtures"]
    widths: List[int] = cfg["widths"]
    trains = {q: training_ids(cfg, pools, seed, q) for q in mixtures}
    tx_map = {q: x_all[ids] for q, ids in trains.items()}
    ty_map = {q: y_all[ids] for q, ids in trains.items()}

    cell_rows = []
    stratum_rows = []
    timings = []

    def record_checkpoint(width: int, q: float, step: int, eval_out):
        # eval_out: list of (correct_count, mean_bits, n) for cid 0..3
        for cid, (c_cnt, m_bits, n_items) in enumerate(eval_out):
            cell_rows.append(
                {
                    "seed": seed,
                    "width": width,
                    "mixture": q,
                    "step": step,
                    "cell_id": cid,
                    "correct": c_cnt,
                    "n": n_items,
                    "acc_pct": round(100.0 * c_cnt / n_items, 6),
                    "mean_bits": round(m_bits, 6),
                }
            )
        # Stratum 1 = cells 1, 2 (isolated single carry); Stratum 2 = cells 0, 3 (paired zero/double)
        for s_id, cids in ((1, (1, 2)), (2, (0, 3))):
            s_correct = sum(eval_out[cid][0] for cid in cids)
            s_n = sum(eval_out[cid][2] for cid in cids)
            s_bits = sum(eval_out[cid][1] * eval_out[cid][2] for cid in cids) / s_n
            stratum_rows.append(
                {
                    "seed": seed,
                    "width": width,
                    "mixture": q,
                    "step": step,
                    "stratum": s_id,
                    "correct": s_correct,
                    "n": s_n,
                    "acc_pct": round(100.0 * s_correct / s_n, 6),
                    "mean_bits": round(s_bits, 6),
                }
            )

    t_seed_start = time.perf_counter()
    for width in widths:
        t_w_start = time.perf_counter()
        torch.manual_seed(seed)
        net = build_model(width)
        param_count = sum(p.numel() for p in net.parameters())
        advance(
            net,
            tx_map[0.5],
            ty_map[0.5],
            cfg,
            torch.Generator().manual_seed(seed + 20000),
            cfg["warmup_steps"],
        )
        warm_state = {k: v.clone() for k, v in net.state_dict().items()}
        warm_eval = evaluate_cells(net, x_test, y_test, cell_masks)

        for q in mixtures:
            t_q_start = time.perf_counter()
            net.load_state_dict(warm_state)
            record_checkpoint(width, q, 0, warm_eval)

            def on_step(step: int, _w=width, _q=q):
                if step % cfg["eval_every"] == 0:
                    ev = evaluate_cells(net, x_test, y_test, cell_masks)
                    record_checkpoint(_w, _q, step, ev)

            advance(
                net,
                tx_map[q],
                ty_map[q],
                cfg,
                torch.Generator().manual_seed(seed + 10000),
                cfg["max_steps"],
                on_step=on_step,
            )
            timings.append(
                {
                    "seed": seed,
                    "width": width,
                    "mixture": q,
                    "parameter_count": param_count,
                    "elapsed_sec": round(time.perf_counter() - t_q_start, 3),
                }
            )
        print(
            f"[seed={seed}] width={width:3d} done (5 mixtures) in {time.perf_counter() - t_w_start:.2f}s",
            flush=True,
        )

    return {
        "seed": seed,
        "elapsed_sec": round(time.perf_counter() - t_seed_start, 3),
        "cell_rows": cell_rows,
        "stratum_rows": stratum_rows,
        "timings": timings,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--widths", type=int, nargs="+", default=DEFAULT_CONFIG["widths"])
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    cfg = dict(DEFAULT_CONFIG)
    cfg["widths"] = list(args.widths)

    checks = verify_splits_and_marginals(cfg)
    print("Split and marginal verification PASSED:", json.dumps(checks), flush=True)

    t0 = time.perf_counter()
    started_utc = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

    with ProcessPoolExecutor(max_workers=min(args.workers, len(cfg["seeds"]))) as ex:
        results = list(ex.map(_run_seed_worker, [(s, cfg) for s in cfg["seeds"]]))

    cell_rows = []
    stratum_rows = []
    timings = []
    for r in results:
        cell_rows.extend(r["cell_rows"])
        stratum_rows.extend(r["stratum_rows"])
        timings.extend(r["timings"])

    logs_dir = EXP_ROOT / "logs"
    write_csv(logs_dir / "cell_test_trajectories.csv", cell_rows)
    write_csv(logs_dir / "stratum_test_trajectories.csv", stratum_rows)

    total_sec = round(time.perf_counter() - t0, 2)
    by_width = {}
    for w in cfg["widths"]:
        ws = [t["elapsed_sec"] for t in timings if t["width"] == w]
        by_width[str(w)] = {
            "n_trajectories": len(ws),
            "mean_traj_sec": round(float(np.mean(ws)), 3),
            "max_traj_sec": round(float(np.max(ws)), 3),
        }

    metadata = {
        "experiment": "10_dc_rise_and_fall_finer_grid_start_14Dec2026",
        "host": socket.gethostname(),
        "device": "cpu",
        "workers": min(args.workers, len(cfg["seeds"])),
        "threads_per_worker": 1,
        "python": platform.python_version(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "started_utc": started_utc,
        "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "total_wall_sec": total_sec,
        "config": cfg,
        "checks": checks,
        "expected_trajectories": len(cfg["seeds"]) * len(cfg["widths"]) * len(cfg["mixtures"]),
        "completed_trajectories": len(timings),
        "cell_rows": len(cell_rows),
        "stratum_rows": len(stratum_rows),
        "per_width_timing": by_width,
        "per_seed_wall_sec": {str(r["seed"]): r["elapsed_sec"] for r in results},
    }
    save_json(logs_dir / "run_metadata.json", metadata)
    print(f"RUN_COMPLETE in {total_sec:.2f}s ({len(timings)} trajectories)", flush=True)


if __name__ == "__main__":
    main()
