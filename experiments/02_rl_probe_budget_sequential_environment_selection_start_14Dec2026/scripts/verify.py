"""Validate all recorded counts and decisions. Optionally replay each scale from scratch."""
import argparse
import json
from pathlib import Path

import numpy as np

from panel import ARMS, check
from release import BASE_SEED, SPLITS, load, start
from replay import Betting, DRAWS, study


def audit(scale, row):
    assert row["seed"] == BASE_SEED + list(SPLITS).index(scale)
    assert row["split"] == SPLITS[scale]
    assert row["probe_tokens"] == sum(c["tokens"] for c in row["cells"])
    assert sum(row["audit"]["stop_counts"].values()) == DRAWS
    assert row["audit"]["early"]["count"] + row["audit"]["stop_counts"]["256"] == DRAWS
    u = np.array(row["trajectory_pp"]).mean(1)
    check(u, row["utility_pp"])
    predicted = np.array(row["predicted_pp"])
    assert all(ARMS[i] == row["full"] for i in predicted.argmax(0))
    check(np.diff(np.sort(predicted, axis=0)[-2:], axis=0)[0], row["gap_pp"])
    for method, result in row["metrics"].items():
        assert len(result["by_budget"]) == u.shape[1]
        for i, b in enumerate(result["by_budget"]):
            counts = np.array(b["arm_counts"])
            assert counts.sum() == DRAWS
            p = counts / DRAWS
            check(p[ARMS.index(row["full"])], b["agree"][0])
            check(u[:, i].max() - u[:, i] @ p, b["regret"][0])
            check(p[u[:, i] == u[:, i].max()].sum(), b["best"][0])
        for k in ("agree", "regret", "best"):
            check(np.mean([b[k][0] for b in result["by_budget"]]), result[k][0])
        assert 0 <= result["fraction"][0] <= 1
    print(scale, "all budget means verified from arm counts and both trajectories", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeat", action="store_true")
    args = ap.parse_args()
    start("test")
    rows = {}
    for phase in ("development", "test"):
        rows.update(load(Path(f"logs/{phase}.json"))["scales"])
    assert list(rows) == list(SPLITS)
    betting = Betting() if args.repeat else None
    for scale, row in rows.items():
        audit(scale, row)
        if args.repeat:
            again = study(scale, betting)
            assert json.dumps(row, sort_keys=True) == json.dumps(again, sort_keys=True)
            print(scale, "all aggregate results identical on repeat", flush=True)


if __name__ == "__main__":
    main()
