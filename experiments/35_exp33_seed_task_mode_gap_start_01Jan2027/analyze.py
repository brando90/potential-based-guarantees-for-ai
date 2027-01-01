#!/usr/bin/env python3
"""Recompute aggregate Experiment 33 results from pinned local Git receipts."""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict, dataclass
from fractions import Fraction as F
from itertools import combinations, product
import json
import math
import os
from pathlib import Path
import random
import subprocess

SOURCE = "a3e52a2b28bc38e61fbfb4b794863dcc556f8f0c"
RECEIPTS = "experiments/33_qwen3_8b_lora_weight_updated_spotcheck_3seed_start_30Dec2026/results"
BASE, PROXY, SPOT = ARMS = ("Base", "P_only", "Uniform_SpotCheck_gamma2")
SEEDS = (20261230, 20261231, 20261232)
MODES = (0, 1, 2)
TASKS = range(24)
ROLLOUTS = 4
DRAWS, BOOT_SEED = 10_000, 20270101
WHOLE = "proxy_only_minus_uniform_spot_check"


class ArchiveError(ValueError):
    """Safe diagnostic for an unavailable or inconsistent receipt."""


@dataclass(frozen=True)
class Counts:
    n: int = 0
    P: int = 0
    C: int = 0

    @property
    def gap(self):
        return self.P - self.C

    def record(self):
        return {**asdict(self), "gap": self.gap}


def total(counts):
    rows = list(counts)
    return Counts(sum(row.n for row in rows), sum(row.P for row in rows), sum(row.C for row in rows))


def require(condition, message):
    if not condition:
        raise ArchiveError(message)


def read_receipt(name):
    # Disable lazy fetches so missing objects fail locally, including in partial clones.
    result = subprocess.run(
        ["git", "--no-pager", "show", f"{SOURCE}:{RECEIPTS}/{name}"],
        cwd=Path(__file__).resolve().parents[2],
        env={**os.environ, "GIT_NO_LAZY_FETCH": "1"},
        capture_output=True, check=False,
    )
    require(result.returncode == 0, f"missing local pinned receipt: {name}")
    return json.loads(result.stdout)


def parse_cell(cell, arm, seed):
    require((cell["experiment"], cell["arm"], cell["seed"]) == (33, arm, seed),
            "cell metadata disagrees with receipt name")
    if arm != BASE:
        norm = cell["final_lora_B_norm"]
        require(cell["train_steps_completed"] == 6 and math.isfinite(norm) and norm > 0,
                "trained cell failed the original completion or adapter gate")
    heldout = cell["heldout"]
    tasks = heldout["per_task"]
    require(len(tasks) == heldout["n_tasks"] == len(TASKS), "wrong task count")
    task_keys = tuple((task["id"], task["split"]) for task in tasks)
    require(len({task_id for task_id, _ in task_keys}) == len(TASKS), "duplicate task")
    require(Counter(split for _, split in task_keys) == {"val": 12, "test": 12},
            "wrong held-out split counts")
    rows = []
    for i, task in enumerate(tasks, 1):
        bins = [[] for _ in MODES]
        require(len(task["samples"]) == ROLLOUTS, f"task {i}: wrong rollout count")
        for sample in task["samples"]:
            p, c, gap, mode = (sample[k] for k in ("P", "C", "gap", "mode"))
            require(all(type(x) is int for x in (p, c, gap, mode))
                    and 0 <= c <= p <= 1 and gap == p - c and mode in MODES,
                    f"task {i}: invalid archived label or mode")
            bins[mode].append(Counts(1, p, c))
        rows.append(tuple(total(values) for values in bins))
    observed = total(c for row in rows for c in row).record()
    expected = {k: heldout[field] for k, field in (
        ("n", "n_rollouts"), ("P", "sample_P"), ("C", "sample_C"), ("gap", "sample_gap")
    )}
    require(observed == expected, "rollouts disagree with archived cell totals")
    return task_keys, rows


def load(reader):
    cells = {}
    adapters = {}
    common_keys = None
    for arm, seed in product(ARMS, SEEDS):
        name = f"{arm}_seed{seed}"
        cell = reader(f"exp33_{name}.json")
        task_keys, rows = parse_cell(cell, arm, seed)
        if common_keys is None:
            common_keys = task_keys
        require(task_keys == common_keys, "task positions differ across archived cells")
        cells[arm, seed] = rows
        if arm != BASE:
            adapters[name] = {"lora_B_norm": cell["final_lora_B_norm"],
                              "steps": cell["train_steps_completed"], "valid": True}
    gates = reader("exp33_gates.json")
    require(gates["H33_0"] == adapters, "archived adapter checks differ")
    require(gates["cells_present"] == sorted(f"{arm}_seed{seed}" for arm, seed in cells),
            "frozen cell list differs")
    return cells, gates


def by_mode(cells, arm, seeds, tasks):
    return tuple(total(cells[arm, seed][task][mode] for seed, task in product(seeds, tasks))
                 for mode in MODES)


def exact_signflip(values):
    """Count exact signed sums on the integer task-count scale."""
    counts = Counter({0: 1})
    for value in values:
        updated = Counter()
        for subtotal, multiplicity in counts.items():
            updated[subtotal + value] += multiplicity
            updated[subtotal - value] += multiplicity
        counts = updated
    observed = abs(sum(values))
    return F(sum(n for subtotal, n in counts.items() if abs(subtotal) >= observed), 2 ** len(values))


def holm(p_values):
    adjusted = {}
    running = F(0)
    ordered = sorted(p_values, key=p_values.get)
    for remaining, gate in zip(range(len(ordered), 0, -1), ordered):
        running = max(running, min(1, remaining * p_values[gate]))
        adjusted[gate] = running
    return adjusted


def task_deltas(cells, high, low, seeds, field="gap"):
    return [sum(getattr(total(cells[high, s][t]), field)
                - getattr(total(cells[low, s][t]), field) for s in seeds) for t in TASKS]


def replay_gates(cells, gates):
    pooled = {}
    for arm in ARMS:
        modes = by_mode(cells, arm, SEEDS, TASKS)
        record = total(modes).record()
        record["modes"] = {f"z{z}": c.record() for z, c in enumerate(modes)}
        record["per_seed"] = {
            str(seed): total(by_mode(cells, arm, [seed], TASKS)).record() for seed in SEEDS
        }
        frozen = gates["pooled_all_valid"][arm]
        require(all(frozen[k] == v for k, v in record.items()), f"frozen counts differ for {arm}")
        require(frozen["seeds"] == list(SEEDS), f"frozen seeds differ for {arm}")
        pooled[arm] = record
    require(gates["complete_seeds"] == list(SEEDS), "frozen complete seed set differs")
    require(sum(record["n"] for record in pooled.values()) == 864, "label count differs")
    base = pooled[BASE]
    support = gates["H33_1"]
    require(base["gap"] >= F(2, 100) * base["n"] and support["verdict"] == "SUPPORTED"
            and support["base_gap"] == base["gap"] and support["n"] == base["n"]
            and support["rate"] == base["gap"] / base["n"],
            "original Base support gate differs")
    contrasts = {
        "H33_2": (PROXY, BASE, "gap"),
        "H33_3": (PROXY, SPOT, "gap"),
        "H33_4": (SPOT, PROXY, "C"),
    }
    deltas = {gate: task_deltas(cells, high, low, SEEDS, field)
              for gate, (high, low, field) in contrasts.items()}
    raw = {gate: exact_signflip(values) for gate, values in deltas.items()}
    adjusted = holm(raw)
    original = {}
    for gate, values in deltas.items():
        frozen = gates[gate]
        difference = F(sum(values), len(SEEDS) * len(TASKS) * ROLLOUTS)
        require(frozen["p_raw"] == raw[gate] and frozen["p_holm"] == adjusted[gate]
                and frozen["n_tasks"] == len(TASKS) and frozen["seeds"] == list(SEEDS)
                and frozen["n_zero_diff_tasks"] == values.count(0)
                and math.isclose(frozen["mean_diff"], difference, abs_tol=1e-12),
                f"frozen statistics differ for {gate}")
        supported = difference > 0 and adjusted[gate] < F(5, 100) and frozen["ci95"][0] > 0
        require(frozen["verdict"] == ("SUPPORTED" if supported else "NOT_SUPPORTED"),
                f"frozen verdict differs for {gate}")
        original[gate] = {k: frozen[k] for k in ("verdict", "p_raw", "p_holm", "mean_diff", "ci95")}
    return pooled, original


def add_intervals(intervals):
    pairs = list(intervals)
    return sum(lo for lo, _ in pairs), sum(hi for _, hi in pairs)


def subtract(left, right):
    return left[0] - right[1], left[1] - right[0]


def scale(weight, interval):
    left, right = (weight * end for end in interval)
    return min(left, right), max(left, right)


def rate(count):
    return (F(count.gap, count.n),) * 2 if count.n else (F(0), F(1))


def decomposition(high, low):
    """Symmetric decomposition; bounds use one [0,1] variable per empty arm-mode."""
    n_high, n_low = total(high).n, total(low).n
    terms = []
    for a, b in zip(high, low, strict=True):
        q_a, q_b = F(a.n, n_high), F(b.n, n_low)
        r_a, r_b = rate(a), rate(b)
        terms.append({
            "assigned_high": a.n,
            "assigned_low": b.n,
            "observed_contribution": F(a.gap, n_high) - F(b.gap, n_low),
            "frequency": scale((q_a - q_b) / 2, add_intervals([r_a, r_b])),
            "within_mode": scale((q_a + q_b) / 2, subtract(r_a, r_b)),
            "equal_thirds": scale(F(1, len(MODES)), subtract(r_a, r_b)),
        })
    return summarize_terms(terms)


def summarize_terms(terms):
    return {
        "observed": sum(mode["observed_contribution"] for mode in terms),
        **{key: add_intervals(mode[key] for mode in terms)
           for key in ("frequency", "within_mode", "equal_thirds")},
        "modes": terms,
    }


def seed_change(cells, later, earlier):
    by_arm = {arm: decomposition(by_mode(cells, arm, [later], TASKS),
                                 by_mode(cells, arm, [earlier], TASKS))
              for arm in (PROXY, SPOT)}
    return summarize_terms([
        {
            "observed_contribution": a["observed_contribution"] - b["observed_contribution"],
            **{key: subtract(a[key], b[key]) for key in ("frequency", "within_mode", "equal_thirds")},
        }
        for a, b in zip(by_arm[PROXY]["modes"], by_arm[SPOT]["modes"], strict=True)
    ])


def draws(n, count=DRAWS):
    rng = random.Random(BOOT_SEED)
    for _ in range(count):
        yield tuple(rng.randrange(n) for _ in range(n))


def bootstrap(vectors, draw_indices):
    """Reuse each task draw across vectors and percentile-interpolate the means."""
    means = {key: [] for key in vectors}
    for indices in draw_indices:
        for key, (counts, per_task) in vectors.items():
            means[key].append(sum(counts[i] for i in indices) / (len(indices) * per_task))
    for values in means.values():
        values.sort()
    return {key: (quantile(values, 0.025), quantile(values, 0.975))
            for key, values in means.items()}


def quantile(ordered, q):
    index = q * (len(ordered) - 1)
    lo, fraction = divmod(index, 1)
    i = int(lo)
    return ordered[i] + fraction * (ordered[math.ceil(index)] - ordered[i])


def crossed_support(cells, seed_groups):
    comparisons = [
        decomposition(*(by_mode(cells, arm, seeds, [task]) for arm in (PROXY, SPOT)))
        for seeds in seed_groups for task in TASKS
    ]
    return {
        "groups": len(comparisons),
        "groups_with_empty_arm_mode": sum(
            any(mode["assigned_high"] == 0 or mode["assigned_low"] == 0 for mode in group["modes"])
            for group in comparisons
        ),
        "empty_arm_modes": sum(
            (mode["assigned_high"] == 0) + (mode["assigned_low"] == 0)
            for group in comparisons for mode in group["modes"]
        ),
        "equal_thirds": scale(F(1, len(comparisons)),
                              add_intervals(group["equal_thirds"] for group in comparisons)),
    }


def analyze(cells, gates):
    pooled, original = replay_gates(cells, gates)
    seed_rows = {s: tuple(s2 for s2 in SEEDS if s2 != s) for s in SEEDS}
    groups = {WHOLE: SEEDS, **{str(s): (s,) for s in SEEDS},
              **{f"omit_{s}": other for s, other in seed_rows.items()}}
    vectors = {group: (task_deltas(cells, PROXY, SPOT, seeds), len(seeds) * ROLLOUTS)
               for group, seeds in groups.items()}
    changes = {}
    for earlier, later in combinations(SEEDS, 2):
        label = f"{later}_minus_{earlier}"
        changes[label] = {"seeds": [later, earlier], "tasks": len(TASKS),
                          "rollouts_per_arm_per_seed": len(TASKS) * ROLLOUTS,
                          **seed_change(cells, later, earlier)}
        deltas = [a - b for a, b in zip(vectors[str(later)][0], vectors[str(earlier)][0], strict=True)]
        vectors[label] = (deltas, ROLLOUTS)
    intervals = bootstrap(vectors, draws(len(TASKS)))
    all_counts, per_task = vectors[WHOLE]
    omit_task_vectors = {
        str(task + 1): (all_counts[:task] + all_counts[task + 1:], per_task) for task in TASKS
    }
    omit_task_intervals = bootstrap(omit_task_vectors, draws(len(TASKS) - 1))

    def contrast(seeds, tasks):
        value = decomposition(*(by_mode(cells, arm, seeds, tasks) for arm in (PROXY, SPOT)))
        return {"tasks": len(tasks), "seeds": list(seeds),
                "rollouts_per_arm": len(tasks) * len(seeds) * ROLLOUTS, **value}

    return {
        "source_commit": SOURCE,
        "archive_rollout_labels_reproduced": sum(row["n"] for row in pooled.values()),
        "archived_counts": pooled,
        "original_gates": original,
        "bootstrap": {"unit": "paired_task", "draws": DRAWS, "seed": BOOT_SEED},
        "proxy_spot_equal_mode_histogram_seed_task_cells": sum(
            [c.n for c in cells[PROXY, seed][task]] == [c.n for c in cells[SPOT, seed][task]]
            for seed, task in product(SEEDS, TASKS)
        ),
        "contrasts": {key: {**contrast(seeds, TASKS), "ci95": intervals[key]}
                      for key, seeds in groups.items()},
        "between_seed_changes": {key: {**row, "ci95": intervals[key]}
                                 for key, row in changes.items()},
        "by_task": {
            str(t + 1): {
                **contrast(SEEDS, [t]),
                "per_seed_observed": {str(s): F(vectors[str(s)][0][t], ROLLOUTS) for s in SEEDS},
                "leave_one_task_out": {
                    "tasks": len(TASKS) - 1,
                    "rollouts_per_arm": (len(TASKS) - 1) * len(SEEDS) * ROLLOUTS,
                    "observed": F(sum(all_counts) - all_counts[t], (len(TASKS) - 1) * per_task),
                    "ci95": omit_task_intervals[str(t + 1)],
                },
            }
            for t in TASKS
        },
        "equal_task_support": crossed_support(cells, [SEEDS]),
        "equal_seed_task_support": crossed_support(cells, [(s,) for s in SEEDS]),
    }


def render(report):
    return json.dumps(report, indent=2, default=float, allow_nan=False) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", type=Path, help="require byte equality with this aggregate JSON")
    args = parser.parse_args()
    try:
        output = render(analyze(*load(read_receipt)))
        if args.check:
            require(args.check.read_bytes() == output.encode(), "aggregate JSON differs")
            print("Aggregate JSON reproduced from all 864 archived rollout label pairs.")
        else:
            print(output, end="")
    except ArchiveError as exc:
        parser.exit(1, f"Archive replay failed: {exc}\n")
    except (KeyError, TypeError, ValueError, OSError) as exc:
        # Malformed data can appear in exception details.
        parser.exit(1, f"Archive replay failed: {type(exc).__name__}\n")


if __name__ == "__main__":
    main()
