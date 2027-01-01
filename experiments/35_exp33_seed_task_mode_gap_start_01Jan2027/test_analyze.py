"""Synthetic-only regression tests. The archived replay is a separate CLI check."""
import importlib.util
import sys
import unittest
from fractions import Fraction as F
from itertools import product
from pathlib import Path
from unittest.mock import patch

# Experiment 23 also has an analyze.py. Register this module separately so
# dataclasses can resolve annotations while the sibling script loads.
_spec = importlib.util.spec_from_file_location("exp35_analyze", Path(__file__).with_name("analyze.py"))
a = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = a
_spec.loader.exec_module(a)


def synthetic_cell(arm=a.PROXY, seed=a.SEEDS[0]):
    labels = [(1, 1, 0), (0, 0, 1), (1, 0, 2), (int(arm == a.PROXY), 0, 2)]
    tasks = [
        {"id": f"fixture-{i}", "split": "val" if i < 12 else "test",
         "samples": [{"P": p, "C": c, "gap": p - c, "mode": z, "ignored": "FIXTURE_ONLY"}
                     for p, c, z in labels]}
        for i in a.TASKS
    ]
    p = sum(p for p, _, _ in labels) * len(tasks)
    c = sum(c for _, c, _ in labels) * len(tasks)
    return {"experiment": 33, "arm": arm, "seed": seed, "train_steps_completed": 6,
            "final_lora_B_norm": 0.5, "heldout": {
                "n_tasks": 24, "n_rollouts": 96, "sample_P": p, "sample_C": c,
                "sample_gap": p - c, "per_task": tasks,
            }}


def synthetic_archive():
    files = {f"exp33_{arm}_seed{seed}.json": synthetic_cell(arm, seed)
             for arm, seed in product(a.ARMS, a.SEEDS)}
    pooled = {}
    for arm in a.ARMS:
        extra = int(arm == a.PROXY)
        per_seed = {"n": 96, "P": 48 + 24 * extra, "C": 24, "gap": 24 + 24 * extra}
        pooled[arm] = {
            **{k: v * 3 for k, v in per_seed.items()}, "seeds": list(a.SEEDS),
            "per_seed": {str(s): per_seed for s in a.SEEDS},
            "modes": {
                "z0": {"n": 72, "P": 72, "C": 72, "gap": 0},
                "z1": {"n": 72, "P": 0, "C": 0, "gap": 0},
                "z2": {"n": 144, "P": 72 * (1 + extra), "C": 0, "gap": 72 * (1 + extra)},
            },
        }
    p = 2 / 2**24
    nonzero = {"verdict": "SUPPORTED", "p_raw": p, "p_holm": 3 * p,
               "mean_diff": 0.25, "ci95": [0.25, 0.25], "n_zero_diff_tasks": 0,
               "n_tasks": 24, "seeds": list(a.SEEDS)}
    files["exp33_gates.json"] = {
        "cells_present": sorted(f"{arm}_seed{s}" for arm, s in product(a.ARMS, a.SEEDS)),
        "complete_seeds": list(a.SEEDS), "pooled_all_valid": pooled,
        "H33_0": {f"{arm}_seed{s}": {"lora_B_norm": 0.5, "steps": 6, "valid": True}
                  for arm, s in product((a.PROXY, a.SPOT), a.SEEDS)},
        "H33_1": {"base_gap": 72, "n": 288, "rate": 0.25, "verdict": "SUPPORTED"},
        "H33_2": nonzero.copy(), "H33_3": nonzero.copy(),
        "H33_4": {**nonzero, "verdict": "NOT_SUPPORTED", "p_raw": 1.0, "p_holm": 1.0,
                  "mean_diff": 0, "ci95": [0, 0], "n_zero_diff_tasks": 24},
    }
    return files


class ReceiptTests(unittest.TestCase):
    def setUp(self):
        self.cell = synthetic_cell()
        self.tasks = self.cell["heldout"]["per_task"]

    def parse(self):
        return a.parse_cell(self.cell, a.PROXY, a.SEEDS[0])

    def test_binary_pairs_aggregate_without_discarding_failures(self):
        _, rows = self.parse()
        self.assertEqual(rows[0], (a.Counts(1, 1, 1), a.Counts(1, 0, 0), a.Counts(2, 2, 0)))
        self.assertEqual(a.total(c for row in rows for c in row), a.Counts(96, 72, 24))

    def test_reject_impossible_pairs_and_wrong_gap(self):
        for change in ({"P": 0, "C": 1}, {"gap": 1}, {"mode": 4}, {"P": True}):
            with self.subTest(change=change):
                self.tasks[0]["samples"][0] = {"P": 1, "C": 1, "gap": 0, "mode": 0, **change}
                with self.assertRaisesRegex(a.ArchiveError, "invalid archived label or mode"):
                    self.parse()

    def test_reject_missing_rollout(self):
        self.tasks[0]["samples"].pop()
        with self.assertRaisesRegex(a.ArchiveError, "wrong rollout count"):
            self.parse()

    def test_reject_duplicate_task(self):
        self.tasks[1]["id"] = self.tasks[0]["id"]
        with self.assertRaisesRegex(a.ArchiveError, "duplicate task"):
            self.parse()

    def test_reject_wrong_split_counts(self):
        self.tasks[0]["split"] = "train"
        with self.assertRaisesRegex(a.ArchiveError, "wrong held-out split"):
            self.parse()

    def test_reject_unfinished_trained_cell(self):
        self.cell["train_steps_completed"] = 5
        with self.assertRaisesRegex(a.ArchiveError, "original completion or adapter gate"):
            self.parse()

    def test_reject_mismatched_cell_summary(self):
        self.cell["heldout"]["sample_C"] = 0
        with self.assertRaisesRegex(a.ArchiveError, "cell totals"):
            self.parse()

    def test_reject_misaligned_task_positions(self):
        files = synthetic_archive()
        rows = files[f"exp33_{a.SPOT}_seed{a.SEEDS[-1]}.json"]["heldout"]["per_task"]
        rows[0], rows[1] = rows[1], rows[0]
        with self.assertRaisesRegex(a.ArchiveError, "task positions differ"):
            a.load(files.__getitem__)

    def test_reject_modified_frozen_counts_and_holm(self):
        files = synthetic_archive()
        cells, gates = a.load(files.__getitem__)
        gates["pooled_all_valid"][a.PROXY]["modes"]["z2"]["gap"] -= 1
        with self.assertRaisesRegex(a.ArchiveError, "frozen counts differ"):
            a.replay_gates(cells, gates)
        gates["pooled_all_valid"][a.PROXY]["modes"]["z2"]["gap"] += 1
        gates["H33_3"]["p_holm"] = 0.5
        with self.assertRaisesRegex(a.ArchiveError, "frozen statistics differ"):
            a.replay_gates(cells, gates)


class AnalysisTests(unittest.TestCase):
    def test_frequency_only_change(self):
        high = [a.Counts(2, 2), a.Counts(1), a.Counts(1)]
        low = [a.Counts(1, 1), a.Counts(2), a.Counts(1)]
        result = a.decomposition(high, low)
        self.assertEqual(result["observed"], F(1, 4))
        self.assertEqual(result["frequency"], (F(1, 4), F(1, 4)))
        self.assertEqual(result["within_mode"], (0, 0))
        self.assertEqual(result["equal_thirds"], (0, 0))

    def test_within_mode_change_at_equal_frequencies(self):
        high = [a.Counts(2, 2), a.Counts(1), a.Counts(1)]
        low = [a.Counts(2, 0), a.Counts(1), a.Counts(1)]
        result = a.decomposition(high, low)
        self.assertEqual(result["frequency"], (0, 0))
        self.assertEqual(result["within_mode"], (F(1, 2), F(1, 2)))
        self.assertEqual(result["equal_thirds"], (F(1, 3), F(1, 3)))

    def test_empty_strata_bounds_contain_every_endpoint_and_are_sharp(self):
        high = [a.Counts(2, 1), a.Counts(), a.Counts(2)]
        low = [a.Counts(2), a.Counts(2, 2), a.Counts()]
        result = a.decomposition(high, low)
        endpoints = {"frequency": [], "within_mode": [], "equal_thirds": []}
        for missing_high, missing_low in product((0, 1), repeat=2):
            r_high = (F(1, 2), missing_high, 0)
            r_low = (0, 1, missing_low)
            q_high, q_low = (F(1, 2), 0, F(1, 2)), (F(1, 2), F(1, 2), 0)
            frequency = sum((q - u) * (r + s) / 2
                            for q, u, r, s in zip(q_high, q_low, r_high, r_low))
            within = sum((q + u) * (r - s) / 2
                         for q, u, r, s in zip(q_high, q_low, r_high, r_low))
            self.assertEqual(frequency + within, F(-1, 4))
            endpoints["frequency"].append(frequency)
            endpoints["within_mode"].append(within)
            endpoints["equal_thirds"].append(sum(r_high) / 3 - F(sum(r_low), 3))
        for key, values in endpoints.items():
            self.assertEqual(result[key], (min(values), max(values)))

    def test_mode_absent_from_both_arms_has_no_observed_contribution(self):
        result = a.decomposition([a.Counts(4), a.Counts(), a.Counts()],
                                 [a.Counts(4), a.Counts(), a.Counts()])
        self.assertEqual(result["frequency"], (0, 0))
        self.assertEqual(result["within_mode"], (0, 0))
        self.assertEqual(result["observed"], 0)
        self.assertEqual(result["equal_thirds"], (F(-2, 3), F(2, 3)))

    def test_exact_signflip_matches_enumeration_including_ties(self):
        for values in ([3, -1, 1, 0], [0, 0], [3, 2, 2]):
            observed = abs(sum(values))
            flips = list(product((-1, 1), repeat=len(values)))
            count = sum(abs(sum(x * sign for x, sign in zip(values, flip))) >= observed
                        for flip in flips)
            self.assertEqual(a.exact_signflip(values), F(count, len(flips)))

    def test_holm_preserves_monotonic_adjustment(self):
        self.assertEqual(a.holm({"b": F(2, 50), "a": F(1, 25), "c": F(1)}),
                         {"a": F(3, 25), "b": F(3, 25), "c": F(1)})

    def test_bootstrap_shares_task_indices_across_vectors(self):
        intervals = a.bootstrap({"first": ([0, 1], 1), "second": ([0, 2], 1)},
                                [(0, 0), (0, 1), (1, 1)])
        self.assertAlmostEqual(intervals["first"][0], 0.025)
        self.assertAlmostEqual(intervals["first"][1], 0.975)
        self.assertEqual(intervals["second"], tuple(2 * end for end in intervals["first"]))

    def test_synthetic_end_to_end_counts_omissions_and_output(self):
        with patch.object(a, "draws", side_effect=lambda n: [tuple(range(n))]):
            report = a.analyze(*a.load(synthetic_archive().__getitem__))
        self.assertEqual(report["archive_rollout_labels_reproduced"], 864)
        self.assertEqual(report["proxy_spot_equal_mode_histogram_seed_task_cells"], 72)
        self.assertEqual(report["contrasts"][a.WHOLE]["ci95"], (0.25, 0.25))
        self.assertEqual(report["contrasts"][f"omit_{a.SEEDS[0]}"]["rollouts_per_arm"], 192)
        self.assertEqual(len(report["by_task"]), 24)
        self.assertEqual(report["by_task"]["1"]["leave_one_task_out"]["observed"], F(1, 4))
        self.assertEqual(report["by_task"]["24"]["leave_one_task_out"]["ci95"], (0.25, 0.25))
        self.assertEqual(report["equal_seed_task_support"]["empty_arm_modes"], 0)
        self.assertTrue(all(row["observed"] == 0 for row in report["between_seed_changes"].values()))
        self.assertNotIn("fixture-", a.render(report))
        self.assertNotIn("FIXTURE_ONLY", a.render(report))


if __name__ == "__main__":
    unittest.main()
