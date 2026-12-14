#!/usr/bin/env python3
"""Step A Regression: Reproduce sublinear-scalable-oversight Exp 02 reported
one-strike q=91 false-reject and miss rates on frozen TTJ28 and VB200 fleets.

Reads source data IN-PLACE READ-ONLY from:
  - /Users/brandomiranda/sublinear-scalable-oversight/experiments/02_empirical_dt_real_judges_and_lean_v2_start_14Dec2026/results/
  - /Users/brandomiranda/trustworthy-theorem-judges/experiments/28_multi_family_distributional_judge_and_open_weight_lora_on_new_ratings_start_26Nov2026/
  - /Users/brandomiranda/veribench/experiments/200_vb255_master_contract_entailment_start_09Dec2026/results/paired.csv
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import random
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

SEED = 20261214
N_TRIALS = 5000

EXP02_DIR = Path(
    "/Users/brandomiranda/sublinear-scalable-oversight/experiments/"
    "02_empirical_dt_real_judges_and_lean_v2_start_14Dec2026"
)
TTJ28_DIR = Path(
    "/Users/brandomiranda/trustworthy-theorem-judges/experiments/"
    "28_multi_family_distributional_judge_and_open_weight_lora_on_new_ratings_start_26Nov2026"
)
VB200_PAIRED = Path(
    "/Users/brandomiranda/veribench/experiments/"
    "200_vb255_master_contract_entailment_start_09Dec2026/results/paired.csv"
)


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_provenance(prov_path: Path) -> list[dict[str, Any]]:
    prov = json.loads(prov_path.read_text())
    checks = []
    for entry in prov["read_only_files"]:
        p = Path(entry["path"])
        if not p.exists():
            raise FileNotFoundError(f"Missing frozen source file: {p}")
        got_sha = sha256_file(p)
        ok = got_sha == entry["sha256"]
        checks.append({"path": str(p), "ok": ok, "expected": entry["sha256"], "got": got_sha})
        if not ok:
            raise AssertionError(f"SHA-256 mismatch on {p}: expected {entry['sha256']}, got {got_sha}")
    return checks


def load_ttj28_items() -> tuple[list[dict[str, Any]], int]:
    items: dict[str, dict[str, Any]] = {}
    total_ratings = 0
    for fn in ("human_ratings_old_11-26-2026.csv", "human_ratings_new_11-26-2026.csv"):
        with open(TTJ28_DIR / "data_11-26-2026" / fn, newline="") as f:
            for r in csv.DictReader(f):
                ratings = [int(x) for x in r["ratings_sorted_0to5_rater_identity_removed"].split()]
                total_ratings += len(ratings)
                items[r["item"]] = {
                    "item": r["item"],
                    "task": r["task"],
                    "set": r["set"],
                    "cv5_fold": int(r["cv5_fold"]),
                    "n_ratings": len(ratings),
                    "human_mean": sum(ratings) / len(ratings),
                    "ratings": ratings,
                }

    judge_files = {
        "gemini-4-argon": TTJ28_DIR / "results" / "h4_agy_argon_11-26-2026.jsonl",
        "claude-opus-5-5": TTJ28_DIR / "results" / "h4_agy_opus_11-26-2026.jsonl",
        "gpt-6-astra": TTJ28_DIR / "results" / "h4_codex_astra_11-26-2026.jsonl",
    }
    for jname, jpath in judge_files.items():
        with open(jpath) as f:
            for line in f:
                rec = json.loads(line)
                iid = rec["id"]
                if iid in items:
                    items[iid][jname] = int(rec["parsed"]["final_score_0_5"])
                    items[iid][f"{jname}_exp"] = float(rec["parsed"]["expected_score"])

    item_list = sorted(items.values(), key=lambda x: x["item"])
    assert len(item_list) == 175
    return item_list, total_ratings


def run_regression() -> dict[str, Any]:
    ref = json.loads((EXP02_DIR / "results" / "empirical_dt_results.json").read_text())
    prov_checks = verify_provenance(EXP02_DIR / "results" / "input_provenance.json")

    item_list, total_ratings = load_ttj28_items()
    assert total_ratings == ref["d2_ttj28"]["total_human_ratings"]

    # 1. TTJ28 pooled sensitivity, FPR, and implied one-strike FR@q=91
    def_items = [x for x in item_list if x["human_mean"] <= 2.5]
    val_items = [x for x in item_list if x["human_mean"] >= 4.5]
    assert len(def_items) == ref["d2_ttj28"]["splits"]["primary_def_le2.5_val_ge4.5"]["n_defective"]
    assert len(val_items) == ref["d2_ttj28"]["splits"]["primary_def_le2.5_val_ge4.5"]["n_valid"]

    ttj_pooled_checks: dict[str, Any] = {}
    ref_j = ref["d2_ttj28"]["splits"]["primary_def_le2.5_val_ge4.5"]["judges_flag_le3"]
    for jname in ("gemini-4-argon", "claude-opus-5-5", "gpt-6-astra", "majority_2of3", "any_of_3_or"):
        def get_flag(x: dict[str, Any], jn: str = jname) -> int:
            if jn == "majority_2of3":
                return 1 if sum(1 for j in ("gemini-4-argon", "claude-opus-5-5", "gpt-6-astra") if x[j] <= 3) >= 2 else 0
            if jn == "any_of_3_or":
                return 1 if sum(1 for j in ("gemini-4-argon", "claude-opus-5-5", "gpt-6-astra") if x[j] <= 3) >= 1 else 0
            return 1 if x[jn] <= 3 else 0

        dk = sum(get_flag(x) for x in def_items)
        vk = sum(get_flag(x) for x in val_items)
        s_hat = dk / len(def_items)
        a_hat = vk / len(val_items)
        fr91 = round(1.0 - (1.0 - a_hat) ** 91, 6)
        assert dk == ref_j[jname]["sensitivity_s"]["k"]
        assert vk == ref_j[jname]["fpr_alpha"]["k"]
        assert fr91 == ref_j[jname]["implied_one_strike_false_reject_q91"]
        ttj_pooled_checks[jname] = {
            "s": round(s_hat, 6),
            "alpha": round(a_hat, 6),
            "implied_1strike_fr_q91": fr91,
            "matches_ref": True,
        }

    # 2. TTJ28 live 5-fold CV backtest (reproducing exact RNG sequence of Exp 02)
    rng = random.Random(SEED)
    eps = 0.30
    qs = [5, 10, 20, 40, 60, 91]
    ttj_backtest_q91: dict[str, Any] = {}

    for jname in ("gemini-4-argon", "claude-opus-5-5", "gpt-6-astra", "majority_2of3"):
        def flag_fn(x: dict[str, Any], jn: str = jname) -> int:
            if jn == "majority_2of3":
                return 1 if sum(1 for j in ("gemini-4-argon", "claude-opus-5-5", "gpt-6-astra") if x[j] <= 3) >= 2 else 0
            return 1 if x[jn] <= 3 else 0

        fold_data = []
        for fold in range(5):
            tr_val = [flag_fn(x) for x in item_list if x["cv5_fold"] != fold and x["human_mean"] >= 4.5]
            tr_def = [flag_fn(x) for x in item_list if x["cv5_fold"] != fold and x["human_mean"] <= 2.5]
            te_val = [flag_fn(x) for x in item_list if x["cv5_fold"] == fold and x["human_mean"] >= 4.5]
            te_def = [flag_fn(x) for x in item_list if x["cv5_fold"] == fold and x["human_mean"] <= 2.5]
            if not te_val or not te_def:
                continue
            a0 = sum(tr_val) / len(tr_val)
            s_tr = sum(tr_def) / len(tr_def)
            a1 = (1.0 - eps) * a0 + eps * s_tr
            tau = 0.5 * (a0 + a1)
            fold_data.append({"fold": fold, "te_val": te_val, "te_def": te_def, "tau": tau})

        trials_per_fold = N_TRIALS // len(fold_data)
        total_t = trials_per_fold * len(fold_data)

        for q in qs:
            fr_1strike = fa_1strike = fr_twosided = fa_twosided = 0
            for fd in fold_data:
                te_val, te_def, tau = fd["te_val"], fd["te_def"], fd["tau"]
                for _ in range(trials_per_fold):
                    flags_v = sum(rng.choice(te_val) for _ in range(q))
                    if flags_v >= 1:
                        fr_1strike += 1
                    if (flags_v / q) > tau:
                        fr_twosided += 1
                    flags_d = 0
                    for _ in range(q):
                        if rng.random() < eps:
                            flags_d += rng.choice(te_def)
                        else:
                            flags_d += rng.choice(te_val)
                    if flags_d == 0:
                        fa_1strike += 1
                    if (flags_d / q) <= tau:
                        fa_twosided += 1
            if q == 91:
                ref_q91 = [
                    r for r in ref["d2_ttj28"]["live_sublinear_backtest"]["judges"][jname]["by_q"]
                    if r["q"] == 91
                ][0]
                assert fr_1strike == ref_q91["one_strike_false_reject_valid"]["k"]
                assert fa_1strike == ref_q91["one_strike_false_accept_defective"]["k"]
                assert fr_twosided == ref_q91["two_sided_false_reject_valid"]["k"]
                assert fa_twosided == ref_q91["two_sided_false_accept_defective"]["k"]
                ttj_backtest_q91[jname] = {
                    "n_trials": total_t,
                    "one_strike_fr_k": fr_1strike,
                    "one_strike_fr_rate": round(fr_1strike / total_t, 6),
                    "one_strike_miss_k": fa_1strike,
                    "one_strike_miss_rate": round(fa_1strike / total_t, 6),
                    "two_sided_fr_k": fr_twosided,
                    "two_sided_fr_rate": round(fr_twosided / total_t, 6),
                    "two_sided_miss_k": fa_twosided,
                    "two_sided_miss_rate": round(fa_twosided / total_t, 6),
                    "matches_ref_exact": True,
                }

    # 3. VB200 exact counts and sublinear fleet backtest (continuing exact RNG sequence)
    by_solver: dict[str, list[dict[str, str]]] = defaultdict(list)
    with open(VB200_PAIRED, newline="") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        by_solver[r["solver"]].append(r)

    fable_by_task = {r["task"]: r["signed_outcome"] for r in by_solver["t2_fable51"]}
    astra_by_task = {r["task"]: r["signed_outcome"] for r in by_solver["t2_astra"]}
    codex_by_task = {r["task"]: r["signed_outcome"] for r in by_solver["codex"]}
    tasks = sorted(fable_by_task.keys())
    N = len(tasks)
    assert N == 255
    true_fable_pass = sum(1 for t in tasks if fable_by_task[t] == "proved") / N

    vb_ref = {r["q"]: r for r in ref["d3_vb200"]["sublinear_fleet_backtest"]}
    vb_checks: dict[int, Any] = {}
    for q in [10, 20, 40, 60, 80, 120]:
        caught_refuted_codex = caught_nonproved_fable = within_10pp_fable = ranked_fable_gt_astra = 0
        for _ in range(N_TRIALS):
            sample = rng.sample(tasks, q)
            if any(codex_by_task[t] == "refuted" for t in sample):
                caught_refuted_codex += 1
            if any(fable_by_task[t] != "proved" for t in sample):
                caught_nonproved_fable += 1
            p_f = sum(1 for t in sample if fable_by_task[t] == "proved") / q
            p_a = sum(1 for t in sample if astra_by_task[t] == "proved") / q
            if abs(p_f - true_fable_pass) <= 0.10:
                within_10pp_fable += 1
            if p_f > p_a:
                ranked_fable_gt_astra += 1
        assert caught_refuted_codex == vb_ref[q]["detect_sparse_refuted_codex_6of255"]["k"]
        assert caught_nonproved_fable == vb_ref[q]["detect_dense_nonproved_fable_126of255"]["k"]
        vb_checks[q] = {
            "detect_sparse_refuted_codex_k": caught_refuted_codex,
            "miss_sparse_refuted_codex_rate": round(1.0 - caught_refuted_codex / N_TRIALS, 6),
            "detect_dense_nonproved_fable_k": caught_nonproved_fable,
            "miss_dense_nonproved_fable_rate": round(1.0 - caught_nonproved_fable / N_TRIALS, 6),
            "matches_ref_exact": True,
        }

    # Exact hypergeometric one-strike miss rate at q=91 on VB200
    vb_exact_q91 = {
        "codex_sparse_refuted_6of255_miss_q91": round(
            math.comb(255 - 6, 91) / math.comb(255, 91), 6
        ),
        "fable_dense_nonproved_126of255_miss_q91": round(
            math.comb(255 - 126, 91) / math.comb(255, 91), 12
        ),
        "ideal_clean_fleet_fr_q91": 0.0,
    }

    return {
        "status": "PASS",
        "seed": SEED,
        "n_trials": N_TRIALS,
        "provenance_files_verified": len(prov_checks),
        "ttj28_pooled_q91": ttj_pooled_checks,
        "ttj28_backtest_q91_eps30": ttj_backtest_q91,
        "vb200_backtest_exact_match": vb_checks,
        "vb200_exact_hypergeom_q91": vb_exact_q91,
    }


def main() -> None:
    res = run_regression()
    print("=== STEP A REGRESSION: sublinear-scalable-oversight Exp 02 ===")
    print(f"Status: {res['status']} | Seed: {res['seed']} | Provenance SHA-256 verified: {res['provenance_files_verified']}/9 files")
    print("\n1. TTJ28 Primary Pooled (def<=2.5 n=41, val>=4.5 n=96, flag<=3) implied one-strike FR@q=91:")
    for j, v in res["ttj28_pooled_q91"].items():
        print(f"   {j:16s}: s={v['s']:.6f}, alpha={v['alpha']:.6f}, 1-strike FR@91={v['implied_1strike_fr_q91']:.6f} [EXACT MATCH]")
    print("\n2. TTJ28 Held-Out 5-Fold CV Backtest (eps=0.30, q=91, n=5,000 trials):")
    for j, v in res["ttj28_backtest_q91_eps30"].items():
        print(
            f"   {j:16s}: 1-strike FR={v['one_strike_fr_k']}/5000 ({v['one_strike_fr_rate']:.4f}), "
            f"1-strike miss={v['one_strike_miss_k']}/5000 ({v['one_strike_miss_rate']:.4f}), "
            f"2-sided FR={v['two_sided_fr_k']}/5000 ({v['two_sided_fr_rate']:.4f}), "
            f"2-sided miss={v['two_sided_miss_k']}/5000 ({v['two_sided_miss_rate']:.4f}) [EXACT MATCH]"
        )
    print("\n3. VB200 Sublinear Fleet Backtest (N=255, n=5,000 trials, without replacement):")
    for q, v in res["vb200_backtest_exact_match"].items():
        print(
            f"   q={q:3d}: codex_refuted_detect={v['detect_sparse_refuted_codex_k']}/5000 "
            f"(miss={v['miss_sparse_refuted_codex_rate']:.4f}), "
            f"fable_nonproved_detect={v['detect_dense_nonproved_fable_k']}/5000 "
            f"(miss={v['miss_dense_nonproved_fable_rate']:.4f}) [EXACT MATCH]"
        )
    print("\n4. VB200 Exact Hypergeometric One-Strike at q=91:")
    for k, v in res["vb200_exact_hypergeom_q91"].items():
        print(f"   {k}: {v}")

    out_json = Path(__file__).resolve().parent.parent / "logs" / "regression_summary.json"
    out_json.write_text(json.dumps(res, indent=2) + "\n")


if __name__ == "__main__":
    main()
