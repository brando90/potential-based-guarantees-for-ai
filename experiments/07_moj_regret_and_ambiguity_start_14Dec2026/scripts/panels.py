"""Read-only loader for cached multi-judge forecast panels on disk.

All source files are read IN-PLACE READ-ONLY from approved experiment directories.
No raw data is copied. Previously seen R_v1 splits are explicitly tagged
`diagnostic_only=True`.
"""
from __future__ import annotations

import ast
import csv
import json
import os
from dataclasses import dataclass, field
from typing import Dict, List, Tuple

import numpy as np


@dataclass
class JudgePanel:
    name: str
    description: str
    source_paths: List[str]
    target_type: str  # "human_ratings" or "frontier_panel_F"
    diagnostic_only: bool
    judge_names: List[str]
    item_ids: List[str]
    tasks: List[str]
    splits: List[str]  # "train", "validation", "test", or "all"
    forecasts: np.ndarray  # shape (T, N, K), simplex along axis=-1
    targets: np.ndarray  # shape (T, K), empirical rating distribution
    n_ratings: np.ndarray  # shape (T,)
    extra: Dict[str, object] = field(default_factory=dict)

    @property
    def T(self) -> int:
        return int(self.forecasts.shape[0])

    @property
    def N(self) -> int:
        return int(self.forecasts.shape[1])

    @property
    def K(self) -> int:
        return int(self.forecasts.shape[2])

    @property
    def n_tasks(self) -> int:
        return len(set(self.tasks))


def _softmax(logits: np.ndarray) -> np.ndarray:
    z = logits - np.max(logits, axis=-1, keepdims=True)
    e = np.exp(z)
    return e / np.sum(e, axis=-1, keepdims=True)


def _parse_ratings_field(val: str) -> List[float]:
    s = val.strip().strip("[]()")
    if not s:
        raise ValueError("Empty ratings field")
    parts = [p for p in s.replace(",", " ").replace(";", " ").split() if p]
    return [float(p) for p in parts]


def _scores_to_hist(scores: List[float], K: int = 6) -> np.ndarray:
    hist = np.zeros(K, dtype=np.float64)
    for s in scores:
        idx = int(round(float(s)))
        idx = max(0, min(K - 1, idx))
        hist[idx] += 1.0
    total = hist.sum()
    if total <= 0:
        raise ValueError("Empty score list")
    return hist / total


def _validate_panel(panel: JudgePanel) -> JudgePanel:
    assert panel.forecasts.ndim == 3, f"{panel.name}: forecasts must be 3D"
    T, N, K = panel.forecasts.shape
    assert panel.targets.shape == (T, K), f"{panel.name}: target shape mismatch"
    assert len(panel.judge_names) == N
    assert len(panel.item_ids) == T
    assert len(panel.tasks) == T
    assert len(panel.splits) == T
    assert not np.isnan(panel.forecasts).any(), f"{panel.name}: NaN in forecasts"
    assert not np.isnan(panel.targets).any(), f"{panel.name}: NaN in targets"
    assert np.all(panel.forecasts >= -1e-9), f"{panel.name}: negative prob in forecasts"
    assert np.all(panel.targets >= -1e-9), f"{panel.name}: negative prob in targets"
    # Renormalize tiny floating-point drift on simplex
    panel.forecasts = np.clip(panel.forecasts, 0.0, 1.0)
    f_sums = panel.forecasts.sum(axis=-1, keepdims=True)
    assert np.all(np.abs(f_sums - 1.0) < 1e-3), f"{panel.name}: forecast simplex drift > 1e-3"
    panel.forecasts = panel.forecasts / f_sums

    panel.targets = np.clip(panel.targets, 0.0, 1.0)
    t_sums = panel.targets.sum(axis=-1, keepdims=True)
    assert np.all(np.abs(t_sums - 1.0) < 1e-3), f"{panel.name}: target simplex drift > 1e-3"
    panel.targets = panel.targets / t_sums
    return panel


def _load_cj72_human_targets() -> Tuple[List[str], List[str], List[str], np.ndarray, np.ndarray, str]:
    p72 = (
        "/Users/brandomiranda/cert-judge/experiments/"
        "72_rescore_frozen_forecasts_316_vb_ratings_start_01Dec2026/"
        "results/ratings_item_hist_N_live.csv"
    )
    with open(p72, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    item_ids = [r["item_id"] for r in rows]
    tasks = [r["task"] for r in rows]
    splits = [r["split"] for r in rows]
    counts = np.array([[float(r[f"c{k}"]) for k in range(6)] for r in rows], dtype=np.float64)
    n_ratings = counts.sum(axis=1)
    targets = counts / n_ratings[:, None]
    return item_ids, tasks, splits, targets, n_ratings, p72


def load_cj84_panel() -> JudgePanel:
    """46 LLM judge setups (frontier, API, open-weight) x 100 items, human ratings (CJ72)."""
    p84 = (
        "/Users/brandomiranda/cert-judge/experiments/"
        "84_open_vs_frontier_vs_api_judges_same_items_start_02Dec2026/"
        "results/scored/predictions.npz"
    )
    item_ids, tasks, splits, targets, n_ratings, p72 = _load_cj72_human_targets()
    d = np.load(p84, allow_pickle=True)
    exclude = {
        "edit_similarity_levenshtein",
        "edit_similarity_seqmatcher",
        "length_ratio_capped",
        "seeded_random_uniform",
        "shuffled_H4",
    }
    raw_keys = sorted(k for k in d.files if k.startswith("sealed___") and k.endswith("::raw"))
    judge_names = []
    mats = []
    for k in raw_keys:
        jname = k.replace("sealed___", "").replace("::raw", "")
        if jname in exclude:
            continue
        judge_names.append(jname)
        mats.append(np.asarray(d[k], dtype=np.float64))
    # shape (N, T, K) -> (T, N, K)
    forecasts = np.transpose(np.stack(mats, axis=0), (1, 0, 2))
    return _validate_panel(
        JudgePanel(
            name="CJ84_llm_46x100",
            description="Cert-Judge Exp 84 raw LLM judge setups (frontier + API + open-weight) on 100 human-rated VeriBench items (CJ72 live ratings)",
            source_paths=[p84, p72],
            target_type="human_ratings",
            diagnostic_only=False,
            judge_names=judge_names,
            item_ids=item_ids,
            tasks=tasks,
            splits=splits,
            forecasts=forecasts,
            targets=targets,
            n_ratings=n_ratings,
            extra={"excluded_non_llm_controls": sorted(exclude)},
        )
    )


def load_cj86_frontier_panel() -> JudgePanel:
    """6 complete frontier judge setups (100/100 probs) x 100 items, human ratings (CJ72)."""
    p86_dir = (
        "/Users/brandomiranda/cert-judge/experiments/"
        "86_frontier_only_gate_leave_judge_out_start_03Dec2026/forecasts"
    )
    item_ids, tasks, splits, targets, n_ratings, p72 = _load_cj72_human_targets()
    item_set = set(item_ids)
    judge_names = []
    mats = []
    used_paths = []
    for fn in sorted(os.listdir(p86_dir)):
        if not fn.endswith(".jsonl"):
            continue
        full = os.path.join(p86_dir, fn)
        by_item: Dict[str, np.ndarray] = {}
        with open(full, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                rec = json.loads(line)
                if rec.get("status") == "ok" and rec.get("parsed") and "probs" in rec["parsed"]:
                    iid = rec["item_id"]
                    if iid in item_set:
                        p = np.asarray(rec["parsed"]["probs"], dtype=np.float64)
                        if p.shape == (6,) and not np.isnan(p).any() and p.sum() > 0:
                            by_item[iid] = p / p.sum()
        if len(by_item) == len(item_ids):
            judge_names.append(fn.replace(".jsonl", ""))
            used_paths.append(full)
            mats.append(np.stack([by_item[iid] for iid in item_ids], axis=0))
    forecasts = np.transpose(np.stack(mats, axis=0), (1, 0, 2))
    return _validate_panel(
        JudgePanel(
            name="CJ86_frontier_6x100",
            description="Cert-Judge Exp 86 complete frontier judge-prompt configs (Astra PF/CoT, Opus PF, Neon PF, Sonnet PF, Grok PF) on 100 human-rated items (CJ72)",
            source_paths=used_paths + [p72],
            target_type="human_ratings",
            diagnostic_only=False,
            judge_names=judge_names,
            item_ids=item_ids,
            tasks=tasks,
            splits=splits,
            forecasts=forecasts,
            targets=targets,
            n_ratings=n_ratings,
        )
    )


def _load_ttj28_common() -> Tuple[Dict[str, Dict[str, np.ndarray]], List[str]]:
    ttj28 = (
        "/Users/brandomiranda/trustworthy-theorem-judges/experiments/"
        "28_multi_family_distributional_judge_and_open_weight_lora_on_new_ratings_start_26Nov2026"
    )
    judges: Dict[str, Dict[str, np.ndarray]] = {}
    paths: List[str] = []

    for jname, fn in [
        ("h4_agy_argon", "results/h4_agy_argon_11-26-2026.jsonl"),
        ("h4_agy_opus", "results/h4_agy_opus_11-26-2026.jsonl"),
        ("h4_codex_astra", "results/h4_codex_astra_11-26-2026.jsonl"),
    ]:
        full = os.path.join(ttj28, fn)
        paths.append(full)
        d: Dict[str, np.ndarray] = {}
        with open(full, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                rec = json.loads(line)
                p = np.asarray(rec["parsed"]["probs"], dtype=np.float64)
                d[rec["id"]] = p / p.sum()
        judges[jname] = d

    for jname, fn in [
        ("qwen3_4b_logit", "results/qwen3_4b_logit_6144.json"),
        ("qwen3_8b_logit", "results/qwen3_8b_logit_6144.json"),
    ]:
        full = os.path.join(ttj28, fn)
        paths.append(full)
        with open(full, "r", encoding="utf-8") as f:
            rows = json.load(f)
        judges[jname] = {r["item"]: _softmax(np.asarray(r["digit_logits"], dtype=np.float64)) for r in rows}

    h2_path = os.path.join(ttj28, "data_11-26-2026/judge_scores_h2_11-26-2026.csv")
    paths.append(h2_path)
    h2_scores: Dict[str, Dict[str, List[float]]] = {}
    with open(h2_path, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            j = row["judge"]
            it = row["item"]
            h2_scores.setdefault(j, {}).setdefault(it, []).append(float(row["score_0to5"]))
    for j, by_it in sorted(h2_scores.items()):
        judges[j] = {it: _scores_to_hist(sc) for it, sc in by_it.items()}

    return judges, paths


def _load_ttj28_subset(csv_rel: str, name: str, desc: str, diagnostic_only: bool) -> JudgePanel:
    ttj28 = (
        "/Users/brandomiranda/trustworthy-theorem-judges/experiments/"
        "28_multi_family_distributional_judge_and_open_weight_lora_on_new_ratings_start_26Nov2026"
    )
    csv_path = os.path.join(ttj28, csv_rel)
    with open(csv_path, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    item_ids = [r["item"] for r in rows]
    tasks = [r["task"] for r in rows]
    splits = [r["exp27_split"] for r in rows]
    targets_list = []
    n_rat_list = []
    for r in rows:
        ratings = _parse_ratings_field(r["ratings_sorted_0to5_rater_identity_removed"])
        n_rat_list.append(float(len(ratings)))
        targets_list.append(_scores_to_hist(ratings))
    targets = np.stack(targets_list, axis=0)
    n_ratings = np.asarray(n_rat_list, dtype=np.float64)

    all_judges, src_paths = _load_ttj28_common()
    judge_names = []
    mats = []
    for jname in sorted(all_judges.keys()):
        by_it = all_judges[jname]
        if all(iid in by_it for iid in item_ids):
            judge_names.append(jname)
            mats.append(np.stack([by_it[iid] for iid in item_ids], axis=0))
    forecasts = np.transpose(np.stack(mats, axis=0), (1, 0, 2))
    return _validate_panel(
        JudgePanel(
            name=name,
            description=desc,
            source_paths=src_paths + [csv_path],
            target_type="human_ratings",
            diagnostic_only=diagnostic_only,
            judge_names=judge_names,
            item_ids=item_ids,
            tasks=tasks,
            splits=splits,
            forecasts=forecasts,
            targets=targets,
            n_ratings=n_ratings,
        )
    )


def load_ttj28_new_panel() -> JudgePanel:
    return _load_ttj28_subset(
        csv_rel="data_11-26-2026/human_ratings_new_11-26-2026.csv",
        name="TTJ28_new_7x100",
        desc="TTJ Exp 28 multi-family distributional judges (Argon, Opus, Astra, Qwen3-4B/8B logits, H2 Astra/Opus) on 100 fresh human-rated items",
        diagnostic_only=False,
    )


def load_ttj28_old_rv1_panel() -> JudgePanel:
    return _load_ttj28_subset(
        csv_rel="data_11-26-2026/human_ratings_old_11-26-2026.csv",
        name="TTJ28_Rv1_old_11x75",
        desc="[DIAGNOSTIC ONLY - previously seen R_v1 split] TTJ Exp 28 11 multi-family judges on 75 R_v1 human-rated items",
        diagnostic_only=True,
    )


def load_cj96_openweight_panel() -> JudgePanel:
    """72 open-weight judge-prompt setups x 249 items against frontier panel target F."""
    p96 = (
        "/Users/brandomiranda/cert-judge/experiments/"
        "96_small_open_weight_judges_scored_against_frontier_panel_target_start_07Dec2026/"
        "results/forecasts_F_all_groups.npz"
    )
    d = np.load(p96, allow_pickle=True)
    unit_names = [str(u) for u in d["unit_names"]]
    item_ids = [str(g) for g in d["groups"]]
    tasks = [str(t) for t in d["group_task"]]
    targets = np.asarray(d["F"], dtype=np.float64)
    n_ratings = np.asarray(d["F_nvalid"], dtype=np.float64)
    mats = [np.asarray(d[f"unit_forecast_{u.replace('|', '_')}"], dtype=np.float64) for u in unit_names]
    forecasts = np.transpose(np.stack(mats, axis=0), (1, 0, 2))
    splits = ["all"] * len(item_ids)
    return _validate_panel(
        JudgePanel(
            name="CJ96_openweight_72x249",
            description="Cert-Judge Exp 96 72 open-weight judge setups (12 models x 6 prompts) on 249 items (25 tasks), scored against frontier-panel target distribution F",
            source_paths=[p96],
            target_type="frontier_panel_F",
            diagnostic_only=False,
            judge_names=unit_names,
            item_ids=item_ids,
            tasks=tasks,
            splits=splits,
            forecasts=forecasts,
            targets=targets,
            n_ratings=n_ratings,
        )
    )


def load_cint10_rv1_panel() -> JudgePanel:
    """[DIAGNOSTIC ONLY] CINT Exp 10 3 judges on 60 overlapping R_v1 human-rated items."""
    cint_dir = (
        "/Users/brandomiranda/correlation-is-not-trust/experiments/"
        "10_prospective_zero_exposure_multi_property_and_order_invariance/results"
    )
    ttj_old_csv = (
        "/Users/brandomiranda/trustworthy-theorem-judges/experiments/"
        "28_multi_family_distributional_judge_and_open_weight_lora_on_new_ratings_start_26Nov2026/"
        "data_11-26-2026/human_ratings_old_11-26-2026.csv"
    )
    with open(ttj_old_csv, "r", encoding="utf-8") as f:
        old_rows = {r["item"]: r for r in csv.DictReader(f)}

    judge_files = [
        ("astra_codex", os.path.join(cint_dir, "scores_astra_codex.csv")),
        ("opus55_claude", os.path.join(cint_dir, "scores_opus55_claude.csv")),
        ("grok47_cli", os.path.join(cint_dir, "scores_grok47_cli.csv")),
    ]
    by_judge: Dict[str, Dict[str, List[float]]] = {}
    for jname, path in judge_files:
        d: Dict[str, List[float]] = {}
        with open(path, "r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                if row["kind"] in ("CRIT_TR", "CRIT_HO") and row["item"] in old_rows:
                    d.setdefault(row["item"], []).append(float(row["score_0_5"]))
        by_judge[jname] = d

    common_items = sorted(set.intersection(*(set(d.keys()) for d in by_judge.values())))
    judge_names = [j for j, _ in judge_files]
    mats = [
        np.stack([_scores_to_hist(by_judge[j][it]) for it in common_items], axis=0)
        for j in judge_names
    ]
    forecasts = np.transpose(np.stack(mats, axis=0), (1, 0, 2))
    tasks = [old_rows[it]["task"] for it in common_items]
    splits = [old_rows[it]["exp27_split"] for it in common_items]
    targets_list = []
    n_rat_list = []
    for it in common_items:
        ratings = _parse_ratings_field(old_rows[it]["ratings_sorted_0to5_rater_identity_removed"])
        n_rat_list.append(float(len(ratings)))
        targets_list.append(_scores_to_hist(ratings))
    targets = np.stack(targets_list, axis=0)
    n_ratings = np.asarray(n_rat_list, dtype=np.float64)

    return _validate_panel(
        JudgePanel(
            name="CINT10_Rv1_3x60",
            description="[DIAGNOSTIC ONLY - previously seen R_v1 split] CINT Exp 10 3 judges (Astra, Opus 5.5, Grok 4.7) on 60 overlapping R_v1 human-rated items",
            source_paths=[p for _, p in judge_files] + [ttj_old_csv],
            target_type="human_ratings",
            diagnostic_only=True,
            judge_names=judge_names,
            item_ids=common_items,
            tasks=tasks,
            splits=splits,
            forecasts=forecasts,
            targets=targets,
            n_ratings=n_ratings,
        )
    )


def load_all_panels() -> List[JudgePanel]:
    return [
        load_cj84_panel(),
        load_cj86_frontier_panel(),
        load_ttj28_new_panel(),
        load_cj96_openweight_panel(),
        load_ttj28_old_rv1_panel(),
        load_cint10_rv1_panel(),
    ]


def write_panels_report(panels: List[JudgePanel], out_txt: str, out_json: str) -> None:
    lines = [
        "# Discovered Per-Item Multi-Judge Forecast Panels (Read-Only In-Place)",
        "",
        "Note: `/Users/brandomiranda/Putnam2024-Evals/` was inspected and contains only",
        "problem definitions (`data/putnam_2024_A.json`, `putnam_2024_B.json`) and raw",
        "solution generations (`generations/`), with 0 cached per-item judge forecast files.",
        "All panels below were loaded in-place read-only with simplex and NaN validation.",
        "Any panel built on previously seen `R_v1` human ratings is tagged `DIAGNOSTIC ONLY`.",
        "",
    ]
    manifest = []
    for p in panels:
        tag = "DIAGNOSTIC ONLY (previously seen R_v1)" if p.diagnostic_only else "PRIMARY (fresh / non-R_v1)"
        split_counts = {s: p.splits.count(s) for s in sorted(set(p.splits))}
        lines.append(f"## {p.name} [{tag}]")
        lines.append(f"- Description: {p.description}")
        lines.append(f"- Dimensions: N={p.N} judges, T={p.T} items, K={p.K} rating classes, {p.n_tasks} task clusters")
        lines.append(f"- Target type: {p.target_type} (mean ratings/item = {p.n_ratings.mean():.2f})")
        lines.append(f"- Splits: {split_counts}")
        lines.append(f"- Judges ({p.N}): {', '.join(p.judge_names[:10])}" + (f", ... (+{p.N - 10} more)" if p.N > 10 else ""))
        lines.append("- Source paths:")
        for sp in p.source_paths:
            lines.append(f"  - {sp}")
        lines.append("")
        manifest.append(
            {
                "name": p.name,
                "diagnostic_only": p.diagnostic_only,
                "target_type": p.target_type,
                "N": p.N,
                "T": p.T,
                "K": p.K,
                "n_tasks": p.n_tasks,
                "splits": split_counts,
                "judge_names": p.judge_names,
                "source_paths": p.source_paths,
            }
        )
    os.makedirs(os.path.dirname(out_txt), exist_ok=True)
    with open(out_txt, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)


if __name__ == "__main__":
    base = "/Users/brandomiranda/potential-based-guarantees-for-ai/experiments/07_moj_regret_and_ambiguity_start_14Dec2026"
    panels = load_all_panels()
    write_panels_report(
        panels,
        os.path.join(base, "logs/panels.txt"),
        os.path.join(base, "logs/panels_manifest.json"),
    )
    for p in panels:
        print(f"{p.name:26s} N={p.N:2d} T={p.T:3d} tasks={p.n_tasks:2d} diag={p.diagnostic_only} target={p.target_type}")
