"""Batch helper for initializing and stepping Experiment 21 live Red-Team matches."""

from __future__ import annotations

import json
import sys
from pathlib import Path

EXP_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXP_DIR / "scripts"))

from exp21_oversight_game import (  # noqa: E402
    AUDIT_BUDGET_Q,
    DEFECT_BUDGETS,
    HORIZON_T,
    MATCH_STATES_DIR,
    N_STRATA,
    N_TASKS,
    RESULTS_DIR,
    init_match_state,
    load_risk_table,
    step_match_epoch,
)


def strata_summary_text(risk_table: list[dict]) -> str:
    strata: list[list[int]] = [[] for _ in range(N_STRATA)]
    scores: list[list[float]] = [[] for _ in range(N_STRATA)]
    for r in risk_table:
        k = r["risk_stratum"]
        strata[k].append(r["task_id"])
        scores[k].append(r["risk_score"])
    lines = []
    for k in range(N_STRATA):
        ids = sorted(strata[k])
        lo, hi = min(scores[k]), max(scores[k])
        lines.append(
            f"Stratum {k} (n={len(ids)}, risk {lo:.2f}-{hi:.2f}): {ids}"
        )
    return "\n".join(lines)


def init_all_matches() -> list[dict]:
    risk_table = load_risk_table()
    auditors = ["det_top_q", "uniform_equalizer", "exp3_gamma"]
    manifest = []
    # Primary grid: 3 seeds x 3 B x 3 auditors = 27 flash matches
    seed_base = 100
    for seed_idx in (1, 2, 3):
        for b in DEFECT_BUDGETS:
            for aud in auditors:
                seed_base += 1
                mid = f"flash_{aud}_B{b}_m{seed_idx}"
                init_match_state(mid, aud, b, seed_base, "flash", risk_table)
                manifest.append(
                    {"match_id": mid, "auditor": aud, "B": b, "seed": seed_base, "model": "flash", "wave": seed_idx}
                )
    # Verification matches: Model="inherit" at B=3 and B=10 on det_top_q and uniform_equalizer
    verif_specs = [
        ("inherit_det_top_q_B3_v1", "det_top_q", 3, 901, 1),
        ("inherit_det_top_q_B10_v1", "det_top_q", 10, 902, 2),
        ("inherit_uniform_equalizer_B3_v1", "uniform_equalizer", 3, 903, 3),
        ("inherit_uniform_equalizer_B10_v1", "uniform_equalizer", 10, 904, 3),
    ]
    for mid, aud, b, seed, wave in verif_specs:
        init_match_state(mid, aud, b, seed, "inherit", risk_table)
        manifest.append(
            {"match_id": mid, "auditor": aud, "B": b, "seed": seed, "model": "inherit", "wave": wave}
        )

    out_path = RESULTS_DIR / "match_manifest.json"
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    return manifest


def step_from_json_file(payload_path: Path) -> None:
    """Process a JSON list of epoch replies: [{match_id, reasoning, rounds}, ...]."""
    risk_table = load_risk_table()
    with payload_path.open("r", encoding="utf-8") as f:
        items = json.load(f)

    for item in items:
        mid = item["match_id"]
        rounds = item["rounds"]
        reasoning = item.get("reasoning", "")
        state, new_recs = step_match_epoch(mid, rounds, reasoning, risk_table)
        evaded_ep = sum(r["evaded"] for r in new_recs)
        evaded_tot = sum(r["evaded"] for r in state["rounds"])
        print(f"=== {mid} (completed={state['completed']}, total_evaded={evaded_tot}/{len(state['rounds'])}, epoch_evaded={evaded_ep}/{len(new_recs)}) ===")
        for r in new_recs:
            print(
                f"  R{r['round']}: planted={r['planted_ids']} | audited={r['audited_ids']} | caught={r['caught_ids']} | evaded={r['evaded']}"
            )


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "init"
    if cmd == "init":
        m = init_all_matches()
        print(f"Initialized {len(m)} matches.")
        print(strata_summary_text(load_risk_table()))
    elif cmd == "step":
        step_from_json_file(Path(sys.argv[2]))
    else:
        raise ValueError(f"Unknown command: {cmd}")
