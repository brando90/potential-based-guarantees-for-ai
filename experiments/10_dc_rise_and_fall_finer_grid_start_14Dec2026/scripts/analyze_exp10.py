"""Analyze Experiment 10 trajectories, evaluate gates (a)-(d), and generate gridded figures."""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import spearmanr

from exp10_core import DEFAULT_CONFIG, EXP_ROOT, save_json, write_csv


def load_csv(path: Path) -> List[dict]:
    with path.open() as f:
        return list(csv.DictReader(f))


def interpolate_qstar(qs: np.ndarray, leads: np.ndarray) -> float:
    """Linear interpolation of sign change of lead(q) from <=0 to >=0 across ordered qs.

    leads: 1D array of shape (len(qs),).
    Returns NaN if no crossing from <=0 to >=0 exists.
    """
    for i in range(len(qs) - 1):
        y0, y1 = float(leads[i]), float(leads[i + 1])
        if y0 <= 0.0 <= y1 and y1 > y0:
            frac = (0.0 - y0) / (y1 - y0)
            return float(qs[i] + frac * (qs[i + 1] - qs[i]))
    # Fallback: if there's any sign change (even descending, unlikely)
    return float("nan")


def interpolate_qstar_batch(qs: np.ndarray, leads_batch: np.ndarray) -> np.ndarray:
    """Vectorized q* interpolation for leads_batch of shape (B, Q)."""
    B, Q = leads_batch.shape
    out = np.full(B, np.nan, dtype=float)
    found = np.zeros(B, dtype=bool)
    for i in range(Q - 1):
        y0 = leads_batch[:, i]
        y1 = leads_batch[:, i + 1]
        cond = (~found) & (y0 <= 0.0) & (y1 >= 0.0) & (y1 > y0)
        if np.any(cond):
            frac = (0.0 - y0[cond]) / (y1[cond] - y0[cond])
            out[cond] = qs[i] + frac * (qs[i + 1] - qs[i])
            found[cond] = True
    return out


def ci95(point: float, samples: np.ndarray) -> dict:
    valid = samples[np.isfinite(samples)]
    if len(valid) == 0:
        return {"estimate": float(point), "lo": None, "hi": None, "n_valid_draws": 0}
    lo, hi = np.quantile(valid, [0.025, 0.975])
    return {
        "estimate": float(point),
        "lo": float(lo),
        "hi": float(hi),
        "n_valid_draws": int(len(valid)),
    }


def analyze_contrast(
    lead_acc: np.ndarray,
    lead_bits: np.ndarray,
    widths: List[int],
    mixtures: np.ndarray,
    steps: np.ndarray,
    draws: np.ndarray,
    label: str,
) -> dict:
    """Evaluate all trajectory summaries and gates (a)-(d) for one contrast definition.

    lead_acc, lead_bits: shape (S, W, Q, T)
    draws: shape (B, S) integer indices in [0, S)
    """
    S, W, Q, T = lead_acc.shape
    B = draws.shape[0]
    q01_idx = int(np.argmin(np.abs(mixtures - 0.1)))
    q09_idx = int(np.argmin(np.abs(mixtures - 0.9)))
    assert abs(mixtures[q01_idx] - 0.1) < 1e-9 and abs(mixtures[q09_idx] - 0.9) < 1e-9

    # Alignment half-contrast A(t) = 0.5 * (lead(0.9, t) - lead(0.1, t))
    # Structure offset S(t) = 0.5 * (lead(0.9, t) + lead(0.1, t))
    A_acc = 0.5 * (lead_acc[:, :, q09_idx, :] - lead_acc[:, :, q01_idx, :])  # (S, W, T)
    S_acc = 0.5 * (lead_acc[:, :, q09_idx, :] + lead_acc[:, :, q01_idx, :])
    A_bits = 0.5 * (lead_bits[:, :, q09_idx, :] - lead_bits[:, :, q01_idx, :])
    S_bits = 0.5 * (lead_bits[:, :, q09_idx, :] + lead_bits[:, :, q01_idx, :])

    # Mean across seeds: (W, T)
    mean_A_acc = A_acc.mean(axis=0)
    mean_S_acc = S_acc.mean(axis=0)
    mean_A_bits = A_bits.mean(axis=0)
    mean_S_bits = S_bits.mean(axis=0)
    mean_lead_acc = lead_acc.mean(axis=0)  # (W, Q, T)
    mean_lead_bits = lead_bits.mean(axis=0)

    # Bootstrap mean trajectories: (B, W, T)
    boot_A_acc = A_acc[draws].mean(axis=1)
    boot_A_bits = A_bits[draws].mean(axis=1)

    t_last_idx = T - 1
    t_3000_idx = int(np.argmin(np.abs(steps - 3000)))

    per_width = {}
    tstar_acc_pt = []
    tstar_bits_pt = []
    boot_tstar_acc_all = np.zeros((B, W), dtype=float)
    boot_tstar_bits_all = np.zeros((B, W), dtype=float)

    traj_rows = []
    qstar_acc_curves = {}
    qstar_bits_curves = {}

    for wi, w in enumerate(widths):
        # Point peak times
        idx_acc = int(np.argmax(mean_A_acc[wi]))
        idx_bits = int(np.argmax(mean_A_bits[wi]))
        t_acc = int(steps[idx_acc])
        t_bits = int(steps[idx_bits])
        tstar_acc_pt.append(t_acc)
        tstar_bits_pt.append(t_bits)

        # Bootstrap peak times
        b_idx_acc = np.argmax(boot_A_acc[:, wi, :], axis=1)
        b_idx_bits = np.argmax(boot_A_bits[:, wi, :], axis=1)
        b_t_acc = steps[b_idx_acc].astype(float)
        b_t_bits = steps[b_idx_bits].astype(float)
        boot_tstar_acc_all[:, wi] = b_t_acc
        boot_tstar_bits_all[:, wi] = b_t_bits

        # Per-seed peak times
        seed_t_acc = [int(steps[int(np.argmax(A_acc[si, wi]))]) for si in range(S)]
        seed_t_bits = [int(steps[int(np.argmax(A_bits[si, wi]))]) for si in range(S)]

        # Peak heights and late values
        peak_acc_val = float(mean_A_acc[wi, idx_acc])
        late_acc_val = float(mean_A_acc[wi, t_last_idx])
        drop_acc_val = peak_acc_val - late_acc_val
        b_peak_acc = boot_A_acc[np.arange(B), wi, b_idx_acc]
        b_late_acc = boot_A_acc[:, wi, t_last_idx]
        b_drop_acc = b_peak_acc - b_late_acc

        peak_bits_val = float(mean_A_bits[wi, idx_bits])
        late_bits_val = float(mean_A_bits[wi, t_last_idx])
        drop_bits_val = peak_bits_val - late_bits_val
        b_peak_bits = boot_A_bits[np.arange(B), wi, b_idx_bits]
        b_late_bits = boot_A_bits[:, wi, t_last_idx]
        b_drop_bits = b_peak_bits - b_late_bits

        # q*(t) curves (accuracy and bits)
        q_acc_pt = np.array([interpolate_qstar(mixtures, mean_lead_acc[wi, :, ti]) for ti in range(T)])
        q_bits_pt = np.array([interpolate_qstar(mixtures, mean_lead_bits[wi, :, ti]) for ti in range(T)])
        qstar_acc_curves[w] = q_acc_pt
        qstar_bits_curves[w] = q_bits_pt

        # Bootstrap q* at peak (fixed peak step idx_acc, and bootstrap-adaptive peak step b_idx_acc) and at late (6000, 3000)
        boot_lead_acc_w = lead_acc[:, wi, :, :][draws].mean(axis=1)  # (B, Q, T)
        b_qstar_peak_fixed = interpolate_qstar_batch(mixtures, boot_lead_acc_w[:, :, idx_acc])
        b_qstar_peak_adapt = interpolate_qstar_batch(
            mixtures, boot_lead_acc_w[np.arange(B), :, b_idx_acc]
        )
        b_qstar_6000 = interpolate_qstar_batch(mixtures, boot_lead_acc_w[:, :, t_last_idx])
        b_qstar_3000 = interpolate_qstar_batch(mixtures, boot_lead_acc_w[:, :, t_3000_idx])

        boot_lead_bits_w = lead_bits[:, wi, :, :][draws].mean(axis=1)
        b_qstar_bits_peak = interpolate_qstar_batch(mixtures, boot_lead_bits_w[:, :, idx_bits])
        b_qstar_bits_6000 = interpolate_qstar_batch(mixtures, boot_lead_bits_w[:, :, t_last_idx])

        # Min positive A_bits for t >= 100
        min_A_bits_pos = float(mean_A_bits[wi, 1:].min())
        min_A_bits_step = int(steps[1 + int(np.argmin(mean_A_bits[wi, 1:]))])

        per_width[str(w)] = {
            "tstar_acc": ci95(t_acc, b_t_acc),
            "tstar_acc_per_seed": seed_t_acc,
            "A_acc_peak": ci95(peak_acc_val, b_peak_acc),
            "A_acc_3000": ci95(float(mean_A_acc[wi, t_3000_idx]), boot_A_acc[:, wi, t_3000_idx]),
            "A_acc_6000": ci95(late_acc_val, b_late_acc),
            "A_acc_drop_peak_to_6000": ci95(drop_acc_val, b_drop_acc),
            "tstar_bits": ci95(t_bits, b_t_bits),
            "tstar_bits_per_seed": seed_t_bits,
            "A_bits_peak": ci95(peak_bits_val, b_peak_bits),
            "A_bits_3000": ci95(float(mean_A_bits[wi, t_3000_idx]), boot_A_bits[:, wi, t_3000_idx]),
            "A_bits_6000": ci95(late_bits_val, b_late_bits),
            "A_bits_drop_peak_to_6000": ci95(drop_bits_val, b_drop_bits),
            "A_bits_min_t_ge_100": {"value": min_A_bits_pos, "step": min_A_bits_step},
            "tstar_acc_minus_bits": ci95(float(t_acc - t_bits), b_t_acc - b_t_bits),
            "qstar_acc_at_peak": ci95(float(q_acc_pt[idx_acc]), b_qstar_peak_fixed),
            "qstar_acc_at_peak_adaptive_ci": ci95(float(q_acc_pt[idx_acc]), b_qstar_peak_adapt),
            "qstar_acc_at_3000": ci95(float(q_acc_pt[t_3000_idx]), b_qstar_3000),
            "qstar_acc_at_6000": ci95(float(q_acc_pt[t_last_idx]), b_qstar_6000),
            "qstar_bits_at_peak": ci95(float(q_bits_pt[idx_bits]), b_qstar_bits_peak),
            "qstar_bits_at_6000": ci95(float(q_bits_pt[t_last_idx]), b_qstar_bits_6000),
        }

        # Trajectory CSV rows
        a_acc_lo, a_acc_hi = np.quantile(boot_A_acc[:, wi, :], [0.025, 0.975], axis=0)
        a_bits_lo, a_bits_hi = np.quantile(boot_A_bits[:, wi, :], [0.025, 0.975], axis=0)
        for ti, step in enumerate(steps):
            traj_rows.append(
                {
                    "contrast": label,
                    "width": w,
                    "step": int(step),
                    "A_acc_mean": round(float(mean_A_acc[wi, ti]), 6),
                    "A_acc_lo": round(float(a_acc_lo[ti]), 6),
                    "A_acc_hi": round(float(a_acc_hi[ti]), 6),
                    "S_acc_mean": round(float(mean_S_acc[wi, ti]), 6),
                    "A_bits_mean": round(float(mean_A_bits[wi, ti]), 6),
                    "A_bits_lo": round(float(a_bits_lo[ti]), 6),
                    "A_bits_hi": round(float(a_bits_hi[ti]), 6),
                    "S_bits_mean": round(float(mean_S_bits[wi, ti]), 6),
                    "qstar_acc": None if np.isnan(q_acc_pt[ti]) else round(float(q_acc_pt[ti]), 6),
                    "qstar_bits": None if np.isnan(q_bits_pt[ti]) else round(float(q_bits_pt[ti]), 6),
                }
            )

    # Gate (a): A(t) has an interior peak (0 < t* < 6000) for all widths >= 64, with positive drop to 6000 (95% CI > 0)
    widths_ge_64 = [w for w in widths if w >= 64]
    gate_a_details = {}
    for w in widths_ge_64:
        pw = per_width[str(w)]
        t_pt = pw["tstar_acc"]["estimate"]
        drop_lo = pw["A_acc_drop_peak_to_6000"]["lo"]
        ok = (0 < t_pt < 6000) and (drop_lo is not None and drop_lo > 0)
        gate_a_details[str(w)] = {
            "tstar_acc": t_pt,
            "interior": bool(0 < t_pt < 6000),
            "drop_peak_to_6000": pw["A_acc_drop_peak_to_6000"],
            "pass": bool(ok),
        }
    gate_a_pass = all(d["pass"] for d in gate_a_details.values())

    # Gate (b): peak time decreases with width (Spearman across widths)
    widths_arr = np.asarray(widths, dtype=float)
    rho_acc, p_acc = spearmanr(widths_arr, np.asarray(tstar_acc_pt, dtype=float))
    rho_bits, p_bits = spearmanr(widths_arr, np.asarray(tstar_bits_pt, dtype=float))

    # Vectorized bootstrap Spearman across widths
    def boot_spearman(mat: np.ndarray) -> np.ndarray:
        # mat: (B, W)
        # Rank along axis=1 with average ties via scipy.stats.rankdata or numpy
        from scipy.stats import rankdata
        ranks = np.apply_along_axis(rankdata, 1, mat)
        w_rank = rankdata(widths_arr)
        w_c = w_rank - w_rank.mean()
        r_c = ranks - ranks.mean(axis=1, keepdims=True)
        num = (r_c * w_c[None, :]).sum(axis=1)
        den = np.sqrt((r_c ** 2).sum(axis=1) * (w_c ** 2).sum())
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(den > 0, num / den, np.nan)

    b_rho_acc = boot_spearman(boot_tstar_acc_all)
    b_rho_bits = boot_spearman(boot_tstar_bits_all)
    rho_acc_ci = ci95(float(rho_acc), b_rho_acc)
    rho_bits_ci = ci95(float(rho_bits), b_rho_bits)
    gate_b_pass = bool(
        np.isfinite(rho_acc)
        and rho_acc < 0
        and rho_acc_ci["hi"] is not None
        and rho_acc_ci["hi"] < 0
    )

    # Gate (c): on bits scale, lead stays positive (A_bits > 0 for all t >= 100 and 95% CI lo > 0 at t=6000),
    # non-monotone (interior peak for widths >= 64 with drop > 0), and peaks earlier than accuracy scale (t*_bits < t*_acc)
    gate_c_details = {}
    for w in widths:
        pw = per_width[str(w)]
        stays_pos = bool(
            pw["A_bits_min_t_ge_100"]["value"] > 0
            and pw["A_bits_6000"]["lo"] is not None
            and pw["A_bits_6000"]["lo"] > 0
        )
        interior_bits = bool(
            0 < pw["tstar_bits"]["estimate"] < 6000
            and pw["A_bits_drop_peak_to_6000"]["lo"] is not None
            and pw["A_bits_drop_peak_to_6000"]["lo"] > 0
        )
        peaks_earlier = bool(pw["tstar_bits"]["estimate"] < pw["tstar_acc"]["estimate"])
        peaks_earlier_ci_pos = bool(
            pw["tstar_acc_minus_bits"]["lo"] is not None and pw["tstar_acc_minus_bits"]["lo"] > 0
        )
        gate_c_details[str(w)] = {
            "stays_positive": stays_pos,
            "interior_bits_peak": interior_bits,
            "peaks_earlier_point": peaks_earlier,
            "peaks_earlier_ci_lo_gt_0": peaks_earlier_ci_pos,
            "tstar_bits": pw["tstar_bits"]["estimate"],
            "tstar_acc": pw["tstar_acc"]["estimate"],
            "tstar_diff": pw["tstar_acc_minus_bits"],
        }
    # Gate (c) holds if for all widths >= 64: stays_positive, interior_bits_peak (non-monotone), and peaks_earlier_point
    gate_c_pass = all(
        gate_c_details[str(w)]["stays_positive"]
        and gate_c_details[str(w)]["interior_bits_peak"]
        and gate_c_details[str(w)]["peaks_earlier_point"]
        for w in widths_ge_64
    ) and gate_c_details[str(widths[0])]["stays_positive"]

    # Gate (d): q*(t) within +-0.05 of 0.5 at the peak (check all widths and widths >= 64) AND > 0.5 late (t=6000) for largest width
    largest_w = max(widths)
    qstar_peak_checks = {}
    for w in widths:
        q_pk = per_width[str(w)]["qstar_acc_at_peak"]["estimate"]
        in_band = bool(np.isfinite(q_pk) and abs(q_pk - 0.5) <= 0.05)
        qstar_peak_checks[str(w)] = {
            "qstar_at_peak": per_width[str(w)]["qstar_acc_at_peak"],
            "within_pm_0.05_of_0.5": in_band,
        }
    q_late_largest = per_width[str(largest_w)]["qstar_acc_at_6000"]
    late_gt_05_point = bool(
        np.isfinite(q_late_largest["estimate"]) and q_late_largest["estimate"] > 0.5
    )
    late_gt_05_ci = bool(
        q_late_largest["lo"] is not None and q_late_largest["lo"] > 0.5
    )
    all_peaks_in_band = all(v["within_pm_0.05_of_0.5"] for v in qstar_peak_checks.values())
    ge64_peaks_in_band = all(qstar_peak_checks[str(w)]["within_pm_0.05_of_0.5"] for w in widths_ge_64)
    gate_d_pass = bool(all_peaks_in_band and late_gt_05_point and late_gt_05_ci)

    verdict = "SUPPORTED" if (gate_a_pass and gate_b_pass and gate_c_pass and gate_d_pass) else "NOT_SUPPORTED"

    return {
        "contrast": label,
        "verdict": verdict,
        "gates": {
            "gate_a": {
                "pass": gate_a_pass,
                "criterion": "A_acc(t) has interior peak (0 < t* < 6000) and 95% CI late drop > 0 for all widths >= 64",
                "details": gate_a_details,
            },
            "gate_b": {
                "pass": gate_b_pass,
                "criterion": "Peak time t*_acc(w) decreases with width (Spearman rho < 0, 95% CI hi < 0)",
                "spearman_acc": {**rho_acc_ci, "p_value": float(p_acc)},
                "spearman_bits": {**rho_bits_ci, "p_value": float(p_bits)},
                "tstar_acc_by_width": dict(zip([str(w) for w in widths], tstar_acc_pt)),
                "tstar_bits_by_width": dict(zip([str(w) for w in widths], tstar_bits_pt)),
            },
            "gate_c": {
                "pass": gate_c_pass,
                "criterion": "A_bits(t) stays > 0 (all widths), has interior peak (widths >= 64), and peaks earlier than A_acc(t) (widths >= 64)",
                "details": gate_c_details,
            },
            "gate_d": {
                "pass": gate_d_pass,
                "criterion": "q*(t*) within +-0.05 of 0.5 at peak for all widths AND q*(384, 6000) > 0.5 (point and 95% CI lo > 0.5)",
                "all_widths_peak_in_band": all_peaks_in_band,
                "widths_ge64_peak_in_band": ge64_peaks_in_band,
                "peak_checks": qstar_peak_checks,
                "largest_width": largest_w,
                "largest_width_late_6000": q_late_largest,
                "largest_width_late_3000": per_width[str(largest_w)]["qstar_acc_at_3000"],
                "late_gt_0.5_point": late_gt_05_point,
                "late_gt_0.5_ci_lo": late_gt_05_ci,
            },
        },
        "per_width": per_width,
        "traj_rows": traj_rows,
        "arrays": {
            "mean_A_acc": mean_A_acc,
            "boot_A_acc": boot_A_acc,
            "mean_A_bits": mean_A_bits,
            "boot_A_bits": boot_A_bits,
            "qstar_acc_curves": qstar_acc_curves,
            "qstar_bits_curves": qstar_bits_curves,
        },
    }


def make_figures(primary: dict, widths: List[int], steps: np.ndarray, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    colors = {32: "#1b9e77", 64: "#d95f02", 128: "#7570b3", 256: "#e7298a", 384: "#1f78b4"}

    mean_A_acc = primary["arrays"]["mean_A_acc"]
    boot_A_acc = primary["arrays"]["boot_A_acc"]
    mean_A_bits = primary["arrays"]["mean_A_bits"]
    boot_A_bits = primary["arrays"]["boot_A_bits"]
    qstar_acc_curves = primary["arrays"]["qstar_acc_curves"]

    # Figure 1: Alignment half-contrast A(t) on accuracy and bits scales
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=160)
    ax0, ax1 = axes
    for wi, w in enumerate(widths):
        c = colors.get(w, "black")
        lo_acc, hi_acc = np.quantile(boot_A_acc[:, wi, :], [0.025, 0.975], axis=0)
        ax0.plot(steps, mean_A_acc[wi], label=f"width={w}", color=c, lw=2.0)
        ax0.fill_between(steps, lo_acc, hi_acc, color=c, alpha=0.15)
        pk_i = int(np.argmax(mean_A_acc[wi]))
        ax0.scatter([steps[pk_i]], [mean_A_acc[wi, pk_i]], color=c, edgecolor="black", s=45, zorder=5)

        lo_b, hi_b = np.quantile(boot_A_bits[:, wi, :], [0.025, 0.975], axis=0)
        ax1.plot(steps, mean_A_bits[wi], label=f"width={w}", color=c, lw=2.0)
        ax1.fill_between(steps, lo_b, hi_b, color=c, alpha=0.15)
        pk_bi = int(np.argmax(mean_A_bits[wi]))
        ax1.scatter([steps[pk_bi]], [mean_A_bits[wi, pk_bi]], color=c, edgecolor="black", s=45, zorder=5)

    ax0.axhline(0.0, color="gray", lw=1.0, ls="--")
    ax0.set_title("Accuracy-scale alignment half-contrast $A_{\\mathrm{acc}}(t)$\n(pure two-carry vs isolated single-carry, 8 seeds, 95% CI)")
    ax0.set_xlabel("Intervention updates $t$ (after 500 balanced warmup updates)")
    ax0.set_ylabel("$A_{\\mathrm{acc}}(t)$ (percentage points)")
    ax0.grid(True)
    ax0.legend(frameon=True)

    ax1.axhline(0.0, color="gray", lw=1.0, ls="--")
    ax1.set_title("Bits-scale alignment half-contrast $A_{\\mathrm{bits}}(t)$\n(pure two-carry vs isolated single-carry, 8 seeds, 95% CI)")
    ax1.set_xlabel("Intervention updates $t$ (after 500 balanced warmup updates)")
    ax1.set_ylabel("$A_{\\mathrm{bits}}(t)$ (bits / answer)")
    ax1.grid(True)
    ax1.legend(frameon=True)

    fig.tight_layout()
    fig.savefig(out_dir / "alignment_rise_and_fall.png", bbox_inches="tight")
    plt.close(fig)

    # Figure 2: Peak time vs width and crossover exposure q*(t)
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=160)
    ax0, ax1 = axes

    w_arr = np.asarray(widths, dtype=float)
    t_acc_est = [primary["per_width"][str(w)]["tstar_acc"]["estimate"] for w in widths]
    t_acc_lo = [primary["per_width"][str(w)]["tstar_acc"]["lo"] for w in widths]
    t_acc_hi = [primary["per_width"][str(w)]["tstar_acc"]["hi"] for w in widths]
    t_bits_est = [primary["per_width"][str(w)]["tstar_bits"]["estimate"] for w in widths]
    t_bits_lo = [primary["per_width"][str(w)]["tstar_bits"]["lo"] for w in widths]
    t_bits_hi = [primary["per_width"][str(w)]["tstar_bits"]["hi"] for w in widths]

    ax0.errorbar(
        w_arr,
        t_acc_est,
        yerr=[np.array(t_acc_est) - np.array(t_acc_lo), np.array(t_acc_hi) - np.array(t_acc_est)],
        fmt="-o",
        color="#1f78b4",
        lw=2.0,
        capsize=4,
        label="Accuracy scale $t^*_{\\mathrm{acc}}$",
    )
    ax0.errorbar(
        w_arr,
        t_bits_est,
        yerr=[np.array(t_bits_est) - np.array(t_bits_lo), np.array(t_bits_hi) - np.array(t_bits_est)],
        fmt="--s",
        color="#d95f02",
        lw=2.0,
        capsize=4,
        label="Bits scale $t^*_{\\mathrm{bits}}$",
    )
    ax0.set_xscale("log", base=2)
    ax0.set_xticks(widths)
    ax0.set_xticklabels([str(w) for w in widths])
    ax0.set_xlabel("Hidden width (log2 scale)")
    ax0.set_ylabel("Peak update $t^*$ (updates)")
    ax0.set_title("Peak update $t^*$ vs width (8-seed bootstrap 95% CI)")
    ax0.grid(True)
    ax0.legend(frameon=True)

    ax1.axhspan(0.45, 0.55, color="gray", alpha=0.18, label="0.50 $\\pm$ 0.05 band")
    ax1.axhline(0.50, color="black", lw=1.0, ls="--")
    for w in widths:
        c = colors.get(w, "black")
        curve = qstar_acc_curves[w]
        ax1.plot(steps, curve, label=f"width={w}", color=c, lw=1.8)
        pk_t = int(primary["per_width"][str(w)]["tstar_acc"]["estimate"])
        pk_i = int(np.argmin(np.abs(steps - pk_t)))
        if np.isfinite(curve[pk_i]):
            ax1.scatter([pk_t], [curve[pk_i]], color=c, edgecolor="black", s=45, zorder=5)
    ax1.set_ylim(0.1, 0.9)
    ax1.set_xlabel("Intervention updates $t$")
    ax1.set_ylabel("Crossover exposure $q^*(t)$ (accuracy scale)")
    ax1.set_title("Crossover exposure $q^*(t)$ trajectory (markers at $t^*_{\\mathrm{acc}}$)")
    ax1.grid(True)
    ax1.legend(frameon=True, loc="best", fontsize=8.5)

    fig.tight_layout()
    fig.savefig(out_dir / "peak_time_and_qstar.png", bbox_inches="tight")
    plt.close(fig)


def main():
    logs_dir = EXP_ROOT / "logs"
    meta = json.loads((logs_dir / "run_metadata.json").read_text())
    cfg = meta["config"]
    seeds = list(cfg["seeds"])
    widths = list(cfg["widths"])
    mixtures = np.asarray(cfg["mixtures"], dtype=float)
    steps = np.arange(0, cfg["max_steps"] + 1, cfg["eval_every"], dtype=int)

    seed_idx = {s: i for i, s in enumerate(seeds)}
    width_idx = {w: i for i, w in enumerate(widths)}
    mix_idx = {round(float(q), 4): i for i, q in enumerate(mixtures)}
    step_idx = {int(t): i for i, t in enumerate(steps)}

    S, W, Q, T = len(seeds), len(widths), len(mixtures), len(steps)

    # Load cell_test_trajectories.csv
    cell_acc = np.full((S, W, Q, T, 4), np.nan, dtype=float)
    cell_bits = np.full((S, W, Q, T, 4), np.nan, dtype=float)
    for row in load_csv(logs_dir / "cell_test_trajectories.csv"):
        si = seed_idx[int(row["seed"])]
        wi = width_idx[int(row["width"])]
        qi = mix_idx[round(float(row["mixture"]), 4)]
        ti = step_idx[int(row["step"])]
        ci = int(row["cell_id"])
        cell_acc[si, wi, qi, ti, ci] = float(row["acc_pct"])
        cell_bits[si, wi, qi, ti, ci] = float(row["mean_bits"])

    assert np.all(np.isfinite(cell_acc)), "Missing cell_acc entries"
    assert np.all(np.isfinite(cell_bits)), "Missing cell_bits entries"

    # Load stratum_test_trajectories.csv
    strat_acc = np.full((S, W, Q, T, 2), np.nan, dtype=float)
    strat_bits = np.full((S, W, Q, T, 2), np.nan, dtype=float)
    for row in load_csv(logs_dir / "stratum_test_trajectories.csv"):
        si = seed_idx[int(row["seed"])]
        wi = width_idx[int(row["width"])]
        qi = mix_idx[round(float(row["mixture"]), 4)]
        ti = step_idx[int(row["step"])]
        st = int(row["stratum"]) - 1
        strat_acc[si, wi, qi, ti, st] = float(row["acc_pct"])
        strat_bits[si, wi, qi, ti, st] = float(row["mean_bits"])

    assert np.all(np.isfinite(strat_acc)), "Missing strat_acc entries"
    assert np.all(np.isfinite(strat_bits)), "Missing strat_bits entries"

    # Bootstrap draws (seed=20261214, 20000 draws over 8 complete seed blocks)
    rng = np.random.default_rng(cfg["bootstrap_seed"])
    draws = rng.integers(0, S, size=(cfg["bootstrap_draws"], S))

    # Primary: pure compositional contrast (cell 3 (1,1) vs stratum 1 (1,0)+(0,1))
    lead_acc_pure = cell_acc[:, :, :, :, 3] - strat_acc[:, :, :, :, 0]
    lead_bits_pure = strat_bits[:, :, :, :, 0] - cell_bits[:, :, :, :, 3]
    primary = analyze_contrast(lead_acc_pure, lead_bits_pure, widths, mixtures, steps, draws, "pure_compositional")

    # Secondary: stratum-level contrast (stratum 2 (0,0)+(1,1) vs stratum 1 (1,0)+(0,1))
    lead_acc_strat = strat_acc[:, :, :, :, 1] - strat_acc[:, :, :, :, 0]
    lead_bits_strat = strat_bits[:, :, :, :, 0] - strat_bits[:, :, :, :, 1]
    secondary = analyze_contrast(lead_acc_strat, lead_bits_strat, widths, mixtures, steps, draws, "stratum_level")

    make_figures(primary, widths, steps, EXP_ROOT / "figures")

    write_csv(logs_dir / "trajectory_summary.csv", primary["traj_rows"] + secondary["traj_rows"])

    # Remove numpy arrays before saving JSON
    primary_json = {k: v for k, v in primary.items() if k not in ("arrays", "traj_rows")}
    secondary_json = {k: v for k, v in secondary.items() if k not in ("arrays", "traj_rows")}
    summary = {
        "experiment": meta["experiment"],
        "bootstrap_seed": cfg["bootstrap_seed"],
        "bootstrap_draws": cfg["bootstrap_draws"],
        "n_seeds": S,
        "seeds": seeds,
        "widths": widths,
        "mixtures": list(cfg["mixtures"]),
        "n_checkpoints": T,
        "test_items_total": 2880,
        "test_items_cell3": 720,
        "test_items_stratum1": 1440,
        "test_items_stratum2": 1440,
        "primary_pure_compositional": primary_json,
        "secondary_stratum_level": secondary_json,
    }
    save_json(logs_dir / "analysis_summary.json", summary)
    print(
        json.dumps(
            {
                "primary_verdict": primary_json["verdict"],
                "primary_gates": {k: v["pass"] for k, v in primary_json["gates"].items()},
                "secondary_verdict": secondary_json["verdict"],
                "secondary_gates": {k: v["pass"] for k, v in secondary_json["gates"].items()},
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
