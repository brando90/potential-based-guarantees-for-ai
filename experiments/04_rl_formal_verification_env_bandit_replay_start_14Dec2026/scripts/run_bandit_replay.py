#!/usr/bin/env python3
"""Step B & C: Offline bandit replay, split-half stability, and Cover potential check
for Experiment 04 (Anarres Vero formal-verification repeated measurement).

Reads /Users/brandomiranda/anarres/data/formal-verification/vero/ in-place read-only.
Writes aggregate JSON/CSV and logs ONLY inside this experiment folder.
"""

from __future__ import annotations

import csv
import itertools
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

VERO_DIR = Path("/Users/brandomiranda/anarres/data/formal-verification/vero")
RELEASE_DIR = VERO_DIR / "results" / "repeated-measurement.codex-sol-v2"
QUEUE_PATH = VERO_DIR / "probe-queue.codex-sol-v2.json"
EXP_DIR = Path(__file__).resolve().parent.parent
LOGS_DIR = EXP_DIR / "logs"

SEED = 20261214
N_REPLAYS = 2000
N_BOOTSTRAP = 2000
BUDGETS = (4, 8, 16, 32)
SIGNAL_REPOS = frozenset({"arithmetic-v2", "verified-bitmasks"})
ARM_ORDER = (
    ("arithmetic-v2", "proof"),
    ("arithmetic-v2", "codeproof"),
    ("verified-bitmasks", "proof"),
    ("verified-bitmasks", "codeproof"),
    ("piggybank-v2", "proof"),
    ("piggybank-v2", "codeproof"),
    ("primepy", "proof"),
    ("primepy", "codeproof"),
)
REPLICATE_PAIRS = tuple(itertools.combinations((1, 2, 3, 4), 2))  # 6 unordered pairs


@dataclass(frozen=True)
class ArmData:
    arm_id: str
    repo: str
    mode: str
    is_signal_repo: bool
    n_specs: int
    # Shape (4, n_specs), binary {0, 1}
    spec_matrix: np.ndarray
    # Shape (4,) per-replicate costs
    tokens: np.ndarray
    turns: np.ndarray
    wall_seconds: np.ndarray
    # Shape (6,) pairwise mixed-group counts and full 2-replicate costs (sum of r1 + r2)
    pair_mixed_counts: np.ndarray
    pair_total_tokens: np.ndarray
    pair_total_turns: np.ndarray
    # Shape (n_specs,) binary indicator of whether spec is mixed across all 4 reps
    spec_is_mixed: np.ndarray
    full_mixed_count: int


def load_vero_arms() -> list[ArmData]:
    """Load all 8 (repo x mode) arms from released Vero grade receipts."""
    grades_dir = RELEASE_DIR / "grades"
    by_arm: dict[tuple[str, str], dict[int, dict[str, Any]]] = {}
    for d in sorted(grades_dir.iterdir()):
        if not d.is_dir():
            continue
        rec = json.loads((d / "grade-receipt.json").read_text())
        key = (rec["benchmark_id"], rec["mode"])
        by_arm.setdefault(key, {})[int(rec["replicate"])] = rec

    arms: list[ArmData] = []
    for repo, mode in ARM_ORDER:
        reps = by_arm[(repo, mode)]
        assert sorted(reps.keys()) == [1, 2, 3, 4]
        specs = sorted(
            {
                (s["module"], s["specification"])
                for r in reps.values()
                for s in r["per_specification"]
            }
        )
        n_specs = len(specs)
        spec_idx = {sp: i for i, sp in enumerate(specs)}
        mat = np.zeros((4, n_specs), dtype=np.int8)
        tokens = np.zeros(4, dtype=np.float64)
        turns = np.zeros(4, dtype=np.float64)
        wall = np.zeros(4, dtype=np.float64)
        for rep in (1, 2, 3, 4):
            rec = reps[rep]
            assert rec["specifications_total"] == n_specs
            tokens[rep - 1] = float(rec["model_tokens"])
            turns[rep - 1] = float(rec["turns"])
            wall[rep - 1] = float(rec["agent_wall_seconds"])
            if rec["outcome"] != "integrity_failure":
                for s in rec["per_specification"]:
                    mat[rep - 1, spec_idx[(s["module"], s["specification"])]] = int(s["strict_reward"])

        pair_counts = np.zeros(len(REPLICATE_PAIRS), dtype=np.float64)
        pair_toks = np.zeros(len(REPLICATE_PAIRS), dtype=np.float64)
        pair_turns = np.zeros(len(REPLICATE_PAIRS), dtype=np.float64)
        for idx, (r1, r2) in enumerate(REPLICATE_PAIRS):
            pair_counts[idx] = float(np.sum(mat[r1 - 1] != mat[r2 - 1]))
            # Observing a replicate pair (r1, r2) consumes BOTH replicates' tokens and turns.
            pair_toks[idx] = tokens[r1 - 1] + tokens[r2 - 1]
            pair_turns[idx] = turns[r1 - 1] + turns[r2 - 1]

        col_sums = np.sum(mat, axis=0)
        spec_is_mixed = ((col_sums > 0) & (col_sums < 4)).astype(np.float64)
        arms.append(
            ArmData(
                arm_id=f"{repo}:{mode}",
                repo=repo,
                mode=mode,
                is_signal_repo=(repo in SIGNAL_REPOS),
                n_specs=n_specs,
                spec_matrix=mat,
                tokens=tokens,
                turns=turns,
                wall_seconds=wall,
                pair_mixed_counts=pair_counts,
                pair_total_tokens=pair_toks,
                pair_total_turns=pair_turns,
                spec_is_mixed=spec_is_mixed,
                full_mixed_count=int(np.sum(spec_is_mixed)),
            )
        )
    return arms


def build_static_arm_features(arms: list[ArmData]) -> np.ndarray:
    """Build static pre-RL 3-D feature matrix [bias, z(log(n_specs)), is_proof]."""
    log_specs = np.array([math.log(a.n_specs) for a in arms], dtype=np.float64)
    z_specs = (log_specs - np.mean(log_specs)) / np.std(log_specs)
    is_proof = np.array([1.0 if a.mode == "proof" else 0.0 for a in arms], dtype=np.float64)
    return np.column_stack([np.ones(len(arms)), z_specs, is_proof])


# ---------------------------------------------------------------------------
# Cover (1965) exact shifted majority-imbalance potential & equalizer
# ---------------------------------------------------------------------------

def _binom_pmf_table(max_n: int) -> dict[int, np.ndarray]:
    table: dict[int, np.ndarray] = {}
    for m in range(max_n + 1):
        probs = np.array([math.comb(m, j) * (0.5 ** m) for j in range(m + 1)], dtype=np.float64)
        table[m] = probs
    return table


_BINOM_CACHE = _binom_pmf_table(64)


def cover_shift_constant(n: int) -> float:
    """Exact c_n = 1/2 - E[min(K, n-K)/n] for K ~ Bin(n, 1/2)."""
    probs = _BINOM_CACHE[n]
    ks = np.arange(n + 1, dtype=np.float64)
    phi0_mean = float(np.sum(probs * np.minimum(ks, n - ks) / n))
    return 0.5 - phi0_mean


def cover_potential(y: np.ndarray) -> float:
    """Exact 1/n-stable potential phi(y) with E[phi(eps)] = 1/2."""
    n = len(y)
    k = int(np.sum(y > 0))
    return min(k, n - k) / n + cover_shift_constant(n)


def cover_equalizer_loss(y: np.ndarray) -> tuple[float, float]:
    """Run Cover's exact equalizer predictor on binary sequence y in {-1, +1}^n.

    Returns (expected_mistake_rate, phi_y).
    """
    n = len(y)
    c_n = cover_shift_constant(n)
    k_prefix = 0
    total_loss = 0.0
    for t in range(n):
        m = n - t - 1  # remaining future bits after round t
        probs = _BINOM_CACHE[m]
        js = np.arange(m + 1, dtype=np.float64)
        # Future total +1 count if y_t = +1 is k_prefix + 1 + j
        k_plus = k_prefix + 1 + js
        phi_plus = float(np.sum(probs * np.minimum(k_plus, n - k_plus) / n)) + c_n
        # Future total +1 count if y_t = -1 is k_prefix + j
        k_minus = k_prefix + js
        phi_minus = float(np.sum(probs * np.minimum(k_minus, n - k_minus) / n)) + c_n

        q_t = n * (phi_minus - phi_plus)
        # Stability guarantees q_t in [-1, 1]
        assert -1.0 - 1e-12 <= q_t <= 1.0 + 1e-12, f"q_t out of bounds: {q_t}"
        q_t = max(-1.0, min(1.0, q_t))
        yt = 1.0 if y[t] > 0 else -1.0
        total_loss += 0.5 * (1.0 - q_t * yt)
        if yt > 0:
            k_prefix += 1

    phi_y = min(k_prefix, n - k_prefix) / n + c_n
    return total_loss / n, phi_y


# ---------------------------------------------------------------------------
# Offline bandit policies
# ---------------------------------------------------------------------------

def run_policy_replay(
    policy: str,
    budget: int,
    arms: list[ArmData],
    features: np.ndarray,
    rng: np.random.Generator,
    mode: str = "pairwise",
) -> dict[str, Any]:
    """Run a single offline replay of `policy` for `budget` attempts.

    mode == "pairwise": pulling arm a draws one of the 6 replicate pairs uniformly;
        reward = pair_mixed_count / max_n_specs in [0, 1], raw yield = pair_mixed_count.
    mode == "per_spec": pulling arm a draws one spec uniformly;
        reward = raw yield = 1{spec is mixed across all 4 reps} in {0, 1}.
    """
    k_arms = len(arms)
    max_specs = max(a.n_specs for a in arms)
    oracle_arm = int(
        np.argmax(
            [np.mean(a.pair_mixed_counts) if mode == "pairwise" else np.mean(a.spec_is_mixed) for a in arms]
        )
    )

    # Policy state initialization
    if policy == "Exp3.S":
        gamma = min(0.20, math.sqrt(k_arms * math.log(k_arms) / ((math.e - 1.0) * budget)))
        eta = math.sqrt(2.0 * math.log(k_arms) / (k_arms * budget))
        alpha = 1.0 / budget
        log_w = np.zeros(k_arms, dtype=np.float64)
    elif policy == "discounted_UCB":
        gamma_d = 0.90
        c_ucb = 0.50
        disc_n = np.zeros(k_arms, dtype=np.float64)
        disc_x = np.zeros(k_arms, dtype=np.float64)
        init_order = rng.permutation(k_arms).tolist()
    elif policy == "IGW":
        d = features.shape[1]
        reg_lambda = 1.0
        gamma_igw = 2.0 * math.sqrt(k_arms * budget)
        mat_a = reg_lambda * np.eye(d, dtype=np.float64)
        vec_b = np.zeros(d, dtype=np.float64)

    raw_yields = np.zeros(budget, dtype=np.float64)
    norm_rewards = np.zeros(budget, dtype=np.float64)
    tokens_used = np.zeros(budget, dtype=np.float64)
    turns_used = np.zeros(budget, dtype=np.float64)
    signal_repo_hits = np.zeros(budget, dtype=np.float64)
    signal_bits = np.zeros(budget, dtype=np.int8)

    for t in range(budget):
        # 1. Choose arm
        if policy == "uniform":
            arm_idx = int(rng.integers(0, k_arms))
        elif policy == "oracle_best_arm":
            arm_idx = oracle_arm
        elif policy == "Exp3.S":
            m_lw = float(np.max(log_w))
            w = np.exp(log_w - m_lw)
            w_sum = float(np.sum(w))
            probs = (1.0 - gamma) * (w / w_sum) + (gamma / k_arms)
            probs = probs / np.sum(probs)
            arm_idx = int(rng.choice(k_arms, p=probs))
        elif policy == "discounted_UCB":
            if init_order:
                arm_idx = init_order.pop(0)
            else:
                total_n = float(np.sum(disc_n))
                ucb_vals = (disc_x / disc_n) + c_ucb * np.sqrt(math.log(max(total_n, 1.0)) / disc_n)
                max_val = float(np.max(ucb_vals))
                best = np.flatnonzero(np.isclose(ucb_vals, max_val, rtol=1e-12, atol=1e-12))
                arm_idx = int(rng.choice(best))
        elif policy == "IGW":
            theta = np.linalg.solve(mat_a, vec_b)
            f_hat = np.clip(features @ theta, 0.0, 1.0)
            max_f = float(np.max(f_hat))
            best_candidates = np.flatnonzero(np.isclose(f_hat, max_f, rtol=1e-12, atol=1e-12))
            a_hat = int(rng.choice(best_candidates))
            gaps = np.maximum(0.0, f_hat[a_hat] - f_hat)
            probs = np.zeros(k_arms, dtype=np.float64)
            for a in range(k_arms):
                if a != a_hat:
                    probs[a] = 1.0 / (k_arms + gamma_igw * gaps[a])
            probs[a_hat] = 1.0 - float(np.sum(probs))
            probs = np.maximum(probs, 0.0)
            probs = probs / np.sum(probs)
            arm_idx = int(rng.choice(k_arms, p=probs))
        else:
            raise ValueError(f"Unknown policy: {policy}")

        # 2. Sample offline reward from arm_idx
        arm = arms[arm_idx]
        if mode == "pairwise":
            p_idx = int(rng.integers(0, len(REPLICATE_PAIRS)))
            raw_y = float(arm.pair_mixed_counts[p_idx])
            r_t = raw_y / float(max_specs)
            tok_t = float(arm.pair_total_tokens[p_idx])
            trn_t = float(arm.pair_total_turns[p_idx])
        elif mode == "per_spec":
            s_idx = int(rng.integers(0, arm.n_specs))
            raw_y = float(arm.spec_is_mixed[s_idx])
            r_t = raw_y
            tok_t = float(np.mean(arm.tokens))
            trn_t = float(np.mean(arm.turns))
        else:
            raise ValueError(f"Unknown mode: {mode}")

        raw_yields[t] = raw_y
        norm_rewards[t] = r_t
        tokens_used[t] = tok_t
        turns_used[t] = trn_t
        signal_repo_hits[t] = 1.0 if arm.is_signal_repo else 0.0
        signal_bits[t] = 1 if raw_y > 0.0 else -1

        # 3. Update policy state
        if policy == "Exp3.S":
            r_hat = r_t / probs[arm_idx]
            log_w_prime = log_w.copy()
            log_w_prime[arm_idx] += eta * r_hat
            m_p = float(np.max(log_w_prime))
            w_p = np.exp(log_w_prime - m_p)
            w_p_sum = float(np.sum(w_p))
            w_new = (1.0 - alpha) * w_p + (alpha / k_arms) * w_p_sum
            log_w = np.log(w_new) + m_p
        elif policy == "discounted_UCB":
            disc_n *= gamma_d
            disc_x *= gamma_d
            disc_n[arm_idx] += 1.0
            disc_x[arm_idx] += r_t
        elif policy == "IGW":
            phi = features[arm_idx]
            mat_a += np.outer(phi, phi)
            vec_b += r_t * phi

    return {
        "yield_per_attempt": float(np.mean(raw_yields)),
        "total_yield": float(np.sum(raw_yields)),
        "total_norm_reward": float(np.sum(norm_rewards)),
        "total_tokens": float(np.sum(tokens_used)),
        "total_turns": float(np.sum(turns_used)),
        "signal_repo_share": float(np.mean(signal_repo_hits)),
        "signal_bits": signal_bits,
    }


def bootstrap_ci_mean(vals: np.ndarray, rng: np.random.Generator, n_boot: int = N_BOOTSTRAP) -> tuple[float, float]:
    n = len(vals)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = np.mean(vals[idx], axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(lo), float(hi)


def bootstrap_ci_ratio(
    num: np.ndarray, den: np.ndarray, rng: np.random.Generator, n_boot: int = N_BOOTSTRAP
) -> tuple[float, float]:
    n = len(num)
    idx = rng.integers(0, n, size=(n_boot, n))
    ratios = np.mean(num[idx], axis=1) / np.mean(den[idx], axis=1)
    lo, hi = np.percentile(ratios, [2.5, 97.5])
    return float(lo), float(hi)


def compute_split_half_stability(arms: list[ArmData], rng: np.random.Generator, n_draws: int = N_REPLAYS) -> dict[str, Any]:
    """Compute 50/50 split-half best-arm stability (2 vs 2 replicates per arm).

    Evaluates:
      1. Exact independent per-arm 50/50 splits (all 6^4 = 1,296 combinations across the 4 signal arms)
      2. Monte Carlo 2,000 seeded independent per-arm 50/50 splits (with 95% bootstrap CI)
      3. Exact synchronized replicate-index 50/50 splits (all 3 unordered partitions of {1,2,3,4})
    Under three scoring criteria: mixed-group count, mixed-group rate, and token-normalized rho.
    """
    # Map each pair index i in 0..5 to its complement pair index 5-i (since combinations are lexicographic:
    # (1,2)<->(3,4), (1,3)<->(2,4), (1,4)<->(2,3) -> index i complements 5-i!)
    for i in range(6):
        assert set(REPLICATE_PAIRS[i]).isdisjoint(set(REPLICATE_PAIRS[5 - i]))

    def arm_scores_for_pair(arm: ArmData, pair_idx: int, criterion: str) -> float:
        m = arm.pair_mixed_counts[pair_idx]
        if criterion == "mixed_count":
            return float(m)
        if criterion == "mixed_rate":
            return float(m / arm.n_specs)
        if criterion == "rho_per_mtok":
            # For G=2, advantage_mass per mixed spec is 2*1*1/(2-1) = 2; pair_total_tokens is already r1 + r2.
            total_tok = arm.pair_total_tokens[pair_idx]
            return float(1e6 * (2.0 * m) / total_tok)
        raise ValueError(criterion)

    results: dict[str, Any] = {}
    for criterion in ("mixed_count", "mixed_rate", "rho_per_mtok"):
        # 1. Exact enumeration over all 6^4 = 1,296 ordered split assignments of the 4 signal arms
        exact_agree = 0
        exact_total = 0
        winner_counts: dict[str, int] = {a.arm_id: 0 for a in arms}
        for combo in itertools.product(range(6), repeat=4):
            scores_a = [arm_scores_for_pair(arms[i], combo[i], criterion) for i in range(4)]
            scores_b = [arm_scores_for_pair(arms[i], 5 - combo[i], criterion) for i in range(4)]
            best_a = int(np.argmax(scores_a))
            best_b = int(np.argmax(scores_b))
            winner_counts[arms[best_a].arm_id] += 1
            if best_a == best_b:
                exact_agree += 1
            exact_total += 1

        # 2. Seeded Monte Carlo (2,000 draws) for bootstrap CI
        mc_agrees = np.zeros(n_draws, dtype=np.float64)
        for d in range(n_draws):
            combo = rng.integers(0, 6, size=4)
            scores_a = [arm_scores_for_pair(arms[i], int(combo[i]), criterion) for i in range(4)]
            scores_b = [arm_scores_for_pair(arms[i], 5 - int(combo[i]), criterion) for i in range(4)]
            mc_agrees[d] = 1.0 if int(np.argmax(scores_a)) == int(np.argmax(scores_b)) else 0.0
        mc_lo, mc_hi = bootstrap_ci_mean(mc_agrees, rng)

        # 3. Synchronized splits (all arms use the same replicate partition: 3 unordered pairs)
        sync_agree = 0
        sync_details = []
        for p_idx in range(3):
            scores_a = [arm_scores_for_pair(arms[i], p_idx, criterion) for i in range(4)]
            scores_b = [arm_scores_for_pair(arms[i], 5 - p_idx, criterion) for i in range(4)]
            ba = int(np.argmax(scores_a))
            bb = int(np.argmax(scores_b))
            if ba == bb:
                sync_agree += 1
            sync_details.append(
                {
                    "half_a": list(REPLICATE_PAIRS[p_idx]),
                    "half_b": list(REPLICATE_PAIRS[5 - p_idx]),
                    "best_a": arms[ba].arm_id,
                    "best_b": arms[bb].arm_id,
                    "agree": ba == bb,
                }
            )

        results[criterion] = {
            "exact_independent_agreement": exact_agree / exact_total,
            "exact_independent_n": exact_total,
            "mc_independent_agreement": float(np.mean(mc_agrees)),
            "mc_independent_ci95": [mc_lo, mc_hi],
            "mc_draws": n_draws,
            "exact_winner_share": {k: v / exact_total for k, v in winner_counts.items() if v > 0},
            "synchronized_agreement": sync_agree / 3.0,
            "synchronized_details": sync_details,
        }
    return results


def run_suite(arms: list[ArmData], features: np.ndarray, replay_mode: str, seed: int) -> dict[str, Any]:
    """Run all 5 policies x 4 budgets x 2,000 replays + Cover potential evaluation."""
    policies = ("uniform", "oracle_best_arm", "Exp3.S", "discounted_UCB", "IGW")
    max_specs = max(a.n_specs for a in arms)
    oracle_mean_yield = max(
        float(np.mean(a.pair_mixed_counts)) if replay_mode == "pairwise" else float(np.mean(a.spec_is_mixed))
        for a in arms
    )
    oracle_mean_norm = oracle_mean_yield / max_specs if replay_mode == "pairwise" else oracle_mean_yield

    rng = np.random.default_rng(seed)
    boot_rng = np.random.default_rng(seed + 1000)

    raw_results: dict[tuple[int, str], dict[str, np.ndarray]] = {}
    cover_rows: list[dict[str, Any]] = []

    for budget in BUDGETS:
        for policy in policies:
            y_arr = np.zeros(N_REPLAYS, dtype=np.float64)
            tot_y_arr = np.zeros(N_REPLAYS, dtype=np.float64)
            tot_r_arr = np.zeros(N_REPLAYS, dtype=np.float64)
            tok_arr = np.zeros(N_REPLAYS, dtype=np.float64)
            trn_arr = np.zeros(N_REPLAYS, dtype=np.float64)
            sig_share_arr = np.zeros(N_REPLAYS, dtype=np.float64)
            cover_loss_arr = np.zeros(N_REPLAYS, dtype=np.float64)
            cover_phi_arr = np.zeros(N_REPLAYS, dtype=np.float64)
            sig_rate_arr = np.zeros(N_REPLAYS, dtype=np.float64)

            for i in range(N_REPLAYS):
                out = run_policy_replay(policy, budget, arms, features, rng, mode=replay_mode)
                y_arr[i] = out["yield_per_attempt"]
                tot_y_arr[i] = out["total_yield"]
                tot_r_arr[i] = out["total_norm_reward"]
                tok_arr[i] = out["total_tokens"]
                trn_arr[i] = out["total_turns"]
                sig_share_arr[i] = out["signal_repo_share"]
                c_loss, c_phi = cover_equalizer_loss(out["signal_bits"])
                cover_loss_arr[i] = c_loss
                cover_phi_arr[i] = c_phi
                sig_rate_arr[i] = float(np.mean(out["signal_bits"] > 0))

            raw_results[(budget, policy)] = {
                "yield_per_attempt": y_arr,
                "total_yield": tot_y_arr,
                "total_norm_reward": tot_r_arr,
                "total_tokens": tok_arr,
                "total_turns": trn_arr,
                "signal_repo_share": sig_share_arr,
            }
            excess = cover_loss_arr - cover_phi_arr
            violations = int(np.sum(excess > 1e-12))
            cover_rows.append(
                {
                    "replay_mode": replay_mode,
                    "budget": budget,
                    "policy": policy,
                    "n_sequences": N_REPLAYS,
                    "mean_signal_rate": float(np.mean(sig_rate_arr)),
                    "mean_cover_expected_loss": float(np.mean(cover_loss_arr)),
                    "mean_cover_phi_bound": float(np.mean(cover_phi_arr)),
                    "max_excess_loss_minus_phi": float(np.max(excess)),
                    "bound_violations": violations,
                    "non_vacuous_fraction": float(np.mean(cover_phi_arr < 0.5)),
                    "shift_constant_c_n": cover_shift_constant(budget),
                }
            )

    summary_rows: list[dict[str, Any]] = []
    for budget in BUDGETS:
        unif_y = raw_results[(budget, "uniform")]["yield_per_attempt"]
        unif_mean = float(np.mean(unif_y))
        for policy in policies:
            d = raw_results[(budget, policy)]
            y_arr = d["yield_per_attempt"]
            y_mean = float(np.mean(y_arr))
            y_lo, y_hi = bootstrap_ci_mean(y_arr, boot_rng)
            ratio = y_mean / unif_mean
            if policy == "uniform":
                r_lo, r_hi = 1.0, 1.0
            else:
                r_lo, r_hi = bootstrap_ci_ratio(y_arr, unif_y, boot_rng)

            cum_regret_yield = budget * oracle_mean_yield - d["total_yield"]
            reg_mean = float(np.mean(cum_regret_yield))
            reg_lo, reg_hi = bootstrap_ci_mean(cum_regret_yield, boot_rng)

            cum_regret_norm = budget * oracle_mean_norm - d["total_norm_reward"]
            reg_norm_mean = float(np.mean(cum_regret_norm))

            sig_share = float(np.mean(d["signal_repo_share"]))
            sig_lo, sig_hi = bootstrap_ci_mean(d["signal_repo_share"], boot_rng)

            yield_per_mtok = float(np.sum(d["total_yield"]) / (np.sum(d["total_tokens"]) / 1e6))
            yield_per_100turns = float(100.0 * np.sum(d["total_yield"]) / np.sum(d["total_turns"]))

            summary_rows.append(
                {
                    "replay_mode": replay_mode,
                    "budget": budget,
                    "policy": policy,
                    "n_replays": N_REPLAYS,
                    "yield_per_attempt": y_mean,
                    "yield_ci95_lo": y_lo,
                    "yield_ci95_hi": y_hi,
                    "yield_ratio_vs_uniform": ratio,
                    "ratio_ci95_lo": r_lo,
                    "ratio_ci95_hi": r_hi,
                    "cum_regret_mixed_groups": reg_mean,
                    "cum_regret_ci95_lo": reg_lo,
                    "cum_regret_ci95_hi": reg_hi,
                    "cum_regret_norm01": reg_norm_mean,
                    "signal_repo_budget_share": sig_share,
                    "signal_share_ci95_lo": sig_lo,
                    "signal_share_ci95_hi": sig_hi,
                    "mixed_groups_per_mtok": yield_per_mtok,
                    "mixed_groups_per_100turns": yield_per_100turns,
                }
            )

    return {"summary": summary_rows, "cover": cover_rows}


def main() -> int:
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    arms = load_vero_arms()
    features = build_static_arm_features(arms)

    # Sanity check loaded totals
    total_passes = int(sum(np.sum(a.spec_matrix) for a in arms))
    total_trials = int(sum(a.spec_matrix.size for a in arms))
    total_mixed = int(sum(a.full_mixed_count for a in arms))
    assert total_passes == 1653
    assert total_trials == 2776
    assert total_mixed == 289

    print(f"Experiment 04 Offline Bandit Replay (seed={SEED}, n_replays={N_REPLAYS}, n_boot={N_BOOTSTRAP})")
    print(f"Verified loaded Vero receipts: {total_passes}/{total_trials} strict passes, {total_mixed} mixed groups across {len(arms)} arms.\n")

    print("=== Arm Table (8 arms = 4 repositories x 2 modes) ===")
    print(f"{'Arm':<28} {'Specs':>5} {'FullMix':>7} {'MeanPairMix':>11} {'PairRate':>8} {'MeanTok(M)':>10} {'MeanTurns':>9} {'SigRepo':>7}")
    for a in arms:
        print(
            f"{a.arm_id:<28} {a.n_specs:>5d} {a.full_mixed_count:>7d} "
            f"{float(np.mean(a.pair_mixed_counts)):>11.2f} {float(np.mean(a.pair_mixed_counts))/a.n_specs:>8.4f} "
            f"{float(np.mean(a.tokens))/1e6:>10.3f} {float(np.mean(a.turns)):>9.1f} {str(a.is_signal_repo):>7}"
        )

    # Primary replay (pairwise-replicate per-attempt mixed-group yield)
    primary = run_suite(arms, features, replay_mode="pairwise", seed=SEED)
    # Secondary replay (per-specification binary mixed-group indicator)
    secondary = run_suite(arms, features, replay_mode="per_spec", seed=SEED + 50000)

    # Split-half stability
    split_rng = np.random.default_rng(SEED + 90000)
    stability = compute_split_half_stability(arms, split_rng, n_draws=N_REPLAYS)

    print("\n=== PRIMARY REPLAY: Pairwise-Replicate Mixed Groups per Attempt (seed=20261214, n=2,000) ===")
    hdr = f"{'B':>3} {'Policy':<16} {'Yield/Att [95% CI]':<26} {'Ratio vs Unif [95% CI]':<26} {'CumRegret':>10} {'SigShare':>9} {'Mix/Mtok':>9} {'Mix/100t':>9}"
    print(hdr)
    print("-" * len(hdr))
    for r in primary["summary"]:
        y_str = f"{r['yield_per_attempt']:5.2f} [{r['yield_ci95_lo']:5.2f}, {r['yield_ci95_hi']:5.2f}]"
        rat_str = f"{r['yield_ratio_vs_uniform']:4.2f}x [{r['ratio_ci95_lo']:4.2f}, {r['ratio_ci95_hi']:4.2f}]"
        print(
            f"{r['budget']:>3d} {r['policy']:<16} {y_str:<26} {rat_str:<26} "
            f"{r['cum_regret_mixed_groups']:>10.1f} {r['signal_repo_budget_share']:>9.4f} "
            f"{r['mixed_groups_per_mtok']:>9.2f} {r['mixed_groups_per_100turns']:>9.2f}"
        )

    print("\n=== SECONDARY REPLAY: Per-Specification Binary Mixed Indicator (seed=20311214, n=2,000) ===")
    for r in secondary["summary"]:
        if r["budget"] == 16:
            y_str = f"{r['yield_per_attempt']:.4f} [{r['yield_ci95_lo']:.4f}, {r['yield_ci95_hi']:.4f}]"
            rat_str = f"{r['yield_ratio_vs_uniform']:4.2f}x [{r['ratio_ci95_lo']:4.2f}, {r['ratio_ci95_hi']:4.2f}]"
            print(
                f"{r['budget']:>3d} {r['policy']:<16} {y_str:<28} {rat_str:<26} "
                f"regret={r['cum_regret_mixed_groups']:5.2f} sig_share={r['signal_repo_budget_share']:.4f}"
            )

    print("\n=== 50/50 SPLIT-HALF BEST-ARM STABILITY (Concentration Fragility) ===")
    for crit, st in stability.items():
        print(
            f"Criterion={crit:<13}: exact_indep={st['exact_independent_agreement']:.4f} (n={st['exact_independent_n']}), "
            f"mc_indep={st['mc_independent_agreement']:.4f} [{st['mc_independent_ci95'][0]:.4f}, {st['mc_independent_ci95'][1]:.4f}], "
            f"sync={st['synchronized_agreement']:.4f} (n=3)"
        )
        print(f"  exact winner shares: {st['exact_winner_share']}")

    print("\n=== SECONDARY TABLE: Cover (1965) Potential-Based Mistake Bound (Primary Replay) ===")
    chdr = f"{'B':>3} {'Policy':<16} {'SigRate':>8} {'E[Loss]':>9} {'E[phi(y)]':>10} {'Max(L-phi)':>11} {'Viol':>5} {'NonVac%':>8}"
    print(chdr)
    print("-" * len(chdr))
    total_violations = 0
    for c in primary["cover"]:
        total_violations += c["bound_violations"]
        print(
            f"{c['budget']:>3d} {c['policy']:<16} {c['mean_signal_rate']:>8.4f} "
            f"{c['mean_cover_expected_loss']:>9.5f} {c['mean_cover_phi_bound']:>10.5f} "
            f"{c['max_excess_loss_minus_phi']:>11.2e} {c['bound_violations']:>5d} "
            f"{100.0*c['non_vacuous_fraction']:>7.1f}%"
        )
    assert total_violations == 0

    # Evaluate pre-registered decision rule (PROTOCOL.md §5)
    b16_bandits = [
        r for r in primary["summary"] if r["budget"] == 16 and r["policy"] in ("Exp3.S", "discounted_UCB", "IGW")
    ]
    best_b16_bandit = max(b16_bandits, key=lambda r: r["yield_ratio_vs_uniform"])
    h2_pass = (best_b16_bandit["yield_ratio_vs_uniform"] >= 1.5) and (best_b16_bandit["ratio_ci95_lo"] > 1.0)
    h3_stability = stability["mixed_count"]["exact_independent_agreement"]
    h3_pass = h3_stability >= 0.80
    if h2_pass and h3_pass:
        verdict = "SUPPORTED"
    else:
        verdict = "NOT_SUPPORTED"

    print("\n=== PRE-REGISTERED DECISION RULE VERDICT ===")
    print(
        f"H1 (Regression 1,653/2,776 & 289 mixed): PASS\n"
        f"H2 (Bandit yield ratio >= 1.5x & 95% CI > 1.0 at B=16): {'PASS' if h2_pass else 'FAIL'} "
        f"(best={best_b16_bandit['policy']}, ratio={best_b16_bandit['yield_ratio_vs_uniform']:.4f}x "
        f"[{best_b16_bandit['ratio_ci95_lo']:.4f}, {best_b16_bandit['ratio_ci95_hi']:.4f}])\n"
        f"H3 (Split-half best-arm stability >= 0.80): {'PASS' if h3_pass else 'FAIL'} "
        f"(exact independent mixed_count={h3_stability:.4f}, mixed_rate={stability['mixed_rate']['exact_independent_agreement']:.4f}, "
        f"rho={stability['rho_per_mtok']['exact_independent_agreement']:.4f})\n"
        f"Cover bound violations across all 40,000 primary sequences: {total_violations}\n"
        f"FINAL VERDICT: {verdict}"
    )

    # Save CSVs and JSON
    with (LOGS_DIR / "replay_summary.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(primary["summary"][0].keys()))
        writer.writeheader()
        writer.writerows(primary["summary"])
        writer.writerows(secondary["summary"])

    with (LOGS_DIR / "cover_summary.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(primary["cover"][0].keys()))
        writer.writeheader()
        writer.writerows(primary["cover"])
        writer.writerows(secondary["cover"])

    payload = {
        "seed": SEED,
        "n_replays": N_REPLAYS,
        "n_bootstrap": N_BOOTSTRAP,
        "budgets": list(BUDGETS),
        "verified_counts": {
            "strict_passes": total_passes,
            "strict_trials": total_trials,
            "mixed_groups": total_mixed,
            "n_arms": len(arms),
        },
        "arm_table": [
            {
                "arm_id": a.arm_id,
                "repo": a.repo,
                "mode": a.mode,
                "is_signal_repo": a.is_signal_repo,
                "n_specs": a.n_specs,
                "full_mixed_count": a.full_mixed_count,
                "mean_pair_mixed_count": float(np.mean(a.pair_mixed_counts)),
                "mean_pair_mixed_rate": float(np.mean(a.pair_mixed_counts)) / a.n_specs,
                "mean_tokens": float(np.mean(a.tokens)),
                "mean_turns": float(np.mean(a.turns)),
            }
            for a in arms
        ],
        "primary_replay": primary["summary"],
        "secondary_replay": secondary["summary"],
        "cover_primary": primary["cover"],
        "cover_secondary": secondary["cover"],
        "split_half_stability": stability,
        "decision": {
            "h1_regression_pass": True,
            "h2_yield_pass": h2_pass,
            "h2_best_bandit_b16": best_b16_bandit,
            "h3_stability_pass": h3_pass,
            "h3_exact_mixed_count_stability": h3_stability,
            "cover_total_violations_primary": total_violations,
            "verdict": verdict,
        },
    }
    (LOGS_DIR / "replay_summary.json").write_text(json.dumps(payload, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
