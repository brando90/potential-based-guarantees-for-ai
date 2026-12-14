"""Exact Cover (1965) potential-function equalizers and EWA aggregation for Experiment 14.

All potentials implemented here have the form:
    phi(y) = min_{h in H} d_H(y, h) + C(H, n),
where y in {-1, +1}^n, d_H(y, h) = (1/n) sum_t 1{y_t != h_t}, and
C(H, n) = 1/2 - E_{eps ~ Unif({-1,+1}^n)}[min_{h in H} d_H(eps, h)] is the exact
Rademacher admissibility slack guaranteeing E[phi(eps)] = 1/2 identically.

For any 2-hypothesis class H = {h_1, h_2} disagreeing on D coordinates, both
C(H, n) and the conditional future potential
    V_t(y_{1:t}) = E_{eps_{t+1:n}}[phi(y_{1:t}, eps_{t+1:n})]
are computed in exact closed form in O(n) time via Binomial expectations,
yielding zero Monte Carlo error and exact equality mu_A(y) = L1_A(y) = phi(y)
on every individual sequence y in {-1, +1}^n and every stream permutation.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.stats import binom


def exact_rademacher_slack_2hyp(n: int, d_disagree: int) -> float:
    """Exact slack C(H, n) = (1/(2n)) * E_{X ~ Bin(D, 1/2)}[|2X - D|]."""
    if n <= 0:
        raise ValueError("n must be positive")
    if not (0 <= d_disagree <= n):
        raise ValueError(f"d_disagree={d_disagree} must be in [0, {n}]")
    if d_disagree == 0:
        return 0.0
    k = np.arange(d_disagree + 1, dtype=np.float64)
    pmf = binom.pmf(k, d_disagree, 0.5)
    return float(np.sum(pmf * np.abs(2.0 * k - d_disagree)) / (2.0 * n))


def _binom_pmf_table(max_d: int) -> List[np.ndarray]:
    """Precompute Bin(d, 0.5) PMFs for d = 0..max_d."""
    table: List[np.ndarray] = []
    for d in range(max_d + 1):
        k = np.arange(d + 1, dtype=np.float64)
        table.append(binom.pmf(k, d, 0.5))
    return table


def _expected_min_2hyp_mistakes(
    m1_so_far: int,
    m2_so_far: int,
    rem_same: int,
    rem_diff: int,
    pmf_table: Sequence[np.ndarray],
) -> float:
    """Exact E[min(m1 + X_S + X_D, m2 + X_S + rem_diff - X_D)].

    Here X_S ~ Bin(rem_same, 0.5) is shared by both hypotheses and factors out
    as rem_same / 2, while X_D ~ Bin(rem_diff, 0.5) is the mistake count of h_1
    on the remaining disagreement coordinates (and rem_diff - X_D for h_2).
    """
    if rem_diff == 0:
        return 0.5 * rem_same + float(min(m1_so_far, m2_so_far))
    k = np.arange(rem_diff + 1, dtype=np.float64)
    pmf = pmf_table[rem_diff]
    mins = np.minimum(m1_so_far + k, m2_so_far + (rem_diff - k))
    return 0.5 * rem_same + float(np.dot(pmf, mins))


@dataclass(frozen=True)
class CoverRunResult:
    """Result of running an exact Cover equalizer on a sequence y in {-1, +1}^n."""

    name: str
    n: int
    d_disagree: int
    slack: float
    phi_value: float
    expected_mistake_rate: float  # mu_A(y) = (1/n) sum_t P(yhat_t != y_t)
    deterministic_l1_loss: float  # (1/n) sum_t 0.5 * |(2*p_t - 1) - y_t|
    realized_mistake_rate: float  # single seeded randomized playout
    max_bound_violation: float    # max(0, mu_A(y) - phi(y))
    abs_equality_error: float     # |mu_A(y) - phi(y)|
    probs_plus: np.ndarray        # p_t = P(yhat_t = +1) for t = 1..n
    step_losses: np.ndarray       # per-step expected mistake / L1 loss in [0, 1]


class TwoHypothesisCoverPotential:
    """Exact Cover (1965) potential for H = {h1, h2} subset {-1, +1}^n."""

    def __init__(self, name: str, h1: np.ndarray, h2: np.ndarray) -> None:
        h1_arr = np.asarray(h1, dtype=np.int8)
        h2_arr = np.asarray(h2, dtype=np.int8)
        if h1_arr.ndim != 1 or h1_arr.shape != h2_arr.shape:
            raise ValueError("h1 and h2 must be 1D arrays of identical length")
        if not np.all(np.isin(h1_arr, (-1, 1))) or not np.all(np.isin(h2_arr, (-1, 1))):
            raise ValueError("h1 and h2 entries must be in {-1, +1}")
        self.name = name
        self.h1 = h1_arr
        self.h2 = h2_arr
        self.n = int(h1_arr.shape[0])
        self.disagree_mask = (self.h1 != self.h2)
        self.d_disagree = int(np.sum(self.disagree_mask))
        self.slack = exact_rademacher_slack_2hyp(self.n, self.d_disagree)
        self._pmf_table = _binom_pmf_table(self.d_disagree)

    def evaluate_phi(self, y: np.ndarray) -> float:
        """Compute phi(y) = min(d_H(y, h1), d_H(y, h2)) + slack."""
        y_arr = np.asarray(y, dtype=np.int8)
        if y_arr.shape != (self.n,):
            raise ValueError(f"Expected length {self.n}, got {y_arr.shape}")
        d1 = float(np.mean(y_arr != self.h1))
        d2 = float(np.mean(y_arr != self.h2))
        return min(d1, d2) + self.slack

    def expected_phi_uniform(self) -> float:
        """Exact E_{eps ~ Unif({-1,+1}^n)}[phi(eps)] (equals 0.5 identically)."""
        rem_same = self.n - self.d_disagree
        exp_min_mistakes = _expected_min_2hyp_mistakes(
            0, 0, rem_same, self.d_disagree, self._pmf_table
        )
        return exp_min_mistakes / self.n + self.slack

    def run_equalizer(
        self,
        y: np.ndarray,
        order: Optional[np.ndarray] = None,
        rng: Optional[np.random.Generator] = None,
    ) -> CoverRunResult:
        """Run exact sequential Cover equalizer in the specified item order.

        Args:
            y: Label sequence in {-1, +1}^n indexed by canonical item IDs 0..n-1.
            order: Optional permutation of 0..n-1 specifying presentation order.
            rng: Optional numpy Generator for a single randomized prediction draw.
        """
        y_arr = np.asarray(y, dtype=np.int8)
        if y_arr.shape != (self.n,):
            raise ValueError(f"Expected y of length {self.n}, got {y_arr.shape}")
        if not np.all(np.isin(y_arr, (-1, 1))):
            raise ValueError("y entries must be in {-1, +1}")

        if order is None:
            ord_idx = np.arange(self.n, dtype=np.int64)
        else:
            ord_idx = np.asarray(order, dtype=np.int64)
            if ord_idx.shape != (self.n,) or len(np.unique(ord_idx)) != self.n:
                raise ValueError("order must be a valid permutation of 0..n-1")

        h1_ord = self.h1[ord_idx]
        h2_ord = self.h2[ord_idx]
        y_ord = y_arr[ord_idx]
        dis_ord = (h1_ord != h2_ord)

        # Suffix counts of remaining agreement / disagreement coordinates after step t
        rem_diff_after = np.zeros(self.n, dtype=np.int64)
        rem_same_after = np.zeros(self.n, dtype=np.int64)
        rd = 0
        rs = 0
        for t in range(self.n - 1, -1, -1):
            rem_diff_after[t] = rd
            rem_same_after[t] = rs
            if dis_ord[t]:
                rd += 1
            else:
                rs += 1

        probs_plus = np.empty(self.n, dtype=np.float64)
        step_losses = np.empty(self.n, dtype=np.float64)
        m1 = 0
        m2 = 0

        for t in range(self.n):
            rd_t = int(rem_diff_after[t])
            rs_t = int(rem_same_after[t])

            # V_t(y_{1:t-1}, +1) and V_t(y_{1:t-1}, -1) (slack cancels in difference)
            m1_plus = m1 + (1 if h1_ord[t] != 1 else 0)
            m2_plus = m2 + (1 if h2_ord[t] != 1 else 0)
            v_plus = _expected_min_2hyp_mistakes(
                m1_plus, m2_plus, rs_t, rd_t, self._pmf_table
            ) / self.n

            m1_minus = m1 + (1 if h1_ord[t] != -1 else 0)
            m2_minus = m2 + (1 if h2_ord[t] != -1 else 0)
            v_minus = _expected_min_2hyp_mistakes(
                m1_minus, m2_minus, rs_t, rd_t, self._pmf_table
            ) / self.n

            # Cover equalizer probability: p_t = 0.5 + (n/2) * (V_t(-1) - V_t(+1))
            p_t = 0.5 + 0.5 * self.n * (v_minus - v_plus)
            p_t = float(np.clip(p_t, 0.0, 1.0))
            probs_plus[t] = p_t

            # Expected mistake probability equals deterministic L1 loss:
            # if y_t == +1: 1 - p_t; if y_t == -1: p_t.
            yt = int(y_ord[t])
            step_losses[t] = (1.0 - p_t) if yt == 1 else p_t

            # Advance cumulative mistakes
            if yt != h1_ord[t]:
                m1 += 1
            if yt != h2_ord[t]:
                m2 += 1

        phi_val = min(m1, m2) / self.n + self.slack
        exp_loss = float(np.mean(step_losses))
        # Explicit deterministic L1 formula: (1/n) sum_t 0.5 * |(2*p_t - 1) - y_t|
        l1_loss = float(np.mean(0.5 * np.abs((2.0 * probs_plus - 1.0) - y_ord)))

        if rng is not None:
            draws = rng.random(self.n)
            yhat = np.where(draws < probs_plus, 1, -1)
            realized = float(np.mean(yhat != y_ord))
        else:
            realized = exp_loss

        return CoverRunResult(
            name=self.name,
            n=self.n,
            d_disagree=self.d_disagree,
            slack=self.slack,
            phi_value=phi_val,
            expected_mistake_rate=exp_loss,
            deterministic_l1_loss=l1_loss,
            realized_mistake_rate=realized,
            max_bound_violation=max(0.0, exp_loss - phi_val),
            abs_equality_error=abs(exp_loss - phi_val),
            probs_plus=probs_plus,
            step_losses=step_losses,
        )


@dataclass(frozen=True)
class EWARunResult:
    """Result of Exponentially Weighted Average aggregation over K Cover experts."""

    k_experts: int
    n: int
    eta: float
    theoretical_regret_bound: float
    expected_mistake_rate: float
    deterministic_l1_loss: float
    best_expert_name: str
    best_expert_loss: float
    realized_regret: float
    bound_violation: float
    final_weights: Dict[str, float]


def run_ewa_aggregate(
    expert_results: Sequence[CoverRunResult],
    y: np.ndarray,
    order: Optional[np.ndarray] = None,
) -> EWARunResult:
    """Run deterministic EWA aggregation over K Cover equalizer experts.

    Uses optimal learning rate eta = sqrt(8 * ln(K) / n), which guarantees
    mu_EWA(y) <= min_k mu_k(y) + sqrt(ln(K) / (2n)) on every individual sequence.
    """
    k = len(expert_results)
    if k < 1:
        raise ValueError("Need at least one expert")
    n = expert_results[0].n
    y_arr = np.asarray(y, dtype=np.int8)
    y_ord = y_arr if order is None else y_arr[np.asarray(order, dtype=np.int64)]

    eta = math.sqrt(8.0 * math.log(k) / n) if k > 1 else 1.0
    regret_bound = math.sqrt(math.log(k) / (2.0 * n)) if k > 1 else 0.0

    cum_losses = np.zeros(k, dtype=np.float64)
    ewa_probs = np.empty(n, dtype=np.float64)
    ewa_losses = np.empty(n, dtype=np.float64)

    for t in range(n):
        # Numerically stable softmax weights
        scaled = -eta * cum_losses
        scaled -= np.max(scaled)
        weights = np.exp(scaled)
        weights /= np.sum(weights)

        p_t = float(sum(weights[j] * expert_results[j].probs_plus[t] for j in range(k)))
        ewa_probs[t] = p_t
        yt = int(y_ord[t])
        ewa_losses[t] = (1.0 - p_t) if yt == 1 else p_t

        for j in range(k):
            cum_losses[j] += expert_results[j].step_losses[t]

    # Final normalized weights after round n
    scaled = -eta * cum_losses
    scaled -= np.max(scaled)
    final_w = np.exp(scaled)
    final_w /= np.sum(final_w)
    final_weights = {expert_results[j].name: float(final_w[j]) for j in range(k)}

    exp_loss = float(np.mean(ewa_losses))
    l1_loss = float(np.mean(0.5 * np.abs((2.0 * ewa_probs - 1.0) - y_ord)))
    best_idx = int(np.argmin([r.expected_mistake_rate for r in expert_results]))
    best_name = expert_results[best_idx].name
    best_loss = expert_results[best_idx].expected_mistake_rate
    realized_regret = exp_loss - best_loss
    violation = max(0.0, realized_regret - regret_bound)

    return EWARunResult(
        k_experts=k,
        n=n,
        eta=eta,
        theoretical_regret_bound=regret_bound,
        expected_mistake_rate=exp_loss,
        deterministic_l1_loss=l1_loss,
        best_expert_name=best_name,
        best_expert_loss=best_loss,
        realized_regret=realized_regret,
        bound_violation=violation,
        final_weights=final_weights,
    )


def azuma_hoeffding_halfwidth(n: int, alpha: float = 0.05, range_width: float = 1.0) -> float:
    """Two-sided (1 - alpha) Azuma-Hoeffding half-width for n bounded martingale steps."""
    return float(range_width * math.sqrt(math.log(2.0 / alpha) / (2.0 * n)))


def top_k_predictor(scores: np.ndarray, k: int) -> np.ndarray:
    """Deterministic top-k binary predictor in {-1, +1} (stable mergesort tie-break)."""
    scores_arr = np.asarray(scores, dtype=np.float64)
    n = len(scores_arr)
    if not (0 <= k <= n):
        raise ValueError(f"k={k} must be in [0, {n}]")
    order = np.argsort(-scores_arr, kind="mergesort")
    h = np.full(n, -1, dtype=np.int8)
    if k > 0:
        h[order[:k]] = 1
    return h


def mc_estimate_expected_phi(
    potential: TwoHypothesisCoverPotential,
    n_draws: int = 5000,
    seed: int = 20261214,
) -> Tuple[float, float]:
    """Unbiased Monte Carlo cross-check of E_{eps ~ Unif({-1,+1}^n)}[phi(eps)]."""
    rng = np.random.default_rng(seed)
    eps = rng.choice(np.array([-1, 1], dtype=np.int8), size=(n_draws, potential.n))
    d1 = np.mean(eps != potential.h1[None, :], axis=1)
    d2 = np.mean(eps != potential.h2[None, :], axis=1)
    vals = np.minimum(d1, d2) + potential.slack
    mean = float(np.mean(vals))
    se = float(np.std(vals, ddof=1) / math.sqrt(n_draws))
    return mean, se


def paired_bootstrap_delta_ci(
    yo: np.ndarray,
    yv: np.ndarray,
    lomo_scores: np.ndarray,
    n_draws: int = 2000,
    seed: int = 20261214,
) -> Tuple[float, float, float]:
    """Paired-bootstrap 95% CI for Delta = phi_diff - phi_mem resampling problem pairs.

    At each bootstrap draw, P problem pairs (yo_i, yv_i, lomo_i) are resampled
    with replacement, the matched D=P difficulty predictor (top P/2 pairs) and
    memorization predictor (orig=+1, var=-1) are evaluated, and Delta is recorded.
    """
    yo_arr = np.asarray(yo, dtype=np.int8)
    yv_arr = np.asarray(yv, dtype=np.int8)
    lomo_arr = np.asarray(lomo_scores, dtype=np.float64)
    n_pairs = len(yo_arr)
    half_p = n_pairs // 2
    n = 2 * n_pairs
    c_half = exact_rademacher_slack_2hyp(n, n_pairs)

    rng = np.random.default_rng(seed)
    deltas = np.empty(n_draws, dtype=np.float64)
    h_mem = np.empty(n, dtype=np.int8)
    h_mem[0::2] = 1
    h_mem[1::2] = -1

    for b in range(n_draws):
        idx = rng.integers(0, n_pairs, size=n_pairs)
        yo_b = yo_arr[idx]
        yv_b = yv_arr[idx]
        s_b = lomo_arr[idx]

        y_b = np.empty(n, dtype=np.int8)
        y_b[0::2] = yo_b
        y_b[1::2] = yv_b

        h_prob = top_k_predictor(s_b, half_p)
        h_diff = np.empty(n, dtype=np.int8)
        h_diff[0::2] = h_prob
        h_diff[1::2] = h_prob

        d_neg = float(np.mean(y_b != -1))
        phi_diff = min(d_neg, float(np.mean(y_b != h_diff))) + c_half
        phi_mem = min(d_neg, float(np.mean(y_b != h_mem))) + c_half
        deltas[b] = phi_diff - phi_mem

    return (
        float(np.mean(deltas)),
        float(np.percentile(deltas, 2.5)),
        float(np.percentile(deltas, 97.5)),
    )
