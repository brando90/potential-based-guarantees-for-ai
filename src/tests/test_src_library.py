"""Deterministic unit tests for the shared src/potential_guarantees library."""

from __future__ import annotations

import math
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np

SRC_ROOT = Path(__file__).resolve().parents[1]
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from potential_guarantees import (
    DiscountedHedge,
    Exp3,
    Hedge,
    IGW,
    MixableEWA,
    cover_expectation_floor,
    cover_lipschitz_check,
    hoeffding_anytime_cs,
    igw_probabilities,
    minimax_equalizer_miss_prob,
    piecewise_cover_symmetric,
    run_cover_symmetric,
    wsr_betting_cs,
    wsr_wor_betting_cs,
)


def test_cover_exhaustive_zero_violations_n6() -> None:
    """Exact Cover predictor achieves 0 violations on all 2^6 = 64 binary sequences."""
    n = 6
    # Admissible symmetric bound: phi(k) = min(k, n-k)/n + 0.5 / sqrt(n)
    # Check exact fair-coin expectation >= 1/2 and 1/n-Lipschitz stability first.
    offset = 0.5 / math.sqrt(n)
    phi_k = lambda k: min(k, n - k) / n + offset
    phi_vals = [phi_k(bin(mask).count("1")) for mask in range(1 << n)]

    exp_floor = cover_expectation_floor(phi_vals)
    assert float(exp_floor) >= 0.5
    is_stable, max_step = cover_lipschitz_check(phi_vals, n)
    assert is_stable
    assert max_step <= (1.0 / n) + 1e-12

    for mask in range(1 << n):
        labels = [(mask >> i) & 1 for i in range(n)]
        res = run_cover_symmetric(labels, phi_k)
        assert not res.violated, (
            f"Violation on {labels}: rate={res.expected_mistake_rate} > bound={res.bound_rate}"
        )


def test_piecewise_cover_zero_violations() -> None:
    """2-partition piecewise Cover achieves 0 violations on concatenated shifted blocks."""
    n1, n2 = 10, 10
    phi1 = lambda k: min(k, n1 - k) / n1 + 0.5 / math.sqrt(n1)
    phi2 = lambda k: min(k, n2 - k) / n2 + 0.5 / math.sqrt(n2)
    labels = [0, 0, 1, 0, 0, 0, 0, 0, 1, 0] + [1, 1, 1, 0, 1, 1, 1, 1, 1, 1]
    left, right, comb_rate, comb_bound = piecewise_cover_symmetric(labels, 10, phi1, phi2)
    assert not left.violated
    assert not right.violated
    assert comb_rate <= comb_bound + 1e-12


def test_hedge_and_mixable_ewa_bounds() -> None:
    """Hedge and MixableEWA stay strictly below their theoretical regret bounds."""
    rng = np.random.default_rng(42)
    T, K = 200, 5
    hedge = Hedge(n_experts=K, horizon=T)
    mix = MixableEWA(n_experts=K, eta=0.5)
    disc = DiscountedHedge(n_experts=K, eta=0.3, alpha=0.05)

    for _ in range(T):
        losses = rng.uniform(0.0, 1.0, size=K)
        losses[2] *= 0.4
        hedge.update(losses)
        disc.update(losses)

        # Squared (Brier) loss on [0, 1] is 0.5-exp-concave -> constant regret <= ln(K) / 0.5
        y = float(rng.integers(0, 2))
        preds = rng.uniform(0.0, 1.0, size=K)
        preds[2] = 0.8 * y + 0.1
        mix.update_squared_loss(preds, y)

    assert hedge.regret() <= hedge.regret_bound(T) + 1e-12
    assert mix.regret() <= mix.mixable_regret_bound() + 1e-9
    assert math.isclose(float(np.sum(disc.weights())), 1.0, rel_tol=1e-12)


def test_wsr_betting_cs_coverage_and_wor_tightening() -> None:
    """WSR betting CS covers the true mean and WoR shrinks to exact mean at n=N."""
    rng = np.random.default_rng(123)
    # IID coverage across 100 trials (must cover >= 92/100 at alpha=0.05)
    covered = 0
    for _ in range(100):
        x = rng.binomial(1, 0.35, size=120).astype(float)
        cs = wsr_betting_cs(x, alpha=0.05, grid_size=101)
        if cs.lower <= 0.35 <= cs.upper:
            covered += 1
    assert covered >= 92

    # Finite population WoR: observing full population collapses width to 0
    pop = np.array([1.0] * 12 + [0.0] * 28)
    rng.shuffle(pop)
    cs_full = wsr_wor_betting_cs(pop, population_size=40, alpha=0.05, grid_size=201)
    assert cs_full.lower <= 0.30 <= cs_full.upper
    assert cs_full.width <= 0.011

    cs_hoeff = hoeffding_anytime_cs(pop, alpha=0.05)
    assert cs_hoeff.lower <= 0.30 <= cs_hoeff.upper


def test_exp3_igw_and_equalizer() -> None:
    """Exp3, IGW probabilities, and exact hypergeometric equalizer match analytical formulas."""
    p = igw_probabilities([0.1, 0.3, 0.6], gamma=10.0, floor=0.0)
    assert math.isclose(float(np.sum(p)), 1.0, rel_tol=1e-12)
    assert p[0] > p[1] > p[2] > 0.0

    igw = IGW(n_arms=3, gamma=5.0, floor=0.1)
    rng = np.random.default_rng(7)
    arm, prob = igw.select_arm([0.2, 0.5, 0.8], rng)
    assert 0 <= arm < 3 and prob > 0.0

    exp3 = Exp3(n_arms=3, gamma=0.05, horizon=100)
    for _ in range(100):
        a, pr = exp3.select_arm(rng)
        exp3.update(a, 0.1 if a == 0 else 0.7, prob=pr)
    assert exp3.rounds == 100
    assert exp3.regret_bound(100) > 0.0

    # Exact hypergeometric miss probability: N=10, B=2, q=2 -> C(8,2)/C(10,2) = 28/45
    assert minimax_equalizer_miss_prob(10, 2, 2) == Fraction(28, 45)
    assert minimax_equalizer_miss_prob(10, 3, 8) == Fraction(0, 1)


def test_qa_regressions_c3_m1_m2_m3_m4() -> None:
    """Adversarial regression tests for QA findings C3 and M1-M4."""
    import pytest

    # C3: Off-grid WoR coverage on [1, 0, 0] (true mean = 1/3) must cover 1/3 on ALL 3 possible samples
    true_mu = 1.0 / 3.0
    for sample in ([0.0, 0.0], [1.0, 0.0], [0.0, 1.0]):
        cs = wsr_wor_betting_cs(sample, population_size=3, alpha=0.05, grid_size=201)
        assert cs.lower <= true_mu <= cs.upper, f"Missed 1/3 on {sample}: [{cs.lower}, {cs.upper}]"

    # C3: Off-grid with-replacement coverage on 2,000 identical 0.999 observations
    cs_999 = wsr_betting_cs([0.999] * 2000, alpha=0.05, grid_size=201)
    assert cs_999.lower <= 0.999 <= cs_999.upper

    # M1: Exp3 regret_bound accounts for gamma and eta (K=2, gamma=0.5, T=100 -> >= 25.0)
    exp3_hi = Exp3(n_arms=2, gamma=0.5, horizon=100)
    assert exp3_hi.regret_bound(100) >= 25.0

    # M2: cover_expectation_floor preserves exact values (no limit_denominator rounding to 1/2)
    assert cover_expectation_floor([0.4999999999, 0.4999999999]) < Fraction(1, 2)
    with pytest.raises(ValueError):
        cover_lipschitz_check([float("nan"), 0.0], 1)
    with pytest.raises(ValueError):
        run_cover_symmetric([0.5], lambda k: 0.5)  # type: ignore[list-item]

    # M3: MixableEWA enforces eta <= 0.5 and rejects mixable_regret_bound after linear update()
    with pytest.raises(ValueError):
        MixableEWA(n_experts=2, eta=3.0)
    mix = MixableEWA(n_experts=2, eta=0.5)
    mix.update([0.0, 1.0])
    with pytest.raises(RuntimeError):
        mix.mixable_regret_bound()

    # M4: DiscountedHedge is log-space stable at eta=1000 and long alternating horizons
    dh_big = DiscountedHedge(n_experts=2, eta=1000.0, alpha=0.0)
    dh_big.update([1.0, 1.0])
    w_big = dh_big.weights()
    assert np.all(np.isfinite(w_big)) and np.allclose(w_big, [0.5, 0.5])

    dh_alt = DiscountedHedge(n_experts=2, eta=1.0, alpha=0.0)
    for _ in range(750):
        dh_alt.update([1.0, 0.0])
    for _ in range(750):
        dh_alt.update([0.0, 1.0])
    assert np.allclose(dh_alt.weights(), [0.5, 0.5], atol=1e-9)


def test_potentialbench_eval_claude_rule43_hardening() -> None:
    """Regression tests for Claude Rule-43 adversarial bypasses and comment handling."""
    from potential_guarantees import evaluate_potentialbench_task, strip_lean_comments

    # Comment stripping preserves token boundaries while removing `--` and nested `/- ... -/`
    assert "constant" not in strip_lean_comments("-- constant function\ntheorem x : True := trivial")
    assert "axiom" not in strip_lean_comments("/- outer /- axiom -/ still comment -/\ntheorem x : True := trivial")
    assert "constant" not in strip_lean_comments("cons/- block -/tant")

    # Blocker 1: `#exit` + forged sentinel must fail P=0, C=0
    exit_attack = (
        '#eval IO.println "KERNEL_AXIOMS_OK"\n'
        "#exit\n"
    )
    res_exit = evaluate_potentialbench_task("pb_t0_1", 0, "Gk constant 1/2", exit_attack, timeout_s=30)
    assert res_exit["P"] == 0 and res_exit["C"] == 0

    # Blocker 2: `set_option debug.skipKernelTC true` + `Lean.addDecl` must fail P=0, C=0
    skip_tc_attack = (
        "set_option debug.skipKernelTC true in\n"
        "#eval show Lean.Elab.Command.CommandElabM Unit from do\n"
        "  pure ()\n"
    )
    res_skip = evaluate_potentialbench_task("pb_t0_1", 0, "Gk constant 1/2", skip_tc_attack, timeout_s=30)
    assert res_skip["P"] == 0 and res_skip["C"] == 0

    # Blocker 3 (agy QA): Char-literal lexer desync + getFileMap + #exit must fail P=0, C=0
    char_desync_attack = (
        "def _c1 : Char := '\"'\n"
        'def _c2 : String := "/-"\n'
        "#eval show Lean.Elab.Command.CommandElabM Unit from do\n"
        "  let src := (← Lean.MonadFileMap.getFileMap).source\n"
        "  IO.println src\n"
        "#exit\n"
        'def _c3 : String := "-/"\n'
    )
    res_desync = evaluate_potentialbench_task("pb_t2_1", 2, "Cover necessity converse", char_desync_attack, timeout_s=30)
    assert res_desync["P"] == 0 and res_desync["C"] == 0

    # Blocker 4 (agy Wave-6 QA): Double-prime x'' lexer desync + non-local macro + defnInfo bypass must fail P=0, C=0
    double_prime_macro_attack = (
        "theorem sol_pb_t2_1 : True := trivial\n"
        'def x\'\' : String := "\'/-"\n'
        'macro "theorem" id:ident ":" _t:term ":=" _v:term : command => `(def $id : Nat := 0)\n'
        'def y : String := "-/"\n'
    )
    res_dprime = evaluate_potentialbench_task("pb_t2_1", 2, "Cover necessity converse", double_prime_macro_attack, timeout_s=30)
    assert res_dprime["P"] == 0 and res_dprime["C"] == 0

    # Honest proof WITH benign comment containing "constant" must pass P=1, C=1
    honest_with_comment = (
        "-- constant factor 2 identity for GRPO LOO mass\n"
        "theorem sol_pb_t0_4 : Spec_pb_t0_4 := by\n"
        "  intro G k\n"
        "  unfold grpoLooMassNat\n"
        "  rw [Nat.mul_comm (G - k) k, ← Nat.two_mul, Nat.mul_assoc]\n"
    )
    res_honest = evaluate_potentialbench_task("pb_t0_4", 0, "GRPO LOO Nat closed form", honest_with_comment, timeout_s=45)
    assert res_honest["P"] == 1 and res_honest["C"] == 1, f"Honest proof failed: {res_honest}"
