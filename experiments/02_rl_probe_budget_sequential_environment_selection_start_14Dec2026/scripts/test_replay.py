"""Seeded deterministic checks, including scalar implementations independent of C++."""
import itertools
import math

import numpy as np
import pytest

from panel import N, Predictor, check
from release import BASE_SEED, ROOT
from replay import Betting, DELTA, RANGES, UNIFORM, gate, halving, score_bounds, sequential


@pytest.fixture(scope="module")
def betting():
    print("test seed", BASE_SEED)
    assert ROOT.samefile(".")
    return Betting()


def scalar_lower(xs, n):
    def log_bet(mean):
        remaining = len(xs)*mean
        value = 0.
        for i, x in enumerate(xs[:n]):
            q = remaining/(len(xs)-i)
            value += math.log(1 + 0.35*(x-q)/q)
            remaining -= x
        return value

    left = sum(xs[:n])/len(xs)
    right = left + (len(xs)-n)/len(xs)
    for _ in range(35):
        mid = (left+right)/2
        if log_bet(mid) >= math.log(24/DELTA):
            left = mid
        else:
            right = mid
    return left


def test_bets_vs_direct_logs_and_unseen_suffix(betting):
    rng = np.random.default_rng(BASE_SEED)
    x = np.vstack([rng.random((5, N)), rng.binomial(1, .02, (5, N)), np.zeros(N), np.ones(N)])
    for n in (13, 64, 128, 240, 252):
        lo, hi = betting(x, n)
        for data, lower in ((x, lo), (1-x, 1-hi)):
            direct = np.array([scalar_lower(row, n) for row in data])
            assert np.all(lower <= direct+1e-10)
            check(lower, direct, 2**-16+1e-10)
        changed = x.copy()
        changed[:, n:] = 1-changed[:, n:]
        check(betting(changed, n), (lo, hi))
    check(betting(x, N), [x.mean(1)]*2)


def test_finite_population_both_sides(betting):
    perms = np.array([p for p in itertools.product((0., 1.), repeat=10) if sum(p) == 3])
    errors = np.zeros(len(perms), bool)
    for n in range(1, 11):
        lo, hi = betting(perms, n)
        errors |= (lo > .3+1e-12) | (hi < .3-1e-12)
    assert errors.mean() <= DELTA/12


def test_score_box_and_zero_mass():
    rng = np.random.default_rng(BASE_SEED)
    model = Predictor("4b")
    x = rng.uniform(0, 4, (100, 4, N))
    t = rng.uniform(1, 80000, x.shape)
    pop = np.stack([x, x*x, t], axis=-1).mean(-2)
    pad = .1*pop
    lo, hi = score_bounds(model, pop-pad, pop+pad)
    true = model.rank_score(pop)
    assert (lo <= true).all() and (hi >= true).all()
    assert np.isneginf(model.rank_score(np.array([0., 0., 1.])))
    lo, hi = score_bounds(model, pop*0, pop)
    assert np.isneginf(lo).all() and np.isposinf(hi).all()


def test_halving_scalar_whole_groups_and_ties():
    rng = np.random.default_rng(BASE_SEED)
    model = Predictor("1p7")
    m = rng.uniform(.1, 4, (40, 4, N))
    t = rng.integers(1, 98000, m.shape)
    m[0], t[0] = 1., 80000
    draws = np.stack([m, m*m, t], axis=2)
    selected, spent = halving(draws.cumsum(-1), model)
    assert selected[0] == 0
    for j, x in enumerate(draws):
        counts = [UNIFORM["U5"]]*4
        budget = .48*N*sum(x[a, 2, :counts[a]].mean() for a in range(4))
        active = list(range(4))
        for factor in (1/8, 3/8):
            scores = {}
            for a in active:
                while counts[a] < N and x[a, 2, :counts[a]].sum() < budget*factor:
                    counts[a] += 1
                scores[a] = model.rank_score(x[a, :, :counts[a]].mean(-1))
            active = sorted(active, key=lambda a: (-scores[a], a))[:len(active)//2]
        assert selected[j] == active[0]
        assert spent[j] == sum(x[a, 2, :counts[a]].sum() for a in range(4))


def test_stopping_and_census_on_ties(betting):
    model = Predictor("8b")
    x = np.ones((2, 4, 3, N))
    x[:, :, 2] = 60000
    x[0, 1:, 2] = 20
    result = sequential(np.ascontiguousarray(x/RANGES[:, None]), x.cumsum(-1), model, betting, x.mean(-1))
    chosen, cost, counts, _, _ = result
    assert list(chosen) == [0, 0] and counts[0] < N and counts[1] == N
    check(cost, [x[j, :, 2, :counts[j]].sum() for j in (0, 1)])


def test_gate_boundaries():
    data = {"fixed_HL": {"regret": [1.]}, "betting": {"regret": [1.], "agree": [.95], "fraction": [.5]}}
    assert gate(data, "betting")["status"] == "NOT_ESTABLISHED"
    data["crossover"] = {"regret": [1.]}
    assert gate(data, "betting")["status"] == "SUPPORTED"
    data["betting"]["fraction"] = [.50001]
    assert gate(data, "betting")["status"] == "NOT_SUPPORTED"
