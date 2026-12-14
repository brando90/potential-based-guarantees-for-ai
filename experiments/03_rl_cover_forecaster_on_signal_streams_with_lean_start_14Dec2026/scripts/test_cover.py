import itertools
import math
import random

import pytest

from cover import (D, ETA, HALF, N, SEED, binomial_table, check_table,
                   correction, greedy, minority, replay)
from streams import G, admitted_mass, extract


def group(key, hits, admitted):
    return [dict(example_id=key, sample_index=i, math_correct=i < hits,
                 truncated=i not in admitted) for i in range(G)]


def test_masks_and_join():
    # One retained failure is enough if even one masked response passed.
    rows = group("present", 1, [1]) + group("absent", 4, [])
    data = dict(groups=[dict(example_id="absent"), dict(example_id="present")], detail=rows)
    assert extract(data) == ([0, 1], 1 / 8, 2, False)
    for hits in [0, G]:
        assert admitted_mass(group("constant", hits, range(G))) == (0, False)
    with pytest.raises(AssertionError):
        extract(dict(data, detail=rows[1:]))


@pytest.mark.parametrize("m", [*range(1, 21), HALF, N])
def test_every_prefix(m):
    check_table(m, binomial_table(m))


def test_small_cube():
    for m in range(1, 11):
        table = binomial_table(m)
        for bits in itertools.product(range(2), repeat=m):
            s = loss = 0
            for t, y in enumerate(bits):
                p = table[t][s]
                loss += abs(p - y * D)
                s += y
            assert loss == D * minority(m, s) + m * correction(m)


def test_replay_and_hedge():
    rng = random.Random(SEED)
    a, b = binomial_table(N), binomial_table(HALF)
    for k in (0, 1, HALF, N - 1, N):
        for restart in (0, 1):
            bits = greedy(k, b, rng, restart)
            assert len(bits) == N and sum(bits) == k
            result = replay(bits, a, b, (rng, rng))
            assert result.loss == result.bound
            # Score a second implementation using normalized multiplicative updates.
            weights = [1.0] * 4
            losses = [0.0] * 4
            total = 0
            for t, y in enumerate(bits):
                forecasts = [0, 1, bits[t-1] if t else 0.5, (1 + sum(bits[:t])) / (t + 2)]
                for i, p in enumerate(forecasts):
                    losses[i] += abs(p - y)
                errs = [abs(p - y) for p in forecasts]
                total += sum(w * e for w, e in zip(weights, errs)) / sum(weights)
                weights = [w * math.exp(-ETA * e) for w, e in zip(weights, errs)]
            assert abs(total / N - result.hedge) < 1e-14
            assert result.best == min(losses) / N
    flip = replay([0] * HALF + [1] * HALF, a, b, (rng, rng))
    assert flip.loss == (D * HALF + N * correction(N), N * correction(HALF))
