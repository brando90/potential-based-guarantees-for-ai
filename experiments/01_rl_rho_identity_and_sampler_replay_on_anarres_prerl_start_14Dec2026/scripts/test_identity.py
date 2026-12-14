"""Algebra and denominator checks independent of the checkout of Anarres."""
from itertools import product
from math import isclose
import random

from identity import by_counts, check_expectations, direct, metrics
from regression import SEED


def test_all_binary_masks():
    # Each response can be admitted or masked independently of correctness.
    for g in range(2, 6):
        vectors = list(product((0, 1), repeat=g))
        for rewards, keep in product(vectors, repeat=2):
            a = sum(r * keep[i] for i, r in enumerate(rewards))
            theory = by_counts(g, sum(rewards), a, sum(keep) - a)
            actual = direct(rewards, keep)
            assert actual.keys() == theory.keys()
            assert all(isclose(actual[key], value, abs_tol=1e-13) for key, value in theory.items())


def test_mask_after_baseline():
    r = [1] + [0] * 7
    assert direct(r, [True] * 8)["loo_raw"] == 2
    assert direct(r, [True] + [False] * 7)["loo_raw"] == 1
    assert direct(r, [True] + [False] * 7)["mean_raw"] == 7/8
    assert not any(direct(r, [False] * 8).values())


def test_ratios_and_denominators():
    assert metrics([0, 0], [1, 2])["H"] == 0
    sample = metrics([2, 0], [2, 6])
    assert sample == {"rho": 250000, "H": .5, "empty": .5, "pooled": .25, "macro": .5}
    rng = random.Random(SEED)
    x = [rng.randrange(9) / 8 for _ in range(256)]
    t = [rng.randrange(1, 1000) for _ in x]
    m = metrics(x, t)
    loo = metrics([v*8/7 for v in x], t)
    assert isclose(loo["rho"], 8/7*m["rho"])
    assert isclose(loo["H"], m["H"])


def test_bernoulli():
    for g in (2, 5, 8, 10):
        assert all(max(err) < 1e-12 for err in check_expectations(g).values())


if __name__ == "__main__":
    print(f"seed={SEED}")
    for func in (test_all_binary_masks, test_mask_after_baseline, test_ratios_and_denominators, test_bernoulli):
        func()
        print("PASS", func.__name__)
