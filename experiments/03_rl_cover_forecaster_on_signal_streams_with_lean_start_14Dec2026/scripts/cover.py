"""Exact Cover forecasts and a full-information Hedge benchmark."""

import math
from dataclasses import dataclass
from fractions import Fraction
from itertools import accumulate

SEED = 20261214
N = 256
HALF = N // 2
D = 1 << (N + 1)  # common units per mistake, including odd-length toy examples
ETA = math.sqrt(8 * math.log(4) / N)


def minority(m, k):
    return min(k, m - k)


def correction(m):
    """E|Bin(m,1/2)/m - 1/2| in units of 1/D."""
    h = m // 2
    return math.comb(2 * h, h) * (D >> (2 * h + 1))


def binomial_table(m):
    """Row t, column s stores D * Pr(predict 1 | s ones in t previous bits)."""
    if not 1 <= m <= N:
        raise ValueError(m)
    table = []
    for t in range(m):
        r = m - 1 - t
        # tail[j] = number of r-bit completions with at least j ones
        tail = list(accumulate(math.comb(r, i) for i in range(r + 1)))[::-1] + [0]
        row = []
        for s in range(t + 1):
            j = m // 2 - s
            # f(s+X)-f(s+1+X) is +1 for X >= j (strictly > j for
            # odd m, where equality has zero difference), else -1.
            yes = tail[min(max(j, 0), r + 1)]
            tie = math.comb(r, j) if m % 2 and 0 <= j <= r else 0
            row.append((2 * yes - tie) * (D >> (r + 1)))
        table.append(row)
    return table


def check_table(m, table):
    """Independent backward recursion of unnormalized fair-future sums."""
    future = [minority(m, s) for s in range(m + 1)]
    flip = max(abs(a - b) for a, b in zip(future, future[1:]))
    assert flip <= 1
    for t in reversed(range(m)):
        r = m - t - 1
        for s, p in enumerate(table[t]):
            assert 0 <= p <= D
            assert p == ((1 << r) + future[s] - future[s + 1]) * (D >> (r + 1))
        future = [a + b for a, b in zip(future, future[1:])]
    fair = Fraction(future[0], m << m) + Fraction(correction(m), D)
    assert fair == Fraction(1, 2)
    return fair, flip


def greedy(k, phase, rng, restart):
    """Permute a fixed multiset against phase predictions, using only remaining labels."""
    bits = []
    s = 0
    for t in range(N):
        i = t % HALF
        if i == 0:
            s = 0
        p = phase[i][s]
        if k == 0 or k == N - t:
            y = int(k > 0)
        elif 2 * p == D or (restart and rng.randrange(10) == 0):
            y = rng.randrange(2)
        else:
            y = int(2 * p < D)
        bits.append(y)
        k -= y
        s += y
    assert k == 0
    return bits


@dataclass(frozen=True)
class Score:
    # Cover losses and bounds are mistake counts in integer units of 1/D.
    loss: tuple[int, int]
    bound: tuple[int, int]
    hard: tuple[int, int]
    hedge: float
    best: float


def replay(bits, whole, phase, draws):
    """Score every bit prequentially. Forecast inputs exclude the current bit."""
    s = local = first = 0
    a = b = hard_a = hard_b = 0
    repeat = laplace = mix = 0.0
    last = 0.5
    for t, y in enumerate(bits):
        i = t % HALF
        if t == HALF:
            first, local = s, 0
        p, q = whole[t][s], phase[i][local]
        # Cumulative losses of the constants are s and t-s.
        w0 = math.exp(-ETA * s)
        w1 = math.exp(-ETA * (t - s))
        wr = math.exp(-ETA * repeat)
        wl = math.exp(-ETA * laplace)
        smooth = (s + 1) / (t + 2)
        h = (w1 + wr * last + wl * smooth) / (w0 + w1 + wr + wl)

        a += D - p if y else p
        b += D - q if y else q
        hard_a += (draws[0].getrandbits(N + 1) < p) != y
        hard_b += (draws[1].getrandbits(N + 1) < q) != y
        mix += abs(h - y)
        repeat += abs(last - y)
        laplace += abs(smooth - y)
        s += y
        local += y
        last = y
    assert len(bits) == N
    global_bound = D * minority(N, s) + N * correction(N)
    phase_bound = D * (minority(HALF, first) + minority(HALF, local)) + N * correction(HALF)
    best = min(s, N - s, repeat, laplace)
    return Score((a, b), (global_bound, phase_bound), (hard_a, hard_b), mix / N, best / N)
