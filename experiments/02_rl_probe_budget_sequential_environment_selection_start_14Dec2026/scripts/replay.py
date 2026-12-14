"""Permutation replay. No utility enters any selection function."""
import ctypes as ct
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np

from panel import ARMS, CAP, G, LOO, N, SEEDS, Predictor, outcomes, prospective, streams
from release import BASE_SEED, CACHE, PIN, SPLITS, load, start

DRAWS = 10000
BATCH = 250
UNIFORM = {f"U{p}": math.ceil(p*N/100) for p in (5, 10, 25, 50, 100)}
LOOKS = [13, 26, 64, 96, 128, 160, 192, 224, 240, 248, 252, N]
RANGES = np.array([4, 16, G*CAP])
DELTA = 0.05


class Betting:
    def __init__(self):
        lib = CACHE / "bets.so"
        cmd = ["c++", "-std=c++17", "-O3", "-shared", "-fPIC", "-ffp-contract=off",
               "scripts/bets.cpp", "-o", "data_local/bets.so"]
        print(" ".join(cmd), flush=True)
        subprocess.run(cmd, check=True)
        self.invert = ct.CDLL(str(lib)).bounds
        buf = np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS")
        self.invert.argtypes = [buf, ct.c_int, ct.c_int, ct.c_int, ct.c_double, buf]
        self.invert.restype = None

    def __call__(self, unit, n):
        assert unit.flags.c_contiguous and 0 < n <= unit.shape[-1] <= 256
        out = np.empty((*unit.shape[:-1], 2))
        self.invert(unit, out.size//2, unit.shape[-1], n, 4*3*2/DELTA, out)
        return out[..., 0], out[..., 1]


def score_bounds(model, lo, hi):
    m, sq, t = np.moveaxis(lo, -1, 0)
    M, Sq, T = np.moveaxis(hi, -1, 0)
    valid = (m > 0) & (sq > 0) & (t > 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        # log density has a negative coefficient, coverage a positive one.
        lower = model.slope(1e6*LOO*M/t, np.clip(m*m/Sq, 0., 1.))
        upper = model.slope(1e6*LOO*m/T, np.clip(M*M/sq, 0., 1.))
    return np.where(valid, lower, -np.inf), np.where(valid, upper, np.inf)


def sequential(unit, cumulative, model, betting, population):
    """Compute shadow intervals past stopping only to audit simultaneous coverage."""
    batch = len(unit)
    chosen = np.full(batch, -1)
    stopped = np.full(batch, N)
    excluded, invalid = np.zeros((2, batch), bool)
    for n in LOOKS[:-1]:
        lower, upper = betting(unit, n)
        lo, hi = lower*RANGES, upper*RANGES
        excluded |= ((lo > population+1e-10) | (hi < population-1e-10)).any(axis=(1, 2))
        invalid |= (lo > hi).any(axis=(1, 2))
        left, right = score_bounds(model, lo, hi)
        pred = left.argmax(1)
        idx = np.arange(batch)
        right[idx, pred] = -np.inf
        stop = (left[idx, pred] > right.max(1)) & ~invalid & (chosen < 0)
        chosen[stop], stopped[stop] = pred[stop], n
    # Never consult the reference choice to stop or break ties.
    full = model.rank_score(cumulative[..., -1]/N).argmax(1)
    chosen = np.where(chosen < 0, full, chosen)
    cost = cumulative[np.arange(batch), :, 2, stopped-1].sum(1)
    return chosen, cost, stopped, excluded, invalid


def halving(cumulative, model):
    n0 = UNIFORM["U5"]
    cost = cumulative[:, :, 2, :]
    budget = 0.48*N*cost[:, :, n0-1].sum(1)/n0

    def buy(portion, arms):
        # First cumulative threshold crossing, including the crossing group.
        i = np.arange(len(cost))[:, None]
        spent = cost[i, arms]
        n = np.clip(1+(spent < portion*budget[:, None, None]).sum(-1), n0, N)
        totals = cumulative[i, arms, :, n-1]
        return model.rank_score(totals/n[..., None]), totals[..., 2]

    i = np.arange(len(cost))[:, None]
    first, fees = buy(1/8, np.broadcast_to(np.arange(4), (len(cost), 4)))
    keep = np.sort(np.argsort(-first, axis=1, kind="stable")[:, :2], axis=1)
    final, fees[i, keep] = buy(3/8, keep)
    return keep[i[:, 0], final.argmax(1)], fees.sum(1)


def p95(x):
    return np.quantile(x, 0.95, method="inverted_cdf")


def wilson(k, n):
    if not n:
        return None
    z, p = 1.959963984540054, k/n
    middle = p+z*z/(2*n)
    width = z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))
    return [max(0., (middle-width)/(1+z*z/n)), min(1., (middle+width)/(1+z*z/n))]


def event(mask):
    k, n = int(mask.sum()), len(mask)
    return dict(count=k, denominator=n, rate=k/n if n else None, wilson95=wilson(k, n))


def stats(x):
    x = np.asarray(x, float)
    return [float(x.mean()), float(x.std(ddof=1)/math.sqrt(len(x))) if np.ptp(x) else 0.0]


def evaluate(picks, cost, reference, utility):
    # picks can vary by training budget for the released crossover.
    by_budget = np.broadcast_to(picks[:, None] if picks.ndim == 1 else picks, (DRAWS, utility.shape[1]))
    regret = utility.max(0) - utility[by_budget, np.arange(utility.shape[1])]
    agreement = (by_budget == reference)
    best = regret <= 1e-10
    return dict(agree=stats(agreement.mean(1)), best=stats(best.mean(1)),
                regret=stats(regret.mean(1)), fraction=stats(cost),
                at_most_half=stats(cost <= 0.5), by_budget=[
                    dict(agree=stats(a), best=stats(b), regret=stats(r),
                         arm_counts=np.bincount(arms, minlength=4).tolist())
                    for a, b, r, arms in zip(agreement.T, best.T, regret.T, by_budget.T)])


def gate(metrics, name):
    result = metrics[name]
    observed = result["regret"][0]
    fixed = metrics["fixed_HL"]["regret"][0]
    cross = metrics.get("crossover")
    out = dict(agreement=result["agree"][0] >= .95, tokens=result["fraction"][0] <= .50,
               fixed=observed <= fixed + 1e-10,
               crossover=observed <= cross["regret"][0]+1e-10 if cross else
               (True if observed <= 1e-10 else None))
    out["status"] = ("NOT_SUPPORTED" if False in out.values() else
                     "NOT_ESTABLISHED" if None in out.values() else "SUPPORTED")
    return out


def simulate(scale, model, x, grid, betting):
    seed = BASE_SEED + list(SPLITS).index(scale)
    rng = np.random.Generator(np.random.PCG64(seed))
    print(scale, "seed", seed, "draws", DRAWS, "delta", DELTA, "looks", LOOKS, flush=True)
    population = x.mean(-1)
    true = model.rank_score(population)
    top = int(true.argmax())
    total_cost = int(x[:, 2, :].sum())
    samples = {key: [] for key in [*UNIFORM, "betting", "halving"]}
    errors = {key: [] for key in UNIFORM}
    audit = []
    for offset in range(0, DRAWS, BATCH):
        k = min(BATCH, DRAWS-offset)
        perm = rng.permuted(np.broadcast_to(np.arange(N), (k, 4, N)), axis=2)
        draws = np.take_along_axis(x[None, ...], perm[:, :, None, :], axis=-1)
        cs = draws.cumsum(-1)
        for key, n in UNIFORM.items():
            prefix = cs[..., n-1]/n
            scores = model.rank_score(prefix)
            samples[key].append((scores.argmax(1), cs[:, :, 2, n-1].sum(1)))
            err = scores-true
            top_err = err[:, top].copy()
            err[:, top] = -np.inf
            with np.errstate(invalid="ignore"):
                max_error = np.where(np.isfinite(top_err), err.max(1)-top_err, np.inf)
            mass_error = np.ptp(prefix[..., 0]-population[:, 0], axis=1)
            errors[key].append((max_error, mass_error, (~np.isfinite(scores)).any(1)))
        samples["halving"].append(halving(cs, model))
        unit = np.ascontiguousarray(draws/RANGES[:, None])
        assert np.all((unit >= 0) & (unit <= 1))
        picked, spent, n, excluded, invalid = sequential(unit, cs, model, betting, population)
        samples["betting"].append((picked, spent))
        audit.append((n, excluded, invalid))
    paired = {k: (np.concatenate(a), np.concatenate(b)/total_cost)
              for k, v in samples.items() for a, b in [zip(*v)]}
    assert np.all(paired["U100"][0] == top) and np.all(paired["U100"][1] == 1)
    n, exclusion, empty = (np.concatenate(z) for z in zip(*audit))
    early = n < N
    wrong = paired["betting"][0] != top
    assert np.all(~wrong | (early & exclusion))
    diagnostics = dict(early=event(early), miss=event(early & wrong),
                       conditional_miss=event(wrong[early]), any_exclusion=event(exclusion),
                       any_empty=event(empty), stop_counts={str(j): int((n == j).sum()) for j in LOOKS})
    resolution = {}
    for key, v in errors.items():
        delta, mass, zero = (np.concatenate(z) for z in zip(*v))
        q = max(0., p95(delta))
        resolution[key] = dict(groups=UNIFORM[key], any_zero=zero.mean(), mass=p95(mass),
                               pp=(q*model.factor(grid)).tolist() if np.isfinite(q) else None)
    gap = (np.sort(true)[-1]-np.sort(true)[-2])*model.factor(grid)
    return paired, top, diagnostics, resolution, gap, seed, total_cost


def study(scale, betting):
    x, meta = streams(scale)
    model = Predictor(scale)
    grid, trajectories, warm, end = outcomes(scale)
    utility = trajectories.mean(1)
    predictions = model.predict(model.rank_score(x.mean(-1)), grid)
    released, cross = prospective(scale, meta, utility, predictions)
    samples, ref, audit, resolution, gap, seed, tokens = simulate(scale, model, x, grid, betting)
    for j, a in enumerate(ARMS):
        samples["fixed_"+a] = (np.full(DRAWS, j), np.zeros(DRAWS))
    if released:
        samples["original"] = (np.tile(released["picks"], (DRAWS, 1)), np.ones(DRAWS))
    if cross is not None:
        samples["crossover"] = (np.tile(cross, (DRAWS, 1)), np.ones(DRAWS))
    metrics = {k: evaluate(p, c, ref, utility) for k, (p, c) in samples.items()}
    gates = {k: gate(metrics, k) for k in ("betting", "halving")}
    result = dict(split=SPLITS[scale], seed=seed, grid=grid.tolist(), warm=warm, endpoints=end,
                  cells=meta, probe_tokens=tokens, utility_pp=utility.tolist(),
                  trajectory_pp=trajectories.tolist(), predicted_pp=predictions.tolist(),
                  best=[ARMS[i] for i in utility.argmax(0)], full=ARMS[ref], gap_pp=gap.tolist(),
                  original=released, crossover_bound_pp=[0., float(np.ptp(utility, axis=0).mean())],
                  metrics=metrics, audit=audit, resolution=resolution, gates=gates)
    print(scale, "full", ARMS[ref], "observed", result["best"], "actual lead pp", gap)
    for k, v in metrics.items():
        print(scale, k, *(f"{m}={v[m][0]:.8f}" for m in ("agree", "best", "regret", "fraction")))
    print(scale, "betting diagnostics", json.dumps(audit), "gates", json.dumps(gates), flush=True)
    return result


def main(mode):
    start(mode)
    betting = Betting()
    doc = dict(source=PIN, n=DRAWS, alpha=DELTA, arms=ARMS, groups=N, responses=G, cap=CAP,
               training_seeds=SEEDS, eval_size=1000, agreement_min=.95, cost_max=.50,
               needed=3, scale_count=4, factors=[G, G-1], endpoint_step=128,
               phase=mode, scales={})
    for scale, split in SPLITS.items():
        if (mode == "test") == (split == "test"):
            doc["scales"][scale] = study(scale, betting)
    if mode == "test":
        all_scales = {**load(Path("logs/development.json"))["scales"], **doc["scales"]}
        doc["verdicts"] = {}
        for method in ("betting", "halving"):
            statuses = [r["gates"][method]["status"] for r in all_scales.values()]
            wins, unknown = statuses.count("SUPPORTED"), statuses.count("NOT_ESTABLISHED")
            verdict = "SUPPORTED" if wins >= 3 else "NOT_SUPPORTED" if wins+unknown < 3 else "NOT_ESTABLISHED"
            doc["verdicts"][method] = dict(wins=wins, unknown=unknown, verdict=verdict)
        print("combined", doc["verdicts"])
    Path(f"logs/{mode}.json").write_text(json.dumps(doc, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    main(sys.argv[1])
