"""Independent binary-advantage audit on the public train probes. Standard library only."""
from collections import Counter, defaultdict
import csv
from itertools import product
import json
from math import comb, fsum, sqrt
import re
from statistics import fmean

from regression import ROOT, TABLE, original, start

SCALES = {"1p7b": "1.7B", "4b": "4B", "8b": "8B", "14b": "14B"}
CELLS = {"high_mixed_high_adm": "HH", "high_mixed_low_adm": "HL",
         "low_mixed_high_adm": "LH", "low_mixed_low_adm": "LL"}
TOL = 1e-9


def direct(rewards, keep):
    """Explicitly omit the current response from each LOO baseline."""
    g = len(rewards)
    mean = fmean(rewards)
    sq = fsum((r - mean) ** 2 for r in rewards)
    std = {"raw": 1, "pop": sqrt(sq / g), "sample": sqrt(sq / (g - 1))}
    dev = {"mean": [abs(r - mean) for r in rewards],
           "loo": [abs(r - fmean(rewards[:i] + rewards[i + 1:]))
                   for i, r in enumerate(rewards)]}
    return {base + "_" + name: fsum(x / s for x, ok in zip(xs, keep) if ok) if s else 0.
            for base, xs in dev.items() for name, s in std.items()}


def by_counts(g, k, a, b):
    """Closed forms. Count admitted successes and failures separately."""
    if not (g > 1 and 0 <= a <= k <= g and 0 <= b <= g - k):
        raise ValueError("inconsistent group counts")
    n = a * (g - k) + b * k
    spread = sqrt(k * (g - k))
    z = n / spread if spread else 0.
    return {"mean_raw": n / g, "loo_raw": n / (g - 1),
            "mean_pop": z, "loo_pop": z * g / (g - 1),
            "mean_sample": z * sqrt((g - 1) / g), "loo_sample": z * sqrt(g / (g - 1))}


def metrics(masses, tokens):
    assert len(masses) == len(tokens) > 0 and min(tokens) > 0
    total = fsum(masses)
    per_token = total / sum(tokens)
    h = total**2 / (len(masses) * fsum(m*m for m in masses)) if total else 0.
    return {"rho": 1_000_000 * total / sum(tokens), "H": h, "empty": masses.count(0) / len(masses),
            "pooled": per_token, "macro": fmean(m/t for m, t in zip(masses, tokens))}


def check_expectations(g):
    # Integrate over the number correct. Permutation symmetry fixes the unmasked sum at each K.
    masses = [direct([1]*k + [0]*(g-k), [True]*g) for k in range(g+1)]
    errors = defaultdict(list)
    for j in range(101):
        p = j / 100
        prob = [comb(g, k) * p**k * (1-p)**(g-k) for k in range(g+1)]
        for name, factor in [("mean_raw", g-1), ("loo_raw", g)]:
            observed = fsum(w*m[name] for w, m in zip(prob, masses))
            errors[name].append(abs(observed - 2 * factor * p * (1-p)))
    return errors


def reference(path):
    return {(r["scale"], r["cell"]): r for r in csv.DictReader(original(path).decode().splitlines())}


def config_check():
    configs = sorted((ROOT / "configs").glob("*/*.yaml"))
    expected = {"use_leave_one_out_baseline": "true", "normalize_rewards": "false",
                "overlong_filtering": "true", "num_generations_per_prompt": "8",
                "math_verify_impl": "hf_math_verify"}
    assert len(configs) == 32
    for path in configs:
        text = path.read_text()
        for key, value in expected.items():
            assert re.findall(rf"^\s*{key}: +(\S+)", text, re.M) == [value], (path.name, key)
    print(f"Qwen3 Base OpenR1-Math configs={len(configs)}", expected)


def jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def load_cell(scale, cell, test_ids, test_hashes):
    short = "1p7" if scale == "1p7b" else scale
    rows = jsonl(ROOT / f"data/training_cells/{short}_{cell}_v4_256.jsonl")
    probe = json.loads((ROOT / f"data/prerl_measurements/{scale}/{cell}.json").read_text())
    groups = defaultdict(list)
    for row in probe["detail"]:
        groups[row["example_id"]].append(row)
    ids = {r["example_id"] for r in rows}
    assert len(ids) == len(rows) == len(probe["groups"]) == probe["summary"]["groups"] == 256
    assert len(probe["detail"]) == probe["summary"]["rows"] == 2048
    assert ids == groups.keys() == {r["example_id"] for r in probe["groups"]}
    assert ids.isdisjoint(test_ids)
    assert test_hashes.isdisjoint(r["normalized_prompt_sha256"] for r in rows)
    for item in probe["groups"]:
        samples = groups[item["example_id"]]
        assert sorted(r["sample_index"] for r in samples) == list(range(8))
        assert all(type(r[key]) is bool for r in samples for key in ("math_correct", "truncated"))
        assert all(type(r["num_tokens"]) is int and r["num_tokens"] >= 0 for r in samples)
        assert sum(r["math_correct"] for r in samples) == item["successes"]
        assert sum(r["truncated"] for r in samples) / len(samples) == item["truncation_rate"]
    return groups


def cell_metrics(groups, errors, counts):
    mean, loo, tokens = [], [], []
    for samples in groups.values():
        r = [int(row["math_correct"]) for row in samples]
        mask = [not row["truncated"] for row in samples]
        g, k = len(r), sum(r)
        counts[g] += 1
        tokens.append(sum(row["num_tokens"] for row in samples))
        for label, keep in (("all", [True]*g), ("admit", mask)):
            a = sum(x for x, valid in zip(r, keep) if valid)
            actual = direct(r, keep)
            expected = by_counts(g, k, a, sum(keep)-a)
            for key, value in actual.items():
                errors[label + "/" + key].append(abs(value - expected[key]))
            if label == "admit":
                mean.append(expected["mean_raw"])
                loo.append(expected["loo_raw"])
    return metrics(mean, tokens), metrics(loo, tokens), sum(tokens)


def report_errors(title, errors):
    print(title, "n   max_abs_error   mean_abs_error")
    for key, xs in errors.items():
        print(f"{key:25s} {len(xs):5d} {max(xs):.16g} {fmean(xs):.16g}")
    return max(max(xs) for xs in errors.values())


def run():
    start()
    config_check()
    test = [r for path in sorted((ROOT / "data/heldout_eval").glob("*.jsonl")) for r in jsonl(path)]
    ids = {r["example_id"] for r in test}
    hashes = {r["normalized_prompt_sha256"] for r in test}
    assert len(ids) == len(test) == 1000 and all(hashes)
    mechanism = reference(TABLE)
    sensitivity = reference("results/sensitivity/prerl_coordinate_table.csv")
    assert set(mechanism) == set(product(SCALES, CELLS))
    assert len(sensitivity) == len(mechanism) == len(list((ROOT / "data/prerl_measurements").glob("*/*.json")))
    errors, delta, counts = defaultdict(list), defaultdict(list), Counter()
    print("train | scale | cell | groups | tokens | mean rho | LOO rho | H | empty | "
          "pooled mean/token | macro mean/token | pooled LOO/token | macro LOO/token")
    for scale, model in SCALES.items():
        seen = set()
        for cell, label in CELLS.items():
            groups = load_cell(scale, cell, ids, hashes)
            assert seen.isdisjoint(groups)
            seen.update(groups)
            mean, loo, tokens = cell_metrics(groups, errors, counts)
            ref = mechanism[scale, cell]
            aux = sensitivity["1p7" if scale == "1p7b" else scale, label]
            assert tokens == float(aux["probe_generated_tokens"])
            assert int(ref["responses"]) == int(aux["responses"]) == sum(map(len, groups.values()))
            for name, value, target in (
                ("mean rho / mechanism", mean["rho"], ref["rho_per_million_generated_tokens"]),
                ("mean H / mechanism", mean["H"], ref["H_effective_prompt_coverage"]),
                ("loo rho / sensitivity", loo["rho"], aux["rho"]),
                ("loo H / sensitivity", loo["H"], aux["H"]),
                ("loo rho / mechanism", loo["rho"], ref["rho_per_million_generated_tokens"]),
                ("mean rho / sensitivity", mean["rho"], aux["rho"]),
                ("H loo / mean", loo["H"], mean["H"]),
            ):
                delta[name].append(abs(value - float(target)))
            print(f"train | {model} | {label} | {len(groups)} | {tokens} | "
                  f"{mean['rho']:.6f} | {loo['rho']:.6f} | {mean['H']:.6f} | {mean['empty']:.8f} | "
                  f"{mean['pooled']:.9e} | {mean['macro']:.9e} | {loo['pooled']:.9e} | {loo['macro']:.9e}")
        print(f"{model} disjoint quadrants train IDs={len(seen)}")
    print(f"test n={len(test)} train/test overlap IDs=0 normalized_prompt_sha256=0")
    print(f"train cells={len(mechanism)} n_groups={sum(counts.values())} responses={sum(g*n for g,n in counts.items())}")
    max_error = report_errors("Group identity", errors)
    for g, n in sorted(counts.items()):
        print(f"G={g} n={n} LOO/mean={g}/{g-1}  E[all LOO]=2G p(1-p)  E[all mean]=2(G-1) p(1-p)")
        print("Binomial sum p=j/100 j=0,...,100")
        max_error = max(max_error, report_errors("Expectation", check_expectations(g)))
    report_errors("Cell difference", delta)
    print(f"absolute tolerance={TOL} max_identity_error={max_error:.16g}")
    print("H1", "SUPPORTED" if max_error < TOL and max(delta["mean rho / mechanism"]) <= TOL
          else "NOT_SUPPORTED")


if __name__ == "__main__":
    run()
