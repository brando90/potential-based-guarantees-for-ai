"""Load only the requested scale. Verify released measurements, budgets and forecasts."""
import csv
import json
import math

import numpy as np

from release import STUDY, PROS, STREAMS, load

RESULTS = STUDY / "results"
ARMS = ["HH", "HL", "LH", "LL"]
CELLS = [f"{a}_mixed_{b}_adm" for a in ("high", "low") for b in ("high", "low")]
GRID = np.array([8000000, 16000000, 24000000])
SEEDS = [9001, 9002]
N, G, CAP = 256, 8, 12288
LOO = G / (G-1)
SIZES = {"1p7": 1.7, "4b": 4., "8b": 8., "14b": 14.}
FINAL = PROS / "14b_final_frozen_forecast.json"


def rows(path, scale=None):
    with (RESULTS / path).open() as f:
        return [r for r in csv.DictReader(f) if scale is None or r["scale"] == scale]


def check(a, b, atol=1e-10):
    np.testing.assert_allclose(a, b, rtol=0, atol=atol)


def ids(path):
    with path.open() as f:
        data = [json.loads(line) for line in f if line.strip()]
    keys = {r.get("example_id") or r.get("prompt_id") for r in data}
    assert None not in keys and len(keys) == len(data)
    return keys


def streams(scale):
    folder = "1p7b" if scale == "1p7" else scale
    evaluation = set().union(*(ids(p) for p in (STUDY / "data/heldout_eval").glob("*.jsonl")))
    assert len(evaluation) == 1000
    coords = {r["cell"]: r for r in rows("sensitivity/prerl_coordinate_table.csv", scale)}
    mechanism = {r["cell"]: r for r in rows("mechanism/prerl_rho_h.csv", folder)}
    train, outputs, meta = set(), [], []
    for arm, cell in zip(ARMS, CELLS):
        keys = ids(STUDY / f"data/training_cells/{scale}_{cell}_v4_256.jsonl")
        assert len(keys) == N and not keys & (train | evaluation)
        train.update(keys)
        grouped = {k: [] for k in sorted(keys)}
        payload = load(STREAMS / folder / (cell + ".json"))
        for row in payload["detail"]:
            grouped[row["example_id"]].append(row)
        assert all(len(g) == G and len({r["sample_index"] for r in g}) == G for g in grouped.values())

        def field(k):
            return np.array([[r[k] for r in g] for g in grouped.values()], dtype=float)

        y, keep, tokens = field("math_correct"), 1-field("truncated"), field("num_tokens")
        assert np.isin(y, [0, 1]).all() and np.isin(keep, [0, 1]).all()
        assert (tokens >= 0).all() and (tokens <= CAP).all()
        mass = (abs(y - y.mean(axis=1, keepdims=True)) * keep).sum(axis=1)
        t = tokens.sum(axis=1)
        assert (t > 0).all() and (mass >= 0).all() and (mass <= 4).all() and mass.sum() > 0
        rho = 1e6 * mass.sum() / t.sum()
        h = mass.mean()**2 / (mass**2).mean()
        mixed = np.mean((y.sum(axis=1) > 0) & (y.sum(axis=1) < G))
        for k, v in {"rho": LOO*rho, "H": h, "p_admissible": keep.mean(), "q_mixed": mixed,
                     "baseline_success": y.mean(), "mean_generated_tokens": tokens.mean(),
                     "responses": N*G, "probe_generated_tokens": t.sum()}.items():
            check(float(coords[arm][k]), v)
        for k, v in {"admitted_advantage_mass": mass.sum(), "rho_per_million_generated_tokens": rho,
                     "H_effective_prompt_coverage": h}.items():
            check(float(mechanism[cell][k]), v)
        outputs.append(np.stack([mass, mass**2, t]))
        meta.append(dict(arm=arm, tokens=int(t.sum()), mean_tokens=tokens.mean(), admitted=keep.mean(),
                         centered_mass=mass.sum(), loo_mass=LOO*mass.sum(), rho=LOO*rho, H=h))
    cost = load(RESULTS / "sensitivity/sensitivity_summary.json")["probe_cost"][scale]
    assert cost["responses_and_verifier_calls"] == N*G*4
    assert cost["generated_tokens"] == sum(m["tokens"] for m in meta)
    print(scale, "verified grouped responses against training cells, held-out overlap 0, both normalizations",
          "and published probe cost", cost)
    return np.stack(outputs), meta


def outcomes(scale):
    small = scale in ("1p7", "4b")
    stem = "1p7b_4b" if small else scale
    policies = rows(f"g1/{stem}_policy_summary.csv", scale)
    assert len(policies) == 49 and all(int(r["n"]) == 1000 for r in policies)
    warm, = [float(r["pass_at_1"]) for r in policies if int(r["step"]) == 0]
    endpoint = {r["cell_short"]: 100*float(r["delta_from_pi0"])
                for r in rows(f"g1/{stem}_curves.csv", scale) if int(r["step"]) == 128}
    for a in ARMS:
        pair = [float(r["pass_at_1"]) for r in policies if r["cell_short"] == a and int(r["step"]) == 128]
        assert len(pair) == 2
        check(endpoint[a], 100*(np.mean(pair)-warm))
    if small:
        costs = {(r["cell"], int(r["seed"]), int(r["step"])): float(r["cumulative_generated_action_tokens"])
                 for r in rows("mechanism/1p7b_4b_training_checkpoint_budgets.csv", scale)}
        curves = []
        for cell in CELLS:
            for seed in SEEDS:
                pts = sorted((costs[cell, seed, int(r["step"])], float(r["pass_at_1"])-warm)
                             for r in policies if r["cell"] == cell and int(r["seed"]) == seed)
                assert len(pts) == 6 and min(np.diff([x for x, _ in pts])) > 0
                curves.append([(0., 0.)] + pts)
        support = min(c[-1][0] for c in curves)
        grid = GRID[GRID <= support]
        assert len(grid)
        print(scale, "common support through", int(support), "tokens")
        u = np.array([np.interp(grid, *zip(*c)) for c in curves]).reshape(4, 2, -1)
    else:
        grid = GRID
        score = load(PROS / ("8b_frozen_forecast_score.json" if scale == "8b" else
                             "14b_final_frozen_forecast_score.json"))
        seed_rows = score["observed_seed_trajectories"]
        values = {(r["cell"], int(r["seed"]), r["generated_action_tokens"]):
                  r["observed_utility_fraction"] for r in seed_rows}
        assert len(values) == len(seed_rows) == 24
        u = np.array([[[values[a, s, c] for c in grid] for s in SEEDS] for a in ARMS])
        means = score.get("observed_cell_means", score.get("forecast_vs_observed"))
        for r in means:
            i, j = ARMS.index(r["cell"]), list(grid).index(r["generated_action_tokens"])
            obs = 100*r["observed_utility_fraction"] if "observed_utility_fraction" in r else r["observed_utility_pp"]
            check(100*u[i, :, j].mean(), obs)
    print(scale, "budgets", grid.tolist(), "observed mean utility pp in arm order", (100*u.mean(1)).tolist())
    return grid, 100*u, warm, endpoint


class Predictor:
    """Only pre-outcome model parameters of the final freeze are used to rank."""
    def __init__(self, scale):
        params = load(FINAL)
        assert not params["uses_14b_rl_or_heldout_evaluation"]
        self.b = params["coefficients"]
        self.ref = params["budget_reference_tokens"]
        self.zr = params["standardizers"]["log_joint_signal_density"]
        self.zh = params["standardizers"]["signal_coverage"]
        self.x = math.log(SIZES[scale]/1.7) / math.log(4/1.7)
        assert self.b[3] < 0 < self.b[4]

    def slope(self, rho, h):
        return (self.b[2] + self.b[3]*(np.log(rho)-self.zr["mean"])/self.zr["sd"]
                + self.b[4]*(h-self.zh["mean"])/self.zh["sd"])

    def rank_score(self, moments):
        m, m2, t = np.moveaxis(moments, -1, 0)
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(m > 0, self.slope(1e6*LOO*m/t, m*m/m2), -np.inf)

    def factor(self, grid):
        return 100*grid/(grid+self.ref)

    def predict(self, slopes, grid):
        return 100*(self.b[0]+self.b[1]*self.x) + slopes[..., None]*self.factor(grid)


def prospective(scale, meta, utility, forecasts):
    if scale not in ("8b", "14b"):
        return None, None
    if scale == "8b":
        source = load(PROS / "8b_numerical_forecast.json")
        score = load(PROS / "8b_frozen_forecast_score.json")
        f = load(PROS / "8b_predictor_freeze.json")["formula"]
        b0, bn, bc, bc2, bt, ba = f["coefficients"]
        st = f["standardizers"]
        z = np.log1p(GRID/f["budget_reference_tokens"])
        zz = lambda val, k: (val - st[k]["mean"]) / st[k]["sd"]
        forecasts = np.array([100*(b0 + bn*f["scale_coordinate_8b"] + bc*z + bc2*z*z + z*(
            bt*zz(np.log(m["mean_tokens"]), "log_mean_tokens") + ba*zz(m["admitted"], "p_admissible")))
            for m in meta])
    else:
        source = load(FINAL)
        score = load(PROS / "14b_final_frozen_forecast_score.json")
    assert len(source["predictions"]) == 12
    errors = [abs(forecasts[ARMS.index(r["cell"]), list(GRID).index(r["generated_action_tokens"])]
                  - r["predicted_utility_pp"]) for r in source["predictions"]]
    check(errors, 0)
    picks = forecasts.argmax(0)
    for r in source["rankings"]:
        assert r["predicted_best"] == ARMS[picks[list(GRID).index(r["generated_action_tokens"])]]
    regret = (utility.max(0) - utility[picks, np.arange(len(GRID))]).mean()
    recorded = score["selected_predictor_score"]["mean_allocation_regret_pp"]
    check(regret, recorded)
    print(scale, "original forecast max absolute error pp", max(errors),
          "against freeze, verified original regret pp", recorded)
    cross = None
    if scale == "14b":
        audit = {int(r["budget_tokens"]): r for r in rows("sensitivity/14b_decision_margin_audit.csv")}
        cross = np.array([ARMS.index(audit[c]["success_mixed_crossover_decision"]) for c in GRID])
        for j, c in enumerate(GRID):
            row = audit[c]
            assert row["fixed_HL_decision"] == "HL" and row["rho_H_decision"] == ARMS[picks[j]]
            assert row["observed_best"] == ARMS[utility[:, j].argmax()]
    return dict(regret_pp=recorded, picks=picks.tolist(), max_error_pp=max(errors)), cross
