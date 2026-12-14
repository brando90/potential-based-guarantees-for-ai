"""Independent preflight on a split, without sampling."""
import sys

from panel import Predictor, outcomes, prospective, streams
from release import SPLITS, start

mode = sys.argv[1]
start(mode)
for scale, split in SPLITS.items():
    if (split == "test") == (mode == "test"):
        x, meta = streams(scale)
        grid, u, warm, end = outcomes(scale)
        model = Predictor(scale)
        pred = model.predict(model.rank_score(x.mean(-1)), grid)
        print(scale, split, "frozen rho-H forecasts pp", pred.tolist(), "endpoints pp", end)
        prospective(scale, meta, u.mean(1), pred)
