"""Ablation: how much of a forecast is just shrinkage? Raw rates, shrunk rates, and raw rates x log(sample size), each
with OLS and a random forest, on the runs target."""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

from . import forecast as F
from .config import EVAL_FROM, RESULTS
from .stats import demean


def chain(D, cols, learner):
    out = pd.Series(np.nan, index=D.index)
    for _, g in D.groupby("side"):
        for s in sorted(x for x in g.season.unique() if x >= EVAL_FROM):
            train, test = g[g.season < s], g[g.season == s]
            if learner == "ols":
                out[test.index] = F.fit_predict("ols", None, train, test, cols, "y_runs")
            else:
                m = RandomForestRegressor(
                    n_estimators=500, min_samples_leaf=20, max_features=0.5, n_jobs=1, random_state=0
                )
                out[test.index] = m.fit(train[cols].values, train.y_runs.values).predict(test[cols].values)
    return out


def main():
    cols = ["effect_pooled", "effect_split"] + F.RATE + ["y_runs"]
    S, R = (demean(F.build(shrunk=b, extras=False)[0], cols) for b in (True, False))
    for c in F.RATE:
        R[c + "_x_n"] = R[c] * (R.log_recent - R.log_recent.mean())
    sets = {
        "shrunk": (S, F.RATE + F.SIZE),
        "raw": (R, F.RATE + F.SIZE),
        "raw + raw x log n": (R, F.RATE + F.SIZE + [c + "_x_n" for c in F.RATE]),
    }
    rows = []
    for name, (D, c) in sets.items():
        for learner in ("ols", "forest"):
            E = D.assign(p=chain(D, c, learner))[D.season >= EVAL_FROM]
            rows += [
                dict(features=name, learner=learner, side=side, n=len(g), r=g.p.corr(g.y_runs))
                for side, g in E.groupby("side")
            ]
    T = pd.DataFrame(rows).round(4)
    T.to_csv(RESULTS / "shrinkage_ablation.csv", index=False)
    print(T.pivot_table(index=["features", "learner"], columns="side", values="r").round(3).to_string())
