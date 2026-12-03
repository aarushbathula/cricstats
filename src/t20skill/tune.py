"""Ridge penalties, chosen on seasons <= 2012 only: fit on seasons < s, score season s, for s in 2010-2012.

Prints the grids; penalties.json holds the chosen values and is not rewritten. The surface is flat: player effects
improve per-delivery error by under 0.1%."""

import itertools

import numpy as np

from . import asof, context
from .config import BURN_IN_END, JOINT, SPLIT
from .effects import fit_effects

FOLDS = (2010, 2011, 2012)
HALF_LIVES = (1.5, 3.0, None)
JOINT_GRID = ([400, 800, 1600, 3200, 6400, 12800], [200, 400, 800, 1600, 3200])
RUNS_GRID, WICKET_GRID = [50, 100, 200, 400, 800, 1600, 3200], [400, 1600, 6400, 25600, 102400, 409600]


def burn_in(spec, cache=None):
    d = context.frame(asof.AsOf(spec, BURN_IN_END), cache)
    return d.assign(xw=d.x - d.xr)


def predictions(d, target, batter, bowler, half_life):
    """Out-of-sample phase mean + player effects, one array per fold."""
    out = {}
    for s in FOLDS:
        train, test = d[d.season < s], d[d.season == s]
        e = fit_effects(train, train[target], s - 1, batter, bowler, half_life)
        out[s] = (
            test.phase.map(train.groupby("phase")[target].mean()).values
            + test.batter_pid.map(e.bat_eff).fillna(0).values
            - test.bowler_pid.map(e.bowl_eff).fillna(0).values
        )
    return out


def mse(d, target, pred):
    return float(np.mean(np.concatenate([(d[d.season == s][target].values - pred[s]) ** 2 for s in FOLDS])))


def main():
    d = burn_in(JOINT)
    best = min(
        (mse(d, "x", predictions(d, "x", b, w, h)), b, w, h)
        for b, w in itertools.product(*JOINT_GRID)
        for h in (1.5, 3.0, 1e9)
    )
    print("joint", best)
    d = burn_in(SPLIT)
    for h in HALF_LIVES:
        pick = {
            t: min(
                (
                    (mse(d, t, p), b, w, p)
                    for b, w in itertools.product(grid, grid)
                    for p in [predictions(d, t, b, w, h)]
                ),
                key=lambda v: v[0],
            )
            for t, grid in (("xr", RUNS_GRID), ("xw", WICKET_GRID))
        }
        print(
            "split",
            h,
            {t: v[:3] for t, v in pick.items()},
            mse(d, "x", {s: pick["xr"][3][s] + pick["xw"][3][s] for s in FOLDS}),
        )
