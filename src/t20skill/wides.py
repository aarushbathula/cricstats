"""Does it matter that the batting Kalman forecast counts wides, which a batter does not face?

The original forecast (state_space.forecast) stays the published one. This scores it beside the corrected one
(state_space.forecast_faced) on the same players and seasons, with a paired interval for the difference in r."""

import numpy as np
import pandas as pd

from . import forecast, marcel, state_space, varlog
from .config import DRAWS, EVAL_FROM, LAST_SEASON, RESULTS
from .stats import bootstrap_two_way, interval


def main():
    T = marcel.targets(range(EVAL_FROM, LAST_SEASON + 1))
    rows = []
    for s, t in T[T.side == "bat"].groupby("season"):
        d = forecast.visible(s - 1)["d"]
        f = dict(original=state_space.forecast(d, "bat")[0], corrected=state_space.forecast_faced(d))
        rows.append(t.assign(**{k: t.pid.map(x.ss_mean).fillna(0.0) for k, x in f.items()}))
        print("wides", s, flush=True)
    E = pd.concat(rows, ignore_index=True)
    corr = lambda g: dict(
        original=g.original.corr(g.y_runs),
        corrected=g.corrected.corr(g.y_runs),
        difference=g.corrected.corr(g.y_runs) - g.original.corr(g.y_runs),
    )
    r, b = corr(E), bootstrap_two_way(E[["pid", "season", "y_runs", "original", "corrected"]], corr, draws=DRAWS)
    lo, hi = interval(b)
    R = pd.DataFrame([dict(statistic=k, r=r[k], lo=lo[k], hi=hi[k], n=len(E)) for k in r])
    R["agreement"] = E.original.corr(E.corrected)
    R["largest_move"] = float(np.abs(E.original - E.corrected).max())
    R.round(4).to_csv(RESULTS / "drift_wides.csv", index=False)
    varlog.reset("wides")
    varlog.log(
        "wides",
        "y_runs|bat|drift without wides",
        "r minus the original drift forecast",
        r["difference"],
        lo["difference"],
        hi["difference"],
        "secondary",
        "requested after a review found the original counts wides",
    )
    print(R.round(4).to_string(index=False))
