"""Predictors for a player's season k+1, built only from deliveries visible as of season k."""

import numpy as np
import pandas as pd

from .config import OTHER_LEAGUE_WEIGHT
from .stats import shrink

KEY = {"bat": "batter_pid", "bowl": "bowler_pid"}
SIGN = {"bat": 1.0, "bowl": -1.0}  # every quantity is signed so that + is good for the player


def history(h, side, shrunk=True, centre=True):
    """Per-ball runs, boundary, dot and wicket rates from a history frame, and the deliveries behind them.
    centre: subtract the league x season mean of the same frame first, so scoring-era shifts earn no credit."""
    rate = shrink if shrunk else (lambda total, n, s2: total / n)
    h = h[h.faced == 1] if side == "bat" else h
    v = pd.DataFrame(
        {
            "runs": h.runs_bat if side == "bat" else h.R,
            "bnd": h.is_boundary * 1.0,
            "dot": ((h.runs_bat if side == "bat" else h.R) == 0) * 1.0,
            "wk": h.W,
        }
    )
    if centre:
        v = v - v.groupby([h.league.values, h.season.values]).transform("mean")
    g, n = v.groupby(h[KEY[side]]), h.groupby(KEY[side]).size()
    sign = dict(runs=1, bnd=1, dot=-1, wk=-1)
    return pd.DataFrame({c: SIGN[side] * sign[c] * rate(g[c].sum(), n, v[c].var()) for c in v}), n


def demeaned(d):
    """d: pooled as-of frame. Removes league x season x phase means from xr and adds the delivery weight w."""
    d = d.copy()
    d["xr"] -= d.groupby(["league", "season", "phase"]).xr.transform("mean")
    d["w"] = np.where(d.league == "ipl", 1.0, OTHER_LEAGUE_WEIGHT)
    return d


def granular(d, k, side):
    """Phase splits, recent form, boundary/dot/wicket rates and batting position. d: demeaned frame."""
    key, sg = KEY[side], SIGN[side]
    s2 = float(np.average(d.xr**2, weights=d.w))

    def rate(f, col="xr", var=s2):
        g = f.assign(_v=f[col] * f.w).groupby(key)
        n = g.w.sum()
        return shrink(g._v.sum(), n, var), n

    recent = d[d.season >= k - 2]
    n3 = rate(recent)[1]
    F = {}
    for ph in (0, 1, 2):
        f = recent[recent.phase == ph]
        F[f"ph{ph}_xr"] = sg * rate(f)[0]
        F[f"ph{ph}_share"] = f.groupby(key).w.sum() / n3
    F["form_season"] = sg * rate(d[d.season == k])[0]
    F["form_ipl_season"] = sg * rate(d[(d.season == k) & (d.league == "ipl")])[0]
    F["career"] = sg * rate(d)[0]
    last10 = (
        d[[key, "match_id", "date"]]
        .drop_duplicates([key, "match_id"])
        .sort_values(["date", "match_id"], kind="stable")
        .groupby(key)
        .tail(10)[[key, "match_id"]]
    )
    F["form_10_matches"] = sg * rate(d.merge(last10, on=[key, "match_id"]))[0]
    f = recent[recent.faced == 1] if side == "bat" else recent
    runs = f.runs_bat if side == "bat" else f.R
    for name, v, s in (("bnd", f.is_boundary * 1.0, 1), ("dot", (runs == 0) * 1.0, -1), ("wk", f.W, -1)):
        F[name] = sg * s * rate(f.assign(_c=v), "_c", v.var())[0]
    if side == "bat":
        pos = recent.drop_duplicates(["match_id", "innings", key]).groupby(key).bat_pos
        F["pos_mean"], F["pos_top"] = pos.mean(), pos.apply(lambda s: (s <= 3).mean())
    F["log_recent_weighted"] = np.log1p(n3)
    return pd.DataFrame(F)


def targets(t, side):
    """Season outcomes per player. t: IPL deliveries of the target season with x and xr."""
    t = t[t.faced == 1] if side == "bat" else t
    g = t.groupby(KEY[side])
    out = pd.DataFrame({"n": g.size(), "y_runs": SIGN[side] * g.xr.mean(), "y_full": SIGN[side] * g.x.mean()})
    out["y_wk"] = out.y_full - out.y_runs  # the wicket component: positive means fewer dismissals than expected
    return out
