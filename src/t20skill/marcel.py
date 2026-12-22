"""A Marcel-style baseline. Is anything in the project better than a recency-weighted average with regression to the mean?

For target season s the forecast of player i is
    m_i = sum_j a_j * S_ij / (sum_j a_j * W_ij + N0)
where j runs over the previous seasons (lag 1, 2, 3 with weights 5, 4, 3), S_ij is the sum over their balls of the context residual
(runs part, wicket part or both), centred by league x season x phase and weighted by 1 (IPL) or 0.5 (other leagues), W_ij is the
weighted ball count, and N0 balls of average performance are added as ballast. N0 is the only parameter and is chosen on seasons
s-2 and s-1 from earlier data only. There is no age term. Residuals for season s come from the context model fitted as of s-1,
so nothing here sees season s. (Tango's Marcel is a web description, not a peer-reviewed method.)"""

import numpy as np
import pandas as pd

from . import asof, context, features, varlog
from .config import DRAWS, EVAL_FROM, FORECAST_SEASONS, OTHER_LEAGUE_WEIGHT, POOLED, RESULTS, SPLIT
from .stats import bootstrap_two_way, demean, holm, interval

N0_GRID = [50, 100, 200, 400, 800, 1600]
WEIGHTS = {
    "5/4/3": {1: 5, 2: 4, 3: 3},
    "1/1/1": {1: 1, 2: 1, 3: 1},
    "3/2/1": {1: 3, 2: 2, 3: 1},
    "2 seasons": {1: 5, 2: 4},
    "4 seasons": {1: 5, 2: 4, 3: 3, 4: 2},
}
COMPONENTS = {"y_runs": "xr", "y_wk": "wk", "y_full": "x"}
OFFSET = "_lo"  # suffix of the league-translated sums


def league_offsets(d, col, key):
    """How much better a player is in league l than the same players are in the IPL, from movers only. Residuals are centred
    within each league and season, which erases league strength; players seen in both leagues are the only link. Returns {league: delta}."""
    g = d.assign(_v=d[col] * d.w).groupby([key, "league"]).agg(v=("_v", "sum"), w=("w", "sum")).reset_index()
    g["m"] = g.v / g.w
    ipl = g[g.league == "ipl"].set_index(key)
    out = {"ipl": 0.0}
    for lg, h in g[g.league != "ipl"].groupby("league"):
        j = h.set_index(key).join(ipl, rsuffix="_i", how="inner")
        if len(j) >= 30:
            wt = 1 / (1 / j.w + 1 / j.w_i)
            out[lg] = float(np.average(j.m - j.m_i, weights=wt))
        else:
            out[lg] = 0.0
    return out


def history_sums(seasons=FORECAST_SEASONS, back=4, ipl_only=False):
    """Long table: for each target season, player, side and previous season (lag 1..back): sum of weighted centred residual and
    weighted balls, for the three components, and the same sums after translating each league to the IPL scale (suffix _lo).
    Residuals come from the model fitted as of s-1."""
    rows = []
    for s in seasons:
        d = context.frame(asof.AsOf(POOLED, s - 1))
        d = features.demeaned(d)  # centres xr by league x season x phase; adds the ball weight w
        d["x"] = d.x - d.groupby(["league", "season", "phase"]).x.transform("mean")
        d["wk"] = d.x - d.xr
        if ipl_only:
            d = d[d.league == "ipl"]
        for side in ("bat", "bowl"):
            f = d[d.faced == 1] if side == "bat" else d
            key = features.KEY[side]
            cols = {c: league_offsets(f, c, key) for c in COMPONENTS.values()}
            f = f[f.season.between(s - back, s - 1)]
            data = {"pid": f[key].values, "j": f.season.values, "w": f.w.values}
            for c in COMPONENTS.values():
                data[c] = (f[c] * f.w).values * features.SIGN[side]
                data[c + OFFSET] = ((f[c] - f.league.map(cols[c]).fillna(0.0)) * f.w).values * features.SIGN[side]
            g = pd.DataFrame(data).groupby(["pid", "j"]).sum().reset_index()
            rows.append(g.assign(tgt=s, side=side, lag=s - g.j))
    return pd.concat(rows, ignore_index=True)


def targets(seasons=FORECAST_SEASONS):
    """Targets exactly as the forecast builds them (>= 60 faced or delivered balls, centred within side x season)."""
    rows = []
    for s in seasons:
        t = context.frame(asof.AsOf(SPLIT, s))
        t = t[t.season == s]
        for side in ("bat", "bowl"):
            T = features.targets(t, side)
            rows.append(T[T.n >= 60].assign(side=side, season=s).rename_axis("pid").reset_index())
    D = pd.concat(rows, ignore_index=True)
    return demean(D, list(COMPONENTS))


def forecast_rows(H, weights, n0, component="xr"):
    """Marcel forecast for every (tgt, side, pid) in H."""
    a = H.lag.map(weights).fillna(0.0)
    num = (H[component] * a).groupby([H.tgt, H.side, H.pid]).sum()
    den = (H.w * a).groupby([H.tgt, H.side, H.pid]).sum()
    return (num / (den + n0)).rename("marcel")


def attach(D, H, weights, n0s, component):
    """D: target rows (side, season, pid). n0s: dict (side, season) -> N0. Returns the forecast aligned to D, demeaned by side x season."""
    out = pd.Series(np.nan, index=D.index)
    F = {n0: forecast_rows(H, weights, n0, component) for n0 in set(n0s.values())}
    for (side, s), g in D.groupby(["side", "season"]):
        f = F[n0s[(side, s)]]
        key = pd.MultiIndex.from_arrays([np.full(len(g), s), np.full(len(g), side), g.pid.values])
        out[g.index] = f.reindex(key).fillna(0.0).values  # a player with no history gets the ballast mean: 0
    return out - out.groupby([D.side, D.season]).transform("mean")


def choose_n0(D, H, weights, target, component):
    """N0 for each (side, season >= EVAL_FROM): the value with the best mean r on seasons s-2 and s-1, each from earlier data."""
    score = {}
    for n0 in N0_GRID:
        m = attach(D, H, weights, {k: n0 for k in D.groupby(["side", "season"]).groups}, component)
        score[n0] = {(sd, s): g[target].corr(m[g.index]) for (sd, s), g in D.groupby(["side", "season"])}
    chosen = {}
    for side in D.side.unique():
        for s in range(min(D.season) + 2, max(D.season) + 2):  # one past the last target: the season not yet played
            chosen[(side, s)] = max(
                N0_GRID, key=lambda n0: np.nanmean([score[n0][(side, s - 2)], score[n0][(side, s - 1)]])
            )
    return chosen


def marcel_component(D, H, target, comp):
    return marcel(D, H, target=target, comp=comp)


def marcel(D, H, weights=WEIGHTS["5/4/3"], target="y_runs", n0=None, comp=None):
    comp = COMPONENTS[target] if comp is None else comp
    chosen = (
        choose_n0(D, H, weights, target, comp)
        if n0 is None
        else {(sd, s): n0 for sd in D.side.unique() for s in D.season.unique()}
    )
    pred = attach(D, H, weights, {k: chosen.get(k, N0_GRID[0]) for k in D.groupby(["side", "season"]).groups}, comp)
    return pred, chosen


def main():
    RESULTS.mkdir(parents=True, exist_ok=True)
    varlog.reset("baseline")
    D, H = targets(), history_sums()
    E = pd.read_parquet(__import__("t20skill.config", fromlist=["DERIVED"]).DERIVED / "forecast_rows.parquet")
    eval_ = D[D.season >= EVAL_FROM].reset_index(drop=True)
    key = ["side", "season", "pid"]
    rows, preds = [], {}
    for target in COMPONENTS:
        pred, chosen = marcel(D, H, target=target)
        preds[target] = pred
        Dm = D.assign(marcel=pred)
        M = E.merge(Dm[key + ["marcel"]], on=key, how="left")
        assert M.marcel.notna().all(), "forecast rows without a Marcel forecast"
        assert np.allclose(M[target].values, E[target].values, atol=1e-6), "targets differ from the forecast's"
        blend = f"linear_blend_{target}"
        models = [("linear_blend", blend), ("drift", "ss_mean")] + (
            [(c.split(" | ")[0] + "|" + c.split(" | ")[1], c) for c in E.columns if " | " in c]
            if target == "y_runs"
            else []
        )
        for side, g in M.groupby("side"):
            cols = ["pid", "season", target, "marcel"] + [c for _, c in models if c in g]
            corr = lambda f: {
                "marcel": f.marcel.corr(f[target]),
                **{c: f[c].corr(f[target]) - f.marcel.corr(f[target]) for _, c in models if c in f},
            }
            b = bootstrap_two_way(g[cols], corr, draws=DRAWS)
            base = corr(g)
            lo, hi = interval(b)
            rows.append(
                dict(
                    target=target,
                    side=side,
                    model="marcel",
                    r=base["marcel"],
                    lo=lo["marcel"],
                    hi=hi["marcel"],
                    diff_vs_marcel=np.nan,
                    diff_lo=np.nan,
                    diff_hi=np.nan,
                    p_one_sided=np.nan,
                    n=len(g),
                )
            )
            for name, c in models:
                if c in g:
                    rows.append(
                        dict(
                            target=target,
                            side=side,
                            model=name,
                            r=g[c].corr(g[target]),
                            lo=np.nan,
                            hi=np.nan,
                            diff_vs_marcel=base[c],
                            diff_lo=lo[c],
                            diff_hi=hi[c],
                            p_one_sided=float((b[c] <= 0).mean() + 1 / (len(b) + 1)),
                            n=len(g),
                        )
                    )
    R = pd.DataFrame(rows)
    # primary family: {linear blend, drift} x {bat, bowl} on y_runs, Holm
    prim = R[(R.target == "y_runs") & R.model.isin(["linear_blend", "drift"])].copy()
    prim["p_holm"], prim["reject"] = holm(prim.p_one_sided.values)
    prim["justified"] = prim.reject & (prim.diff_vs_marcel >= 0.03) & (prim.diff_lo > 0)
    R = R.merge(prim[["target", "side", "model", "p_holm", "justified"]], how="left", on=["target", "side", "model"])
    R.round(4).to_csv(RESULTS / "marcel.csv", index=False)
    for _, r in R[R.model != "marcel"].iterrows():
        status = "primary" if (r.target == "y_runs" and r.model in ("linear_blend", "drift")) else "secondary"
        varlog.log(
            "baseline",
            f"{r.target}|{r.side}|{r.model}",
            "paired difference in r versus Marcel",
            r.diff_vs_marcel,
            r.diff_lo,
            r.diff_hi,
            status,
        )
    print(
        R[R.target == "y_runs"][["side", "model", "r", "diff_vs_marcel", "diff_lo", "diff_hi", "p_holm", "justified"]]
        .round(3)
        .head(12)
        .to_string(index=False)
    )
    variants(D, H, E)


def variants(D, H, E):
    """Variants: other weights, fixed N0, IPL-only history. Each is logged with its r on y_runs and the controls."""
    key = ["side", "season", "pid"]
    for name, w in WEIGHTS.items():
        if name == "5/4/3":
            continue
        pred, _ = marcel(D, H, weights=w)
        _log_variant(E, D.assign(marcel=pred), key, f"weights {name}")
    pred, _ = marcel(D, H, n0=400)
    _log_variant(E, D.assign(marcel=pred), key, "N0 fixed at 400")
    pred, _ = marcel(D, history_sums(ipl_only=True))
    _log_variant(E, D.assign(marcel=pred), key, "IPL-only history")
    pred_lo, _ = marcel_component(D, H, "y_runs", "xr" + OFFSET)
    _log_variant(E, D.assign(marcel=pred_lo), key, "league offsets from movers")
    pred_std, _ = marcel(D, H)
    base = E.merge(D.assign(marcel=pred_std)[key + ["marcel"]], on=key)
    both = E.merge(D.assign(marcel=pred_lo)[key + ["marcel"]], on=key)
    new = E.assign(newcomer=E.group.eq("newcomer")) if "group" in E else E.assign(newcomer=False)
    for side in ("bat", "bowl"):
        m = (both.side == side) & (new.newcomer)
        if m.sum() > 30:
            varlog.log(
                "baseline",
                f"variant|{side}|league offsets, newcomers only",
                "r on newcomers: standard Marcel vs league-translated",
                float(both[m].marcel.corr(both[m].y_runs) - base[m].marcel.corr(base[m].y_runs)),
                status="secondary",
                note=f"{int(m.sum())} newcomers; difference in r (translated minus standard)",
            )
    # controls
    rng = np.random.default_rng(0)
    pred, _ = marcel(D, H)
    shuffled = D.assign(marcel=pred.groupby([D.side, D.season]).transform(lambda s: rng.permutation(s.values)))
    _log_variant(E, shuffled, key, "control: forecasts shuffled across players within season", status="control")
    leaked = D.assign(marcel=D.y_runs * 0.1)  # positive control: the answer itself
    _log_variant(E, leaked, key, "control: target season as 'history' (must score ~1)", status="control")


def _log_variant(E, Dm, key, label, status="secondary"):
    M = E.merge(Dm[key + ["marcel"]], on=key, how="left")
    for side, g in M.groupby("side"):
        varlog.log("baseline", f"variant|{side}|{label}", label, g.marcel.corr(g.y_runs), status=status)
