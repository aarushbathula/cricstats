"""The forward test: forecasts for an IPL season that has not been played, and the one-shot score. See docs/forward-test-2027.md.

    python -m t20skill freeze     writes forward/forecasts_2027.csv, before the season
    python -m t20skill settle     scores that file once, after the season

A forecast is written on each side for every player who batted or bowled in any league before the cutoff, because it is not
known who will play. Everyone else gets the NO_HISTORY row."""

import json
from hashlib import sha256

import numpy as np
import pandas as pd

from . import asof, context, features, forecast, marcel
from .config import CUTOFF_DAY, DRAWS, FORECAST_SEASONS, LEAGUES, MIN_TARGET_DELIVERIES, RAW, SPLIT
from .ingest import read_folder, read_zip
from .stats import interval

SEASON = 2027
MODELS = ["marcel", "linear_blend", "drift"]
NO_HISTORY = "no_history"
PERMUTATIONS = 10_000
MIN_SCORED = 40  # players on each side; below this the test is void
OUT = RAW.parents[1] / "forward"


def predict(season):
    """Forecasts of y_runs (runs per ball better than an average player in the same situations) from data before the cutoff."""
    past = [s for s in FORECAST_SEASONS if s < season]
    D = forecast.prepare(forecast.build(past, extras=False)[0])
    H = marcel.history_sums(past + [season])
    chosen = marcel.choose_n0(marcel.targets(past), H, marcel.WEIGHTS["5/4/3"], "y_runs", "xr")
    v, rows = forecast.visible(season - 1), []
    # both roles on both sides: the blend and the drift model use a player's whole record, not only the last three seasons
    seen = pd.Index(np.unique(np.r_[v["d"].batter_pid.values, v["d"].bowler_pid.values]).tolist() + [NO_HISTORY])
    for side in ("bat", "bowl"):
        h = H[(H.tgt == season) & (H.side == side) & H.lag.between(1, 3)]
        balls = h.groupby("pid").w.sum()
        X, _ = forecast.predictors(v, side, seen)
        m = marcel.forecast_rows(h, marcel.WEIGHTS["5/4/3"], chosen[(side, season)]).droplevel(["tgt", "side"])
        blend = forecast.fit_predict("ols", None, D[D.side == side], X, forecast.BLEND, "y_runs")
        rows.append(
            pd.DataFrame(
                dict(
                    season=season,
                    side=side,
                    pid=seen,
                    weighted_balls=balls.reindex(seen).fillna(0.0).values,
                    marcel=m.reindex(seen).fillna(0.0).values,
                    linear_blend=blend,
                    drift=X.ss_mean.values,
                )
            )
        )
    return pd.concat(rows, ignore_index=True), {side: chosen[(side, season)] for side in ("bat", "bowl")}


def names():
    """Registry id -> the name on the player's latest scorecard, for readers; the score never uses it."""
    sources = [read_folder(RAW / "cricsheet_json")] + [read_zip(RAW / f"{lg}_male_json.zip") for lg in LEAGUES[1:]]
    seen = {}
    for source in sources:
        for _, d in source:
            for name, p in d["info"]["registry"]["people"].items():
                seen[p] = max(seen.get(p, ("", "")), (d["info"]["dates"][0], name))
    return {p: name for p, (_, name) in seen.items()}


def freeze():
    assert not (asof.table("matches").season == SEASON).any(), "the season has started: too late to freeze"
    assert not (OUT / f"forecasts_{SEASON}.csv").exists(), "already frozen: the published forecasts are never rewritten"
    F, n0 = predict(SEASON)
    F.insert(3, "player", F.pid.map(names()).fillna("(any player not listed)"))
    F = F.sort_values(["side", "marcel", "pid"], ascending=[True, False, True])
    OUT.mkdir(exist_ok=True)
    F.round(5).to_csv(OUT / f"forecasts_{SEASON}.csv", index=False)
    d = asof.AsOf(marcel.POOLED, SEASON - 1).df
    meta = dict(
        cutoff=str(CUTOFF_DAY[SEASON].date()),
        last_ball_used=str(d.date.max().date()),
        deliveries=len(d),
        n0=n0,
        forecasts_sha256=sha256((OUT / f"forecasts_{SEASON}.csv").read_bytes()).hexdigest(),
    )
    (OUT / f"inputs_{SEASON}.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(meta, len(F))


def cohort(season):
    """The scored players: at least 60 balls faced or bowled in the season's fitted matches."""
    t = context.frame(asof.AsOf(SPLIT, season))
    t = t[t.season == season]
    return pd.concat(
        T[T.n >= MIN_TARGET_DELIVERIES].assign(side=side).rename_axis("pid").reset_index()
        for side in ("bat", "bowl")
        for T in [features.targets(t, side)]
    )


def attach(T, F):
    """Each scored player's frozen forecasts; the NO_HISTORY row for anyone not listed."""
    out = []
    for side, g in T.groupby("side"):
        f = F[F.side == side].set_index("pid")[MODELS]
        out.append(
            pd.concat(
                [g.reset_index(drop=True), f.reindex(g.pid).fillna(f.loc[NO_HISTORY]).reset_index(drop=True)], axis=1
            )
        )
    return pd.concat(out, ignore_index=True)


def primary(M, seed=0):
    """Mean of the batting and bowling correlations of Marcel with the outcome, and its one-sided permutation p-value
    (forecasts shuffled across players within side)."""
    z = lambda c: (c - c.mean()) / c.std(ddof=0)
    sides = [(z(g.marcel).values, z(g.y_runs).values) for _, g in M.groupby("side")]
    r = np.mean([np.mean(f * y) for f, y in sides])
    rng = np.random.default_rng(seed)
    null = [np.mean([np.mean(rng.permutation(f) * y) for f, y in sides]) for _ in range(PERMUTATIONS)]
    return float(r), float((1 + np.sum(np.array(null) >= r - 1e-12)) / (PERMUTATIONS + 1))


def scores(M, draws=DRAWS, seed=0):
    """r by side and model, and each challenger minus Marcel, with player-bootstrap 95% intervals."""
    rows, rng = [], np.random.default_rng(seed)
    for side, g in M.groupby("side"):
        corr = lambda f: {m: f[m].corr(f.y_runs) for m in MODELS}
        b = pd.DataFrame([corr(g.iloc[rng.integers(len(g), size=len(g))]) for _ in range(draws)])
        (lo, hi), (dlo, dhi) = interval(b), interval(b.sub(b.marcel, axis=0))
        base = corr(g)
        for m in MODELS:
            row = dict(side=side, model=m, n=len(g), r=base[m], lo=lo[m], hi=hi[m])
            if m != "marcel":
                row.update(minus_marcel=base[m] - base["marcel"], diff_lo=dlo[m], diff_hi=dhi[m])
            rows.append(row)
    return pd.DataFrame(rows)


def settle():
    path, frozen = OUT / f"forecasts_{SEASON}.csv", json.loads((OUT / f"inputs_{SEASON}.json").read_text())
    assert sha256(path.read_bytes()).hexdigest() == frozen["forecasts_sha256"], "not the frozen forecasts"
    assert not (OUT / f"primary_{SEASON}.json").exists(), "already scored: the test is run once"
    m = asof.table("matches")
    assert (m[m.season == SEASON].stage == "Final").any(), "the final is not in the data: too early to score"
    F = pd.read_csv(path)
    M = attach(cohort(SEASON), F)
    assert M.groupby("side").size().min() >= MIN_SCORED, "fewer than 40 scored players on a side: the test is void"
    r, p = primary(M)
    S = scores(M)
    S.round(4).to_csv(OUT / f"scores_{SEASON}.csv", index=False)
    (OUT / f"primary_{SEASON}.json").write_text(
        json.dumps(dict(mean_r=r, p_one_sided=p, passed=p < 0.05), indent=2) + "\n"
    )
    print(S.round(3).to_string(index=False), f"\nprimary: mean r = {r:.3f}, p = {p:.4f}")
