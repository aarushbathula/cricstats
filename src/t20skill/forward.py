"""The forward test: forecasts for an IPL season that has not been played, and the one-shot score. See docs/forward-test-2027.md.

    python -m t20skill freeze     writes forward/forecasts_2027.csv, before the season
    python -m t20skill settle     scores that file once, after the season

A forecast is written on each side for every player who batted or bowled in a fitted match before the cutoff, because it is not
known who will play. Everyone else gets the NO_HISTORY row. Checks raise ValueError, not assert, so `python -O` keeps them."""

import json
import os
from hashlib import sha256

import numpy as np
import pandas as pd

from . import asof, forecast, marcel, state_space
from .config import CUTOFF_DAY, DERIVED, DRAWS, FORECAST_SEASONS, FORWARD, LEAGUES, RAW, SEED
from .ingest import fingerprint, read_folder, read_zip
from .stats import bootstrap, interval

SEASON = 2027
FROZEN = "a36a1d1cdf4a754dfbd1cc61469fe3bbf97081978fcaca07c58f4a3bb61308c3"  # SHA-256 of the published forecasts
MODELS = ["marcel", "linear_blend", "drift", "drift_faced"]  # the last is drift without wides, for batters
NO_HISTORY = "no_history"
PERMUTATIONS = 10_000
MIN_SCORED = 40  # players on each side; below this the test is void
MIN_MATCHES = 50  # the shortest IPL season so far has 57 in the data
WAIT = pd.Timedelta(days=14)  # after the final, so that Cricsheet has published every match


def path(name):
    return FORWARD / f"{name}_{SEASON}"


def check(ok, message):
    if not ok:
        raise ValueError(message)


def write(file, text):
    """All of the file or none of it: a crash cannot leave a half-written forecast or score."""
    file.parent.mkdir(exist_ok=True)
    tmp = file.with_name(file.name + ".tmp")
    tmp.write_text(text)
    os.replace(tmp, file)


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
        faced = state_space.forecast_faced(v["d"]).ss_mean.reindex(seen).fillna(0.0) if side == "bat" else X.ss_mean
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
                    drift_faced=faced.values,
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
    file = path("forecasts").with_suffix(".csv")
    check(not file.exists(), f"{file} exists: published forecasts are never rewritten")
    check(not (asof.table("matches").season == SEASON).any(), f"the {SEASON} season has started: too late to freeze")
    F, n0 = predict(SEASON)
    F.insert(3, "player", F.pid.map(names()).fillna("(any player not listed)"))
    text = F.sort_values(["side", "marcel", "pid"], ascending=[True, False, True]).round(5).to_csv(index=False)
    d = asof.AsOf(marcel.POOLED, SEASON - 1).df
    meta = dict(
        cutoff=str(CUTOFF_DAY[SEASON].date()),
        last_ball_used=str(d.date.max().date()),
        deliveries=len(d),
        n0=n0,
        forecasts_sha256=sha256(text.encode()).hexdigest(),
    )
    write(path("inputs").with_suffix(".json"), json.dumps(meta, indent=2) + "\n")
    write(file, text)  # last: its presence means the freeze is complete
    print(meta, len(F))


def with_forecasts(T, F):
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


def primary(M):
    """Mean of the batting and bowling correlations of Marcel with the outcome, and its one-sided permutation p-value
    (forecasts shuffled across players within side)."""
    z = lambda c: (c - c.mean()) / c.std(ddof=0)
    sides = [(z(g.marcel).values, z(g.y_runs).values) for _, g in M.groupby("side")]
    r = np.mean([np.mean(f * y) for f, y in sides])
    check(np.isfinite(r), "a forecast or an outcome is missing or constant: no score")  # NaN would count as a pass
    rng = np.random.default_rng(SEED)
    null = [np.mean([np.mean(rng.permutation(f) * y) for f, y in sides]) for _ in range(PERMUTATIONS)]
    return float(r), float((1 + np.sum(np.array(null) >= r - 1e-12)) / (PERMUTATIONS + 1))


def scores(M):
    """r by side and model, and each challenger minus Marcel, with player-bootstrap 95% intervals."""
    corr = lambda f: {m: f[m].corr(f.y_runs) for m in MODELS}
    rows = []
    for side, g in M.groupby("side"):
        base, b = corr(g), bootstrap(g, corr, draws=DRAWS)
        (lo, hi), (dlo, dhi) = interval(b), interval(b.sub(b.marcel, axis=0))
        for m in MODELS:
            row = dict(side=side, model=m, n=len(g), r=base[m], lo=lo[m], hi=hi[m])
            if m != "marcel":
                row.update(minus_marcel=base[m] - base["marcel"], diff_lo=dlo[m], diff_hi=dhi[m])
            rows.append(row)
    return pd.DataFrame(rows)


def settle():
    file, result = path("forecasts").with_suffix(".csv"), path("primary").with_suffix(".json")
    check(file.exists(), f"{file} is missing: nothing is frozen")
    check(sha256(file.read_bytes()).hexdigest() == FROZEN, f"{file} is not the file that was frozen")
    check(not result.exists(), f"{result} exists: the test is scored once")
    m = asof.table("matches")
    m = m[m.season == SEASON]
    final = m[m.stage == "Final"].date.max()
    check(pd.notna(final), f"the {SEASON} final is not in the data: too early to score")
    source = json.loads((DERIVED / "source.json").read_text())
    ready = pd.Timestamp(source["ingested"]) >= final + WAIT
    check(ready, f"the final was on {final.date()}: wait {WAIT.days} days, download again, then run `make ingest`")
    check(source["ipl_sha256"] == fingerprint(RAW), "data/raw has changed since it was processed: run `make ingest`")
    number = pd.to_numeric(m.match_number)
    expected = np.fmax(MIN_MATCHES, number.max())
    check(len(m) >= 0.9 * expected, f"{len(m)} matches of at least {expected:.0f}: the download is incomplete")
    gaps = sorted(set(range(1, int(np.nan_to_num(number.max())) + 1)) - set(number.dropna().astype(int)))
    M = with_forecasts(marcel.targets([SEASON]), pd.read_csv(file))
    n = M.side.value_counts().reindex(["bat", "bowl"], fill_value=0)
    check(n.min() >= MIN_SCORED, f"scored players {n.to_dict()}, need {MIN_SCORED} on each side: the test is void")
    r, p = primary(M)
    S = scores(M)
    write(path("scores").with_suffix(".csv"), S.round(4).to_csv(index=False))
    meta = dict(mean_r=r, p_one_sided=p, passed=p < 0.05, matches=len(m), final=str(final.date()))
    meta.update(missing_match_numbers=gaps, **source)
    write(result, json.dumps(meta, indent=2) + "\n")  # last: the test is now scored
    print(S.round(3).to_string(index=False), f"\nprimary: mean r = {r:.3f}, p = {p:.4f}")
