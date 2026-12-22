"""The forward test: frozen forecasts equal the ones the historical evaluation would make, see nothing after the auction, and are
scored by a rule that can both pass and fail."""

import json
from hashlib import sha256

import numpy as np
import pandas as pd
import pytest

from t20skill import asof, context, forecast, forward, ingest, marcel, state_space
from t20skill.config import CUTOFF_DAY

LAST = 2019  # the synthetic world's last season; 2020 has an auction day and no matches


@pytest.fixture(autouse=True)
def reuse_identical_fits(in_world, monkeypatch):
    """These tests refit the same windows many times. The cache is keyed on the data and the code, and no test here compares
    a clean run with a scrambled one, which is what conftest switches the cache off for."""
    monkeypatch.setattr(context, "USE_CACHE", True)


def test_an_unplayed_season_with_an_auction_day_has_a_cutoff_and_nothing_after_it_is_history():
    m, d = asof.table("matches"), asof.table("all_leagues")
    assert ingest.cutoffs(m)[LAST + 1] == CUTOFF_DAY[LAST + 1] == asof.cutoff(LAST + 1, True)
    late = d.tail(5).assign(date=CUTOFF_DAY[LAST + 1])
    assert (ingest.bucket(late.date, ingest.cutoffs(m)) == LAST + 1).all()
    assert asof.AsOf(forecast.POOLED, LAST).df.date.max() < CUTOFF_DAY[LAST + 1]


def test_the_frozen_forecasts_equal_the_historical_ones_for_a_season_already_played(monkeypatch, tmp_path):
    F, _ = forward.predict(LAST)
    D = forecast.prepare(forecast.build(range(2014, LAST + 1))[0])
    D["linear_blend"] = forecast.chained(D, "ols", forecast.BLEND)[0]
    T, H = marcel.targets(range(2014, LAST + 1)), marcel.history_sums(range(2014, LAST + 1))
    T["marcel"] = marcel.marcel(T, H)[0]
    E = D[D.season == LAST].merge(T[["side", "season", "pid", "marcel"]], on=["side", "season", "pid"])
    M = forward.with_forecasts(E[["side", "pid", "y_runs"]], F).merge(E, on=["side", "pid"], suffixes=("", "_old"))
    assert len(M) == len(E) > 20
    centre = lambda c: c - c.groupby(M.side).transform("mean")  # the evaluation centres Marcel on the scored players
    np.testing.assert_allclose(centre(M.marcel), M.marcel_old, atol=1e-9)
    np.testing.assert_allclose(M.linear_blend, M.linear_blend_old, atol=1e-9)
    np.testing.assert_allclose(M.drift, M.ss_mean, atol=1e-9)
    bowl = F.side == "bowl"  # a wide counts against the bowler, so only batters differ between the two Kalman forecasts
    assert (F.drift_faced[bowl] == F.drift[bowl]).all() and (F.drift_faced[~bowl] != F.drift[~bowl]).any()

    # and the one-shot score, run from the saved file, agrees with the evaluation's own correlations
    monkeypatch.setattr(forward, "SEASON", LAST)
    monkeypatch.setattr(forward, "FORWARD", tmp_path)
    monkeypatch.setattr(forward, "MIN_SCORED", 10)  # the synthetic league is small
    path, m = tmp_path / f"forecasts_{LAST}.csv", asof.table("matches")
    F.to_csv(path, index=False)
    monkeypatch.setattr(forward, "FROZEN", sha256(path.read_bytes()).hexdigest())
    with pytest.raises(ValueError, match="too early"):  # the synthetic world has no final
        forward.settle()
    monkeypatch.setitem(m, "stage", "Final")
    final = m[m.season == LAST].date.max()
    source = dict(ipl_sha256=ingest.fingerprint(forward.RAW), newest_file="2019-06-01")
    save = lambda **kw: (forward.DERIVED / "source.json").write_text(json.dumps({**source, **kw}))
    save(ingested=str(final + pd.Timedelta(days=13)))  # processed too early, whatever today's date is
    with pytest.raises(ValueError, match="wait"):
        forward.settle()
    save(ingested=str(final + pd.Timedelta(days=15)), ipl_sha256="another download")
    with pytest.raises(ValueError, match="run `make ingest`"):
        forward.settle()
    save(ingested=str(final + pd.Timedelta(days=15)))
    with pytest.raises(ValueError, match="incomplete"):
        forward.settle()
    monkeypatch.setattr(forward, "MIN_MATCHES", 10)
    frozen = path.read_bytes()
    path.write_bytes(frozen.replace(b"0.1", b"0.2", 1))
    with pytest.raises(ValueError, match="not the file"):
        forward.settle()
    path.write_bytes(frozen)
    forward.settle()
    with pytest.raises(ValueError, match="scored once"):
        forward.settle()
    S = pd.read_csv(tmp_path / f"scores_{LAST}.csv").set_index(["side", "model"]).r
    for side, g in E.groupby("side"):
        assert S[side, "drift"] == pytest.approx(g.ss_mean.corr(g.y_runs), abs=1e-3)
        assert S[side, "marcel"] == pytest.approx(g.marcel.corr(g.y_runs), abs=1e-3)


def test_a_season_not_yet_played_can_be_forecast_with_a_row_for_veterans_and_for_strangers(monkeypatch):
    real, veteran = asof.deliveries, asof.deliveries(False).batter_pid.iloc[0]

    def retired(multi_league):  # the veteran's last three seasons belong to someone else
        d = real(multi_league).copy()
        for c in ("batter_pid", "bowler_pid"):
            d.loc[(d.season >= LAST - 2) & (d[c] == veteran), c] = "someone_else"
        return d

    monkeypatch.setattr(asof, "deliveries", retired)
    F, n0 = forward.predict(LAST + 1)
    assert F[forward.MODELS].notna().all().all() and set(n0) == {"bat", "bowl"}
    T = pd.DataFrame(dict(side=["bat", "bat"], pid=[F.pid[0], "nobody"], y_runs=[0.0, 0.0]))
    M = forward.with_forecasts(T, F)
    none = F[(F.side == "bat") & (F.pid == forward.NO_HISTORY)].iloc[0]
    assert M.marcel[1] == none.marcel == 0.0 and M.linear_blend[1] == none.linear_blend
    v = F[(F.side == "bat") & (F.pid == veteran)].iloc[0]
    assert (
        v.marcel == 0.0 and v.drift != none.drift and v.linear_blend != none.linear_blend
    )  # a record, just not a recent one


@pytest.mark.parametrize("signal, passes", [(0.6, True), (0.0, False), (-0.6, False)])
def test_the_primary_rule_passes_on_signal_and_fails_without_it(signal, passes):
    rng = np.random.default_rng(3)
    f = rng.normal(size=160)
    M = pd.DataFrame(dict(side=["bat"] * 80 + ["bowl"] * 80, marcel=f, y_runs=signal * f + rng.normal(size=160)))
    r, p = forward.primary(M)
    assert (p < 0.05) == passes
    assert r == pytest.approx(np.mean([g.marcel.corr(g.y_runs) for _, g in M.groupby("side")]))


def test_a_missing_outcome_is_an_error_and_never_a_pass():
    M = pd.DataFrame(dict(side=["bat"] * 3 + ["bowl"] * 3, marcel=[1.0, 2, 3] * 2, y_runs=[1.0, 2, np.nan, 1, 2, 3]))
    with pytest.raises(ValueError, match="missing"):
        forward.primary(M)


def test_freeze_writes_a_file_settle_accepts_and_never_rewrites_it(monkeypatch, tmp_path):
    F = pd.DataFrame(dict(season=LAST + 1, side=["bat", "bowl"], pid=["no_history"] * 2, marcel=[0.1, 0.2]))
    monkeypatch.setattr(forward, "SEASON", LAST + 1)
    monkeypatch.setattr(forward, "FORWARD", tmp_path / "forward")
    monkeypatch.setattr(forward, "predict", lambda season: (F.copy(), dict(bat=100, bowl=1600)))
    monkeypatch.setattr(forward, "names", dict)
    forward.freeze()
    meta = json.loads((tmp_path / f"forward/inputs_{LAST + 1}.json").read_text())
    monkeypatch.setattr(forward, "FROZEN", meta["forecasts_sha256"])
    with pytest.raises(ValueError, match="too early"):  # past the hash check
        forward.settle()
    with pytest.raises(ValueError, match="never rewritten"):
        forward.freeze()
    assert {f.name for f in (tmp_path / "forward").iterdir()} == {
        f"forecasts_{LAST + 1}.csv",
        f"inputs_{LAST + 1}.json",
    }


def test_the_published_forecasts_are_the_ones_the_score_accepts(repo):
    f = repo / f"forward/forecasts_{forward.SEASON}.csv"
    assert sha256(f.read_bytes()).hexdigest() == forward.FROZEN
    assert forward.FROZEN in (repo / f"docs/forward-test-{forward.SEASON}.md").read_text()


def test_runs_from_wides_move_the_original_kalman_forecast_and_not_the_corrected_one():
    d = forecast.visible(LAST)["d"]
    more = d.assign(xr=d.xr + (d.faced == 0) * 1.0)
    old, new = (lambda x: state_space.forecast(x, "bat")[0].ss_mean), (lambda x: state_space.forecast_faced(x).ss_mean)
    assert not np.allclose(old(d), old(more))
    pd.testing.assert_series_equal(new(d), new(more))


def test_ingest_records_which_download_it_read(monkeypatch, tmp_path):
    raw = tmp_path / "raw/cricsheet_json"
    raw.mkdir(parents=True)
    (raw / "1.json").write_text("{}")
    first = ingest.fingerprint(tmp_path / "raw")
    (raw / "1.json").write_text("{ }")  # a revised match, same name
    assert ingest.fingerprint(tmp_path / "raw") != first
    monkeypatch.setattr(ingest, "RAW", tmp_path / "raw")
    monkeypatch.setattr(ingest, "DERIVED", tmp_path)
    ingest.record_source()
    s = json.loads((tmp_path / "source.json").read_text())
    assert s["ipl_sha256"] == ingest.fingerprint(tmp_path / "raw") and {"ingested", "newest_file"} < set(s)
