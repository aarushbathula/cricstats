"""Mutants: (id, module, old, new, note, severity, stages). `old` must occur exactly once in the module source."""
T = "tests/test_"
ING = [T + "ingest.py", T + "models.py tests/test_context.py"]
CTX = [T + "runvalue.py tests/test_context.py", T + "models.py"]
EFF = [T + "models.py", T + "guards.py"]
LF = T + "leakage.py -k 'prepare or ols or ridge or window or cutoff or label or pinned or missing or identity or copy or rejects'"
LM = T + "leakage.py -k 'dataset or granular'"
FEA = [T + "models.py", LF, T + "guards.py", LM]
EXT = [T + "leakage.py -k 'rating or tuning or boosting or forest'"]
STA = [T + "stats.py", T + "models.py tests/test_repeatability.py tests/test_repeat_fair.py"]
M = []


def a(i, f, old, new, note, sev, stages):
    M.append((i, f, old, new, note, sev, stages))


# ---------------------------------------------------------------- ingest
I = "ingest"
a("ing01", I, 'm.method.isna() & (m.result.isna() | (m.result == "tie")) & (m.n_innings >= 2)',
  'm.method.isna() & m.result.isna() | (m.result == "tie") & (m.n_innings >= 2)', "fit_ok precedence: a rain-method tie is fitted", "critical", ING)
a("ing02", I, 'm["decided"] = m.method.isna() & ', 'm["decided"] = ', "decided ignores rain method", "critical", ING)
a("ing03", I, "(m.n_innings >= 2)", "(m.n_innings >= 1)", "one-innings match counts as decided", "major", ING)
a("ing04", I, '(m.result.isna() | (m.result == "tie"))', "m.result.isna()", "ties excluded from fit_ok", "major", ING)
a("ing05", I, "(first.legal >= FULL_BALLS) | (first.wkts >= 10)", "(first.legal >= FULL_BALLS) & (first.wkts >= 10)", "full_length needs both balls and wickets", "critical", ING)
a("ing06", I, "first.wkts >= 10", "first.wkts >= 9", "all-out threshold 9", "major", ING)
a("ing07", I, "first.legal >= FULL_BALLS", "first.legal > FULL_BALLS", "full-length first innings needs 121 balls", "critical", ING)
a("ing08", I, "full2 = (ov2.isna() | (ov2 >= m.overs.values)).values", "full2 = (ov2 >= m.overs.values).values", "chase with no stated target overs is not full length", "major", ING)
a("ing09", I, "ov2 >= m.overs.values", "ov2 > m.overs.values", "target overs must exceed the allotment", "critical", ING)
a("ing10", I, 'm["fit_ok"] = m.decided & m.full_length', 'm["fit_ok"] = m.decided | m.full_length', "fit_ok is OR", "critical", ING)
a("ing11", I, 'm["fit_ok"] = m.decided & m.full_length', 'm["fit_ok"] = m.decided', "fit_ok ignores full_length", "critical", ING)
a("ing12", I, "first_total + 1, np.nan", "first_total, np.nan", "derived target = first total (off by one)", "major", ING)
a("ing13", I, 'b["target_runs"] = stated.fillna(pd.Series(derived, index=b.index))', 'b["target_runs"] = pd.Series(derived, index=b.index)', "stated target ignored, always derived", "major", ING)
a("ing14", I, '+ b["penalty_pre"] + b["penalty_post"]', '+ b["penalty_pre"]', "penalty_post dropped from innings total", "minor", ING)
a("ing15", I, '- b["runs_total"] + b["penalty_pre"]', '- b["runs_total"]', "penalty_pre dropped from runs_before", "minor", ING)
a("ing16", I, '- b["runs_total"] + b["penalty_pre"]', '+ b["runs_total"] + b["penalty_pre"]', "runs_before includes the current ball twice", "critical", ING)
a("ing17", I, "(b.wides == 0) & (b.noballs == 0)).astype(np.int8)", "(b.wides == 0) | (b.noballs == 0)).astype(np.int8)", "legal is OR", "critical", ING)
a("ing18", I, "(b.wides == 0) & (b.noballs == 0)).astype(np.int8)", "(b.wides == 0)).astype(np.int8)", "no-ball counted legal", "critical", ING)
a("ing19", I, 'b["faced"] = (b.wides == 0).astype(np.int8)', 'b["faced"] = ((b.wides == 0) & (b.noballs == 0)).astype(np.int8)', "no-ball not faced", "major", ING)
a("ing20", I, "(b.runs_bat + b.wides + b.noballs)", "(b.runs_bat + b.wides)", "no-ball extra not charged to bowler", "critical", ING)
a("ing21", I, "(b.runs_bat + b.wides + b.noballs)", "(b.runs_bat + b.noballs)", "wide not charged to bowler", "critical", ING)
a("ing22", I, "(b.runs_bat >= 4)", "(b.runs_bat >= 6)", "boundary = six only", "major", ING)
a("ing23", I, "& (b.non_boundary == 0)", "", "all-run fours counted as boundaries", "minor", ING)
a("ing24", I, 'BOWLER_WICKETS = {"bowled", "caught", "lbw", "stumped", "caught and bowled", "hit wicket"}',
  'BOWLER_WICKETS = {"bowled", "caught", "lbw", "caught and bowled", "hit wicket"}', "stumped not credited", "major", ING)
a("ing25", I, '"caught and bowled", "hit wicket"}', '"caught and bowled", "hit wicket", "run out"}', "run out credited to bowler", "critical", ING)
a("ing26", I, '"caught and bowled", "hit wicket"}', '"hit wicket"}', "caught and bowled not credited", "major", ING)
a("ing27", I, 'NOT_A_WICKET = {"retired hurt", "retired not out"}', 'NOT_A_WICKET = {"retired hurt"}', "retired not out is a wicket", "minor", ING)
a("ing28", I, "sum(x not in NOT_A_WICKET for x in kinds)", "len(kinds)", "all retirements are wickets", "minor", ING)
a("ing29", I, 'g["n_wkts"].cumsum() - b["n_wkts"]', 'g["n_wkts"].cumsum()', "wkts_before includes the current ball", "critical", ING)
a("ing30", I, 'FULL_BALLS - b["legal_before"]', 'FULL_BALLS - b["legal_before"] - b["legal"]', "balls_left after the ball", "critical", ING)
a("ing31", I, 'g["legal"].cumsum() - b["legal"]', 'g["legal"].cumsum()', "legal_before includes the current ball", "critical", ING)
a("ing32", I, 'b["target_runs"].where(b.innings == 2) - b["runs_before"]', 'b["target_runs"].where(b.innings == 2) + b["runs_before"]', "need sign", "critical", ING)
a("ing33", I, ".clip(upper=36)", ".clip(upper=30)", "rrr cap 30", "minor", ING)
a("ing34", I, "b.runs_before / b.legal_before.clip(lower=1) * 6", "b.runs_before / b.legal_before.clip(lower=1) * 5", "crr uses 5 balls an over", "major", ING)
a("ing35", I, 'b.legal_before > 0, b.runs_before', 'b.legal_before >= 0, b.runs_before', "crr is 0 not NaN on the first ball", "minor", ING)
a("ing36", I, '["legal"].cumsum() - b["legal"]\n    b["phase"]', '["legal"].cumsum()\n    b["phase"]', "ball_in_over counts the current ball", "major", ING)
a("ing37", I, "[b.over < 6, b.over < 15]", "[b.over <= 6, b.over < 15]", "powerplay 7 overs", "major", ING)
a("ing38", I, "[b.over < 6, b.over < 15]", "[b.over < 6, b.over < 14]", "death starts at over 14", "major", ING)
a("ing39", I, "t=np.arange(len(b)) * 2 + 1)", "t=np.arange(len(b)) * 2)", "non-striker ties with striker in position order", "minor", ING)
a("ing40", I, 'cumcount() + 1\n', 'cumcount()\n', "batting position starts at 0", "major", ING)
a("ing41", I, "b = b[b.super_over == 0].copy()", "b = b[b.super_over >= 0].copy()", "super overs kept", "major", ING)
a("ing42", I, "(b.bat_team == b.winner_c)", "(b.bat_team != b.winner_c)", "bat_won inverted", "critical", ING)
a("ing43", I, 'b["rem_runs"] = b["innings_total"] - b["runs_before"]', 'b["rem_runs"] = b["innings_total"] - b["runs_before"] - b["runs_total"]', "rem_runs excludes the current ball", "critical", ING)
a("ing44", I, 'g["runs_total"].transform("sum")', 'g["runs_total"].transform("max")', "innings total = max ball", "critical", ING)
a("ing45", I, 'first = w[0] if w else {}', 'first = w[-1] if w else {}', "first wicket of a ball -> last", "minor", ING)
a("ing46", I, '"Arun Jaitley Stadium": "Kotla"', '"Arun Jaitley Stadium": "Arun"', "venue alias Kotla/Arun Jaitley split", "minor", ING)
a("ing47", I, '"Delhi Daredevils": "Delhi Capitals"', '"Delhi Daredevils": "Delhi Daredevils"', "team alias missing (bat_won for renamed team)", "major", ING)
a("ing48", I, "min(start[s], CUTOFF_DAY.get(s, start[s]))", "max(start[s], CUTOFF_DAY.get(s, start[s]))", "cutoff = the later of auction day and first match", "critical", ING + [LF])
a("ing49", I, 'side="right") - 1', 'side="left") - 1', "bucket boundary: a row ON the cutoff day goes to the previous season", "major", ING + [LF])
a("ing50", I, 's >= 2013 and s not in CUTOFF_DAY', 's >= 2015 and s not in CUTOFF_DAY', "missing-cutoff guard weakened", "minor", ING + [LF])
a("ing51", I, 'venue_c=lg + ":" + d.venue_c.astype(str)', "venue_c=d.venue_c.astype(str)", "other-league venues not prefixed", "major", ING + [T + "toss.py"])
a("ing52", I, 'm["season"] = m.groupby("season")["date"].transform(lambda s: s.min().year)', 'm["season"] = m.groupby("season")["date"].transform(lambda s: s.max().year)', "season label = last year of the span", "minor", ING)

# ---------------------------------------------------------------- runvalue
R = "runvalue"
a("rv01", R, "np.maximum(remaining(par, after, w0, need, league) - remaining(par, after, w0 + 1, need, league), 0.0)",
  "np.maximum(remaining(par, after, w0 + 1, need, league) - remaining(par, after, w0, need, league), 0.0)", "wicket value sign flipped", "critical", CTX)
a("rv02", R, "np.maximum(remaining(par, after, w0, need, league) - remaining(par, after, w0 + 1, need, league), 0.0)",
  "(remaining(par, after, w0, need, league) - remaining(par, after, w0 + 1, need, league))", "wicket value not clamped at zero", "minor", CTX)
a("rv03", R, "remaining(par, after, w0 + 1, need, league), 0.0)", "remaining(par, after, w0 + 2, need, league), 0.0)", "wicket costs two wickets", "critical", CTX)
a("rv04", R, "np.where(df[\"is_chase\"].values == 1, np.maximum(df[\"need\"].values, 0.0), np.inf)", "np.where(df[\"is_chase\"].values == 0, np.maximum(df[\"need\"].values, 0.0), np.inf)", "target cap applied to the wrong innings", "critical", CTX)
a("rv05", R, 'after = (df["balls_left"].values - df["legal"].values).clip(0)', 'after = df["balls_left"].values', "value evaluated before the ball, not after", "major", CTX)
a("rv06", R, 'w0 = df["wkts_before"].values.clip(0, NW - 1)', 'w0 = df["wkts_before"].values.clip(0, NW - 2)', "wicket count capped at 8", "major", CTX)
a("rv07", R, "np.where(np.asarray(w) >= NW, 0.0, z * m", "np.where(np.asarray(w) > NW, 0.0, z * m", "ten down is not terminal", "critical", CTX)
a("rv08", R, "np.minimum(np.asarray(w).astype(int), NW - 1)", "np.minimum(np.asarray(w).astype(int), NW - 2)", "resource index capped at 8", "major", CTX)
a("rv09", R, "b, float) * k0[wi] / z0[wi]", "b, float) * k0[wi] * z0[wi]", "resource curve slope formula", "critical", CTX)
a("rv10", R, "cap = z * gammainc(a + 1, n / theta)", "cap = z * gammainc(a, n / theta)", "capped mean formula", "critical", CTX)
a("rv11", R, 'theta = par["phi"]', "theta = 1.0", "gamma scale ignores dispersion", "major", CTX)
a("rv12", R, 'a = np.maximum(z / par["phi"], 1e-6)', 'a = np.maximum(z * par["phi"], 1e-6)', "gamma shape inverted", "major", CTX)
a("rv13", R, "n = np.where(capped, np.maximum(need, 0.0), 1.0)", "n = np.where(capped, np.minimum(need, 0.0), 1.0)", "need floor becomes ceiling", "major", CTX)
a("rv14", R, "d = df[df.is_chase == 0]\n    league", "d = df[df.is_chase == 1]\n    league", "resource fit on chase states", "critical", CTX)
a("rv15", R, "ok = z > 5", "ok = z > 0", "dispersion fitted on all states", "minor", CTX)
a("rv16", R, "** 2 / z[ok])", "** 2 / z[ok] ** 2)", "dispersion formula", "major", CTX)
a("rv17", R, 'sw = np.sqrt(g["size"].values)', 'sw = np.ones(len(g))', "cell weights dropped from the fit", "major", CTX)
a("rv18", R, "np.concatenate([[1.0], np.cumprod(theta[1:NW])])", "np.concatenate([[1.0], theta[1:NW]])", "Z0 monotonicity (cumprod) removed", "critical", CTX)
a("rv19", R, '"need" if chase else "runs_before"', '"runs_before" if chase else "need"', "win-prob features swapped between innings", "major", CTX)
a("rv20", R, '"wkts_before": -1', '"wkts_before": 1', "win-prob monotone constraint reversed", "minor", CTX)
a("rv21", R, "models[chase + 1].predict_proba", "models[2 - chase].predict_proba", "innings-1 and innings-2 win models swapped", "major", CTX)
a("rv22", R, "z * m[np.asarray(league).astype(int)])", "z / m[np.asarray(league).astype(int)])", "league multiplier inverted", "major", CTX)

# ---------------------------------------------------------------- context
C = "context"
a("cx01", C, 'x = (df["R"].values - er) - V * (df["W"].values - ew)', 'x = (df["R"].values - er) + V * (df["W"].values - ew)', "wicket term sign flipped", "critical", CTX)
a("cx02", C, 'xr=asof.df.R.values - r.er.values', 'xr=asof.df.R.values', "xr replaced by raw runs", "critical", CTX)
a("cx03", C, '.predict_proba(X)[:, 1]', '.predict_proba(X)[:, 0]', "E[W] is P(no wicket)", "critical", CTX)
a("cx04", C, 'HistGradientBoostingRegressor(**TREES, **_categorical(cols)).fit(X, df["R"].values)', 'HistGradientBoostingRegressor(**TREES, **_categorical(cols)).fit(X, df["runs_bat"].values)', "runs model fitted on batter runs", "critical", CTX)
a("cx05", C, 'wicket=HistGradientBoostingClassifier(**TREES, **_categorical(cols)).fit(X, df["W"].values)', 'wicket=HistGradientBoostingClassifier(**TREES, **_categorical(cols)).fit(X, df["is_boundary"].values)', "wicket model fitted on boundaries", "critical", CTX)
a("cx06", C, "for mod in (sys.modules[__name__], runvalue):", "for mod in (sys.modules[__name__],):", "cache key ignores runvalue source", "major", CTX)
a("cx07", C, "repr((spec, TREES, len(df), code_hash()))", "repr((spec, TREES, code_hash()))", "cache key ignores the number of rows", "major", CTX)
a("cx08", C, "    h.update(pd.util.hash_pandas_object(df[cols], index=True).values.tobytes())\n", "", "cache key ignores the data values", "critical", CTX)
a("cx09", C, 'cols = sorted(set(spec.features) | {"R", "W", "rem_runs", "legal", "season", "need", "is_chase", "balls_left", "wkts_before"}', 'cols = sorted(set(spec.features) | {"R", "W"}', "cache key ignores the columns the remaining-runs fit uses", "critical", CTX)
a("cx10", C, "max_iter=150", "max_iter=15", "context trees 15 not 150", "major", CTX)
a("cx11", C, "min_samples_leaf=400, l2", "min_samples_leaf=40, l2", "context min leaf 40", "major", CTX)
a("cx12", C, "if USE_CACHE and p.exists():", "if p.exists():", "cache read even when switched off", "critical", CTX + [T + "guards.py"])

# ---------------------------------------------------------------- effects
E = "effects"
a("ef01", E, "sign = [1, 1, 1, -1, 1, -1]", "sign = [1, 1, 1, -1, 1, 1]", "bowler sign flipped", "critical", EFF)
a("ef02", E, "sign = [1, 1, 1, -1, 1, -1]", "sign = [1, 1, 1, 1, 1, -1]", "bowling-role sign flipped", "major", EFF)
a("ef03", E, "scale = [1.0, 1.0, faced, 1.0, faced, 1.0]", "scale = [1.0] * 6", "faced scaling dropped", "major", EFF)
a("ef04", E, "scale = [1.0, 1.0, faced, 1.0, faced, 1.0]", "scale = [1.0, 1.0, 1.0, 1.0, faced, 1.0]", "faced scaling dropped from batter role", "minor", EFF)
a("ef05", E, "FIXED_PENALTY, FIXED_PENALTY, batter, bowler]", "FIXED_PENALTY, FIXED_PENALTY, bowler, batter]", "batter and bowler penalties swapped", "critical", EFF)
a("ef06", E, "[FIXED_PENALTY, VENUE_PENALTY,", "[VENUE_PENALTY, FIXED_PENALTY,", "season-phase and venue penalties swapped", "major", EFF)
a("ef07", E, "VENUE_PENALTY, FIXED_PENALTY = 500.0, 1e-3", "VENUE_PENALTY, FIXED_PENALTY = 500.0, 1e3", "nuisance terms heavily penalised", "critical", EFF)
a("ef08", E, "VENUE_PENALTY, FIXED_PENALTY = 500.0, 1e-3", "VENUE_PENALTY, FIXED_PENALTY = 0.5, 1e-3", "venue penalty 0.5", "major", EFF)
a("ef09", E, "0.5 ** ((k - df.season.values) / half_life)", "0.5 ** ((df.season.values - k) / half_life)", "recency weights reversed", "critical", EFF)
a("ef10", E, "0.5 ** ((k - df.season.values) / half_life)", "0.5 ** ((k - df.season.values) * half_life)", "half-life inverted", "major", EFF)
a("ef11", E, 'np.where(df.league.values == "ipl", 1.0, OTHER_LEAGUE_WEIGHT)', 'np.where(df.league.values == "ipl", OTHER_LEAGUE_WEIGHT, 1.0)', "league weights swapped", "major", EFF)
a("ef12", E, "est = est - np.average(est[codes], weights=w)", "est = est", "effects not centred", "critical", EFF)
a("ef13", E, "est = est - np.average(est[codes], weights=w)", "est = est - np.average(est[codes])", "centring unweighted", "minor", EFF)
a("ef14", E, "if not role_effect:", "if role_effect:", "role_effect flag inverted", "major", EFF)
a("ef15", E, 'pos["mean"] <= 2.6, pos["mean"] <= 5.5', 'pos["mean"] <= 5.5, pos["mean"] <= 5.5', "no opener role", "minor", EFF)
a("ef16", E, 'np.select([n < 60, death >= 0.35, pp >= 0.40]', 'np.select([n < 600, death >= 0.35, pp >= 0.40]', "bowling roles need 600 balls", "minor", EFF)
a("ef17", E, "Xw.T @ df._y.values)", "X.T @ df._y.values)", "weights omitted from the normal-equation right side", "critical", EFF)
a("ef18", E, "    df = df[df._y.notna()]\n", "", "NaN residual rows kept", "major", EFF)
a("ef19", E, "runs.bat_eff + wickets.bat_eff", "runs.bat_eff - wickets.bat_eff", "split: wicket effect subtracted for batters", "critical", EFF)
a("ef20", E, "d.x - d.xr, k, spec.half_life)", "d.x, k, spec.half_life)", "split wicket target includes the runs part", "critical", EFF)
a("ef21", E, "return fit_effects(d, d.x, k, p[\"batter\"], p[\"bowler\"], spec.half_life)", "return fit_effects(d, d.xr, k, p[\"batter\"], p[\"bowler\"], spec.half_life)", "joint rating fitted on runs only", "critical", EFF)
a("ef22", E, 'p["batter_wickets"], p["bowler_wickets"], half_life)', 'p["batter_runs"], p["bowler_runs"], half_life)', "wicket residual shrunk with runs penalties", "major", EFF)
a("ef23", E, "est = theta[off[player]:off[player + 1]] + theta[off[role] +", "est = theta[off[player]:off[player + 1]] + 0 * theta[off[role] +", "role term dropped from the player estimate", "major", EFF)
a("ef24", E, 'key = df.season.astype(str) + "_" + df.phase.astype(str)', 'key = df.season.astype(str)', "season x phase term loses phase", "major", EFF)
a("ef25", E, 'key = df.league.astype(str) + "_" + key', 'key = key', "league dropped from the season term", "major", EFF)

# ---------------------------------------------------------------- features
F = "features"
a("ft01", F, "v = v - v.groupby([h.league.values, h.season.values]).transform(\"mean\")", "v = v - v.groupby([h.season.values]).transform(\"mean\")", "history centred by season only", "major", FEA)
a("ft02", F, "    if centre:\n", "    if False:\n", "history centring switched off", "critical", FEA)
a("ft03", F, 'SIGN = {"bat": 1.0, "bowl": -1.0}', 'SIGN = {"bat": 1.0, "bowl": 1.0}', "bowler sign flipped in features", "critical", FEA)
a("ft04", F, "sign = dict(runs=1, bnd=1, dot=-1, wk=-1)", "sign = dict(runs=1, bnd=1, dot=1, wk=-1)", "dot sign", "major", FEA)
a("ft05", F, "sign = dict(runs=1, bnd=1, dot=-1, wk=-1)", "sign = dict(runs=1, bnd=1, dot=-1, wk=1)", "wicket sign", "major", FEA)
a("ft06", F, 'h = h[h.faced == 1] if side == "bat" else h', "h = h", "wides count as balls faced in batter history", "major", FEA)
a("ft07", F, "rate = shrink if shrunk else (lambda total, n, s2: total / n)", "rate = (lambda total, n, s2: total / n) if shrunk else shrink", "shrunk flag inverted", "critical", FEA)
a("ft08", F, 'd["xr"] -= d.groupby(["league", "season", "phase"]).xr.transform("mean")', 'd["xr"] -= 0', "demeaned() is a no-op", "critical", FEA)
a("ft09", F, 'd["xr"] -= d.groupby(["league", "season", "phase"]).xr.transform("mean")', 'd["xr"] -= d.groupby(["league", "season"]).xr.transform("mean")', "demeaned() drops phase", "major", FEA)
a("ft10", F, 'd["w"] = np.where(d.league == "ipl", 1.0, OTHER_LEAGUE_WEIGHT)', 'd["w"] = 1.0', "delivery weight ignores league", "major", FEA)
a("ft11", F, "recent = d[d.season >= k - 2]", "recent = d[d.season >= k - 3]", "recent window 4 seasons", "major", FEA)
a("ft12", F, "recent = d[d.season >= k - 2]", "recent = d[d.season >= k - 1]", "recent window 2 seasons", "major", FEA)
a("ft13", F, 'F["form_season"] = sg * rate(d[d.season == k])[0]', 'F["form_season"] = sg * rate(d[d.season == k - 1])[0]', "form_season is the season before", "major", FEA)
a("ft14", F, ".groupby(key).tail(10)", ".groupby(key).head(10)", "last-10 matches become the first 10", "major", FEA)
a("ft15", F, 'F["career"] = sg * rate(d)[0]', 'F["career"] = rate(d)[0]', "career sign for bowlers", "major", FEA)
a("ft16", F, 'pos.apply(lambda s: (s <= 3).mean())', 'pos.apply(lambda s: (s <= 4).mean())', "pos_top counts 4", "minor", FEA)
a("ft17", F, 'out = pd.DataFrame({"n": g.size(), "y_runs": SIGN[side] * g.xr.mean(), "y_full": SIGN[side] * g.x.mean()})', 'out = pd.DataFrame({"n": g.size(), "y_runs": g.xr.mean(), "y_full": g.x.mean()})', "targets lose the bowler sign", "critical", FEA)
a("ft18", F, 'out["y_wk"] = out.y_full - out.y_runs', 'out["y_wk"] = out.y_runs - out.y_full', "y_wk sign", "major", FEA)
a("ft19", F, 't = t[t.faced == 1] if side == "bat" else t\n    g = t.groupby', 't = t\n    g = t.groupby', "wides counted in batter targets", "major", FEA)
a("ft20", F, "s2 = float(np.average(d.xr ** 2, weights=d.w))", "s2 = float(np.average(d.xr ** 2))", "granular noise variance unweighted", "minor", FEA)
a("ft21", F, 'F[f"ph{ph}_share"] = f.groupby(key).w.sum() / n3', 'F[f"ph{ph}_share"] = f.groupby(key).w.sum()', "phase share not normalised", "major", FEA)
a("ft22", F, 'F[f"ph{ph}_xr"] = sg * rate(f)[0]', 'F[f"ph{ph}_xr"] = rate(f)[0]', "phase rates lose the bowler sign", "major", FEA)
a("ft23", F, '("dot", (runs == 0) * 1.0, -1)', '("dot", (runs == 0) * 1.0, 1)', "granular dot sign", "major", FEA)
a("ft24", F, '"dot": ((h.runs_bat if side == "bat" else h.R) == 0) * 1.0', '"dot": ((h.runs_bat if side == "bat" else h.R) == 1) * 1.0', "dot = single", "major", FEA)

# ---------------------------------------------------------------- stats
S = "stats"
a("st01", S, "tau2 / (tau2 + s2 / n) * (m - mu)", "tau2 / (tau2 + s2) * (m - mu)", "shrink ignores n", "critical", STA)
a("st02", S, "mu = np.average(m, weights=n)", "mu = m.mean()", "shrink toward unweighted mean", "major", STA)
a("st03", S, "np.average((m - mu) ** 2 - s2 / n, weights=n), 1e-9)", "np.average((m - mu) ** 2, weights=n), 1e-9)", "tau2 not noise-corrected", "critical", STA)
a("st04", S, "return mu + tau2 /", "return mu - tau2 /", "shrink sign", "critical", STA)
a("st05", S, "D[cols] = D[cols] - D.groupby(list(by))[cols].transform(\"mean\")", "D[cols] = D[cols]", "demean is a no-op", "critical", STA)
a("st06", S, 'by=("side", "season")', 'by=("side",)', "demean within side only", "critical", STA)
a("st07", S, "rows = [v.index.values for _, v in g.groupby(player)]", "rows = [np.array([i]) for i in range(len(g))]", "bootstrap over rows, not players", "critical", STA)
a("st08", S, "* np.bincount(rng.integers(nse, size=nse), minlength=nse)[si]", "", "two-way bootstrap loses season resampling", "critical", STA)
a("st09", S, "w = np.bincount(rng.integers(npl, size=npl), minlength=npl)[pi] * ", "w = ", "two-way bootstrap loses player resampling", "critical", STA)
a("st10", S, "a = (1 - level) / 2", "a = (1 - level)", "interval is 90% not 95%", "critical", STA)
a("st11", S, "return draws.quantile(a), draws.quantile(1 - a)", "return draws.quantile(1 - a), draws.quantile(a)", "interval bounds swapped", "critical", STA)
a("st12", S, "(len(p) - rank) * p[i]", "(len(p) - rank - 1) * p[i]", "Holm multiplier off by one", "critical", STA)
a("st13", S, "running = max(running, min(1.0, (len(p) - rank) * p[i]))", "running = min(1.0, (len(p) - rank) * p[i])", "Holm not monotone", "major", STA)
a("st14", S, "return adj, adj <= alpha", "return adj, adj < alpha", "Holm reject strict", "minor", STA)
a("st15", S, "order = np.argsort(p)", "order = np.argsort(-p)", "Holm steps from the largest p", "critical", STA)
a("st16", S, "2 * min((d <= null).mean(), (d >= null).mean())", "min((d <= null).mean(), (d >= null).mean())", "p-value one-sided", "major", STA)
a("st17", S, "+ 1.0 / (len(d) + 1)", "", "p-value without +1 correction", "minor", STA)
a("st18", S, "if w.sum() == 0:\n            continue", "if w.sum() < 0:\n            continue", "empty draw crashes (guard removed)", "minor", STA)

# ---------------------------------------------------------------- state_space
SS = "state_space"
a("ss01", SS, "P = np.where(seen, P + q, P)", "P = np.where(seen, P, P)", "no drift added in Kalman prediction", "critical", EFF)
a("ss02", SS, "if best is None or ll > best[0]:", "if best is None or ll < best[0]:", "drift likelihood minimised", "critical", EFF)
a("ss03", SS, "S = P[obs] + s2 / n[obs, t]", "S = P[obs] + s2", "noise ignores n", "critical", EFF)
a("ss04", SS, "m[obs] += K * v", "m[obs] += 0.5 * K * v", "half gain", "critical", EFF)
a("ss05", SS, "P[obs] *= 1 - K", "P[obs] *= 1 + K", "variance update sign", "critical", EFF)
a("ss06", SS, 'key, sign = ("batter_pid", 1.0) if side == "bat" else ("bowler_pid", -1.0)', 'key, sign = ("batter_pid", 1.0) if side == "bat" else ("bowler_pid", 1.0)', "state-space bowler sign", "critical", EFF)
a("ss07", SS, "np.nan_to_num(P, nan=tau ** 2) + q)", "np.nan_to_num(P, nan=tau ** 2))", "predictive sd omits one step of drift", "major", EFF)
a("ss08", SS, "s2 = float(np.average(d.xr ** 2, weights=d.w))", "s2 = float(d.xr.var())", "noise variance via var()", "minor", EFF)
a("ss09", SS, "Q = [0.0, 1e-4,", "Q = [1e-4,", "q = 0 removed from grid", "major", EFF)
a("ss10", SS, "P, m = np.where(first, tau2, P), np.where(first, 0.0, m)", "P, m = np.where(first, tau2, P), np.where(first, 0.1, m)", "prior mean 0.1", "major", EFF)
a("ss11", SS, "ll += -0.5 * np.sum(np.log(2 * np.pi * S) + v ** 2 / S)", "ll += -0.5 * np.sum(np.log(S) + v ** 2 / S)", "drop 2*pi constant (should be equivalent)", "equiv", EFF)
a("ss12", SS, "return (sign * (s / n.where(n > 0)).fillna(0.0)).values", "return ((s / n.where(n > 0)).fillna(0.0)).values", "panel loses sign", "critical", EFF)
a("ss13", SS, "g = d.assign(_v=d.xr * d.w).groupby([key, \"season\"])", "g = d.assign(_v=d.xr).groupby([key, \"season\"])", "panel sums unweighted xr over weighted counts", "major", EFF)

# ---------------------------------------------------------------- reliability
RL = "reliability"
a("rl01", RL, "rel = 2 * r / (1 + r)", "rel = r", "Spearman-Brown dropped", "critical", [T + "models.py"])
a("rl02", RL, "ceiling=np.sqrt(max(rel, 0))", "ceiling=rel", "ceiling = reliability not sqrt", "critical", [T + "models.py"])
a("rl03", RL, "ok = demean(ok, [\"a\", \"b\"])", "ok = ok", "halves not centred", "major", [T + "models.py"])
a("rl04", RL, "[0::2]", "[0::1]", "odd/even split degenerate (all matches in a)", "major", [T + "models.py"])
a("rl05", RL, "dropped=int((H.side == side).sum() - len(g))", "dropped=0", "dropped count hidden", "minor", [T + "models.py"])

# ---------------------------------------------------------------- forecast
FC = "forecast"
a("fc01", FC, 'return demean(D, TARGETS)', "return D", "prepare() does not demean targets", "critical", FEA)
a("fc02", FC, 'return demean(D, TARGETS)', "return demean(D, TARGETS + RATE)", "prepare() also demeans predictors across rows", "critical", FEA)
a("fc03", FC, "train, test = g[g.season < s], g[g.season == s]\n            p = GRID", "train, test = g[g.season <= s], g[g.season == s]\n            p = GRID", "learner trained on the scored season", "critical", FEA)
a("fc04", FC, "for v in (s - 2, s - 1)]", "for v in (s - 1, s)]", "search scored on the scored season", "critical", FEA)
a("fc05", FC, "p = GRID[name][int(np.argmax(score))]", "p = GRID[name][int(np.argmin(score))]", "worst setting chosen", "critical", FEA)
a("fc06", FC, "folds = [(train[train.season < v], train[train.season == v]) for v in (s - 2, s - 1)]", "folds = [(g[g.season < v], g[g.season == v]) for v in (s - 2, s - 1)]", "search folds drawn from all seasons", "critical", FEA)
a("fc07", FC, "return 0.0 if np.std(prediction) < 1e-9 else np.corrcoef(prediction, outcome)[0, 1]", "return np.corrcoef(prediction, outcome)[0, 1]", "constant forecast not scored zero", "minor", FEA)
a("fc08", FC, "X[c] = e[f\"{side}_eff\"].reindex(T.index).fillna(0)", "X[c] = e[f\"{side}_eff\"].reindex(T.index).fillna(e[f\"{side}_eff\"].max())", "effects fill = max over all", "major", FEA)
a("fc09", FC, "fillna(fa[c].mean())", "fillna(0.0)", "unseen fill zero not as-of mean", "minor", FEA)
a("fc10", FC, "X = X.join(G).fillna(G.mean())", "X = X.join(G).fillna(X.mean())", "granular fill = mean of the selected players (selection-based)", "critical", FEA)
a("fc11", FC, "h_all = pooled[pooled.season.between(k - 2, k)]", "h_all = pooled[pooled.season.between(k - 2, k + 1)]", "history window includes a future season", "critical", FEA)
a("fc12", FC, "h_all = pooled[pooled.season.between(k - 2, k)]", "h_all = pooled[pooled.season.between(k - 1, k)]", "history window of 2 seasons", "major", FEA)
a("fc13", FC, "        k = s - 1\n        t = context.frame(asof.AsOf(SPLIT, s))", "        k = s\n        t = context.frame(asof.AsOf(SPLIT, s))", "predictors built as of the target season", "critical", FEA)
a("fc14", FC, "t = context.frame(asof.AsOf(SPLIT, s))\n        t = t[t.season == s]", "t = context.frame(asof.AsOf(SPLIT, s))\n        t = t[t.season >= s - 1]", "targets include the previous season", "critical", FEA)
a("fc15", FC, "T = T[T.n >= MIN_TARGET_DELIVERIES]", "T = T[T.n >= 1]", "target eligibility floor removed", "major", FEA)
a("fc16", FC, 'effect = {"effect_split": player_effects(SPLIT, context.frame(asof.AsOf(SPLIT, k)), k), "effect_pooled"', 'effect = {"effect_split": player_effects(SPLIT, context.frame(asof.AsOf(SPLIT, k + 1)), k), "effect_pooled"', "split effects fitted on the target season (leak)", "critical", FEA)
a("fc17", FC, 'D["group"] = np.where(D.log_prior_ipl >= np.log1p(NEWCOMER_DELIVERIES), "established", "newcomer")', 'D["group"] = np.where(D.log_prior_ipl >= np.log1p(NEWCOMER_DELIVERIES), "newcomer", "established")', "newcomer/established labels swapped", "major", FEA)
a("fc18", FC, "X[\"ss_mean\"] = X.ss_mean.fillna(0.0)", "X[\"ss_mean\"] = X.ss_mean.fillna(X.ss_mean.max())", "ss_mean fill = max over all players", "major", FEA)
a("fc19", FC, 'D[c] = D[c].fillna(0.0)\n    return', 'D[c] = D[c].fillna(D[c].mean())\n    return', "prepare fills with the all-season mean", "critical", FEA)
a("fc20", FC, "A = lambda f: np.c_[np.ones(len(f)), f[cols].values]", "A = lambda f: np.c_[f[cols].values]", "OLS without intercept", "major", FEA)
a("fc21", FC, "return A(test) @ np.linalg.lstsq(A(train), train[target].values, rcond=None)[0]", "return A(test) @ np.linalg.lstsq(A(test), test[target].values, rcond=None)[0]", "OLS fitted on the test rows", "critical", FEA)
a("fc22", FC, "reliability.halves(t, side, T.index)", "reliability.halves(t, side, T.index.sort_values(ascending=False))", "halves alignment (should be equivalent: reindexed by pid)", "equiv", FEA)

# ---------------------------------------------------------------- repeatability
RP = "repeatability"
a("rp01", RP, 'h[v] = h[v] - h.groupby("season")[v].transform("mean")', "h[v] = h[v]", "demean_pairs season is a no-op", "critical", [T + "repeatability.py"])
a("rp02", RP, 'h.groupby(["season", "role_A"])[v].transform("mean")', 'h.groupby(["season"])[v].transform("mean")', "season_role ignores role", "major", [T + "repeatability.py"])
a("rp03", RP, "elif how != \"pooled\":\n        raise ValueError(how)", "elif False:\n        raise ValueError(how)", "unknown adjust accepted", "minor", [T + "repeatability.py"])
a("rp04", RP, 'diff = lambda t: {f"{a}-{b}": t[f"{a}_A"].corr(t[f"{a}_B"]) - t[f"{b}_A"].corr(t[f"{b}_B"])', 'diff = lambda t: {f"{a}-{b}": t[f"{b}_A"].corr(t[f"{b}_B"]) - t[f"{a}_A"].corr(t[f"{a}_B"])', "compare sign reversed", "critical", [T + "repeatability.py"])
a("rp05", RP, "f, v = demean_pairs(g, cols, how)\n        pairs_", "f, v = demean_pairs(g, cols, 'pooled')\n        pairs_", "compare ignores the adjustment", "critical", [T + "repeatability.py"])
a("rp06", RP, "cost = float(d.V.mean()) if cost is None else cost", "cost = 0.0 if cost is None else cost", "raw_net cost 0", "major", [T + "repeatability.py"])
a("rp07", RP, 'net = (f.R - cost * f.W)', 'net = (f.R + cost * f.W)', "raw_net sign", "critical", [T + "repeatability.py"])
a("rp08", RP, "bnet = (h.R - cost * h.W)", "bnet = (h.R + cost * h.W)", "bowler raw_net sign", "major", [T + "repeatability.py"])
a("rp09", RP, '"economy": -total / legal * 6', '"economy": total / legal * 6', "economy sign", "critical", [T + "repeatability.py"])
a("rp10", RP, '"strike_rate": total / n * 100', '"strike_rate": total / n', "strike rate scale (correlation invariant: expect survive)", "equiv", [T + "repeatability.py"])
a("rp11", RP, "if a.n[p] >= least and b.n[p] >= least]", "if a.n[p] >= least or b.n[p] >= least]", "minimum balls need only one sample", "major", [T + "repeatability.py"])
a("rp12", RP, 'odd = d.match_id.isin(set(order.iloc[0::2]))', 'odd = d.match_id.isin(set(order.iloc[0:len(order) // 2]))', "halves by first/second half of season, not odd/even", "major", [T + "repeatability.py"])
a("rp13", RP, 'add("adjacent", s, sample_stats(spec, season(spec, s + 1, s), s), sample_stats(spec, season(spec, s + 1, s + 1), s + 1), 120)', 'add("adjacent", s, sample_stats(spec, season(spec, s + 1, s), s), sample_stats(spec, season(spec, s + 1, s + 1), s + 1), 60)', "adjacent minimum 60 balls", "major", [T + "repeatability.py"])
a("rp14", RP, "def season(spec, k, s):\n    \"\"\"Season s seen through the context model of season k.\"\"\"\n    d = context.frame(asof.AsOf(spec, k))", "def season(spec, k, s):\n    \"\"\"Season s seen through the context model of season k.\"\"\"\n    d = context.frame(asof.AsOf(spec, k + 1))", "context model fitted one season too late", "critical", [T + "repeatability.py", LM])
a("rp15", RP, '"average": total / out.reindex(n.index).fillna(0).clip(lower=1)', '"average": total / out.reindex(n.index).fillna(0)', "batting average divides by zero", "minor", [T + "repeatability.py"])
a("rp16", RP, 'return d[d.out_pid.notna() & ~d.out_kind.isin(NOT_OUT)].groupby("out_pid").size()', 'return d[d.out_pid.notna()].groupby("out_pid").size()', "retirements counted as dismissals", "minor", [T + "repeatability.py"])
a("rp17", RP, '"dot_rate": -g.dot.mean()', '"dot_rate": g.dot.mean()', "batter dot-rate sign", "major", [T + "repeatability.py"])

# ---------------------------------------------------------------- repeat_fair
RF = "repeat_fair"
a("rf01", RF, 'label = "EQUIVALENT" if (lo > -margin and hi < margin)', 'label = "EQUIVALENT" if (lo > -margin or hi < margin)', "equivalence needs only one bound", "critical", [T + "repeat_fair.py"])
a("rf02", RF, 'else "BETTER" if lo > 0 else "WORSE" if hi < 0 else "INCONCLUSIVE"', 'else "BETTER" if lo > 0 else "WORSE" if hi < 1 else "INCONCLUSIVE"', "WORSE threshold", "major", [T + "repeat_fair.py"])
a("rf03", RF, 'else "BETTER" if lo > 0 else', 'else "BETTER" if hi > 0 else', "BETTER uses upper bound", "critical", [T + "repeat_fair.py"])
a("rf04", RF, "MARGIN = 0.15", "MARGIN = 0.30", "equivalence margin 0.30", "critical", [T + "repeat_fair.py"])
a("rf05", RF, "float((draws <= -margin).mean()), float((draws >= margin).mean())) + 1.0", "float((draws <= -margin).mean()), float((draws >= margin).mean())) - 1.0", "TOST p sign of correction", "major", [T + "repeat_fair.py"])
a("rf06", RF, "p_tost = max(", "p_tost = min(", "TOST p uses the smaller tail", "critical", [T + "repeat_fair.py"])
a("rf07", RF, "np.percentile(draws, [2.5, 97.5])", "np.percentile(draws, [5, 95])", "decision interval 90%", "critical", [T + "repeat_fair.py"])
a("rf08", RF, "P[cols] = P[cols] - P.groupby(list(by))[cols].transform(\"mean\")", "P[cols] = P[cols]", "centre is a no-op", "critical", [T + "repeat_fair.py"])
a("rf09", RF, 'by=("league", "season")):', 'by=("season",)):', "centre by season only", "major", [T + "repeat_fair.py"])
a("rf10", RF, "t[f\"{adjusted}_A\"].corr(t[f\"{adjusted}_B\"], method=method) - t[f\"{raw}_A\"].corr(t[f\"{raw}_B\"], method=method)", "t[f\"{raw}_A\"].corr(t[f\"{raw}_B\"], method=method) - t[f\"{adjusted}_A\"].corr(t[f\"{adjusted}_B\"], method=method)", "difference sign (adjusted minus raw reversed)", "critical", [T + "repeat_fair.py"])
a("rf11", RF, 'R["p_tost_holm"], _ = holm(R.p_tost.values)', 'R["p_tost_holm"] = R.p_tost.values', "Holm not applied", "critical", [T + "repeat_fair.py"])
a("rf12", RF, "R[\"equivalence_supported\"] = R.p_tost_holm < 0.05", "R[\"equivalence_supported\"] = R.p_tost_holm < 0.5", "equivalence p threshold 0.5", "critical", [T + "repeat_fair.py"])
a("rf13", RF, "first_two.label.isin([\"EQUIVALENT\", \"BETTER\"]).all()", "first_two.label.isin([\"EQUIVALENT\", \"BETTER\"]).any()", "success needs only one of the first two", "critical", [T + "repeat_fair.py"])
a("rf14", RF, "(P.n_A >= MIN_BALLS) & (P.n_B >= MIN_BALLS)", "(P.n_A >= MIN_BALLS) | (P.n_B >= MIN_BALLS)", "pair minimum balls OR", "major", [T + "repeat_fair.py"])
a("rf15", RF, "A, B = S[S.season == k - lag], S[S.season == k]", "A, B = S[S.season == k - lag], S[S.season == k - lag]", "pair B is the same season as A", "critical", [T + "repeat_fair.py"])
a("rf16", RF, "frame = context.frame(asof.AsOf(POOLED, k))\n        S = sample_stats", "frame = context.frame(asof.AsOf(POOLED, k + 1))\n        S = sample_stats", "pairs from the model fitted one season later", "critical", [T + "repeat_fair.py", LM])
a("rf17", RF, 'T[c] = -T[c]', 'T[c] = T[c]', "bowling residual sign not flipped", "critical", [T + "repeat_fair.py"])
a("rf18", RF, 'T["economy"] = -T.runs / T.legal.clip(lower=1) * 6', 'T["economy"] = T.runs / T.legal.clip(lower=1) * 6', "economy sign (repeat_fair)", "critical", [T + "repeat_fair.py"])
a("rf19", RF, "net=frame.R - cost * frame.W", "net=frame.R + cost * frame.W", "raw_net sign (repeat_fair)", "critical", [T + "repeat_fair.py"])
a("rf20", RF, 'f = g[g.faced == 1] if side == "bat" else g', "f = g", "wides count in batter sample", "major", [T + "repeat_fair.py"])
a("rf21", RF, "float(context.residuals(asof.AsOf(POOLED, k)).V.mean())", "float(context.residuals(asof.AsOf(POOLED, k)).V.median())", "cost = median V", "minor", [T + "repeat_fair.py"])

# ---------------------------------------------------------------- persistence
PS = "persistence"
PT = [T + "persistence.py"]
a("ps01", PS, "return a * np.maximum(n, 1e-9) ** (-gamma) + b", "return a * np.maximum(n, 1e-9) ** (gamma) + b", "noise rises with n", "critical", PT)
a("ps02", PS, "return a * np.maximum(n, 1e-9) ** (-gamma) + b", "return a * np.maximum(n, 1e-9) ** (-gamma) - b", "noise floor sign", "major", PT)
a("ps03", PS, "P = np.where(seen, P + q, P)\n        first = obs & ~seen\n        P = np.where(first, tau2, P)", "P = np.where(seen, P, P)\n        first = obs & ~seen\n        P = np.where(first, tau2, P)", "persistence Kalman: no drift", "critical", PT)
a("ps04", PS, "ll += -0.5 * np.sum(np.log(2 * np.pi * S) + v ** 2 / S)\n        K = P[obs] / S\n        m[obs] += K * v\n        P[obs] *= 1 - K\n    return m, P, ll\n\n\ndef nll", "ll += 0.5 * np.sum(np.log(2 * np.pi * S) + v ** 2 / S)\n        K = P[obs] / S\n        m[obs] += K * v\n        P[obs] *= 1 - K\n    return m, P, ll\n\n\ndef nll", "likelihood sign flipped (minimised)", "critical", PT)
a("ps05", PS, "return r.x, -r.fun\n\n\ndef simulate", "return r.x, r.fun\n\n\ndef simulate", "fit returns the negative log-likelihood", "critical", PT)
a("ps06", PS, "lr = max(2 * (l1 - l0), 0.0)\n    out", "lr = max(2 * (l0 - l1), 0.0)\n    out", "LR statistic reversed", "critical", PT)
a("ps07", PS, "float(0.5 * chi2.sf(lr, 1)) if lr > 0 else 1.0", "float(chi2.sf(lr, 1)) if lr > 0 else 1.0", "asymptotic p without the boundary half", "major", PT)
a("ps08", PS, 'out["p_boot"] = (exceed + 1) / (boot + 1)', 'out["p_boot"] = exceed / boot', "bootstrap p without +1", "major", PT)
a("ps09", PS, "exceed += 2 * (m1 - m0) >= lr", "exceed += 2 * (m1 - m0) <= lr", "bootstrap p counts the wrong tail", "critical", PT)
a("ps10", PS, "ys = simulate(n, tau0, 0.0, a0, g0, b0, rng)", "ys = simulate(n, tau0, float(np.exp(x1[1])), a0, g0, b0, rng)", "null simulated from the alternative (q>0)", "critical", PT)
a("ps11", PS, "th = np.where(first, m0 + rng.normal(0, tau, len(n)), th)", "th = np.where(first, m0 + rng.normal(0, tau ** 2, len(n)), th)", "simulate: tau used as variance", "major", PT)
a("ps12", PS, "np.sqrt(R[:, t]), 0.0)", "R[:, t], 0.0)", "simulate: noise variance used as sd", "major", PT)
a("ps13", PS, "(rng.normal(0, np.sqrt(q), len(n)) if q > 0 else 0.0)", "(rng.normal(0, q, len(n)) if q > 0 else 0.0)", "simulate: drift variance used as sd", "major", PT)
a("ps14", PS, "n = np.where(n >= minimum, n, 0.0)", "n = np.where(n <= minimum, n, 0.0)", "minimum-balls filter reversed", "major", PT)
a("ps15", PS, "ok = (n[:, t] >= minimum) & (n[:, t + L] >= minimum)", "ok = (n[:, t] >= minimum) | (n[:, t + L] >= minimum)", "lag covariance needs one season only", "major", PT)
a("ps16", PS, '"lag1_minus_lag45": f[f.lag == 1]["prod"].mean() - f[f.lag.isin([4, 5])]["prod"].mean()', '"lag1_minus_lag45": f[f.lag == 1]["prod"].mean() - f[f.lag.isin([4])]["prod"].mean()', "lag 4-5 contrast uses lag 4 only", "minor", PT)
a("ps17", PS, "np.nan_to_num(P, nan=tau ** 2) + q}, index=idx)", "np.nan_to_num(P, nan=tau ** 2)}, index=idx)", "forecast level variance omits drift step", "major", PT)
a("ps18", PS, "d = features.demeaned(context.frame(asof.AsOf(POOLED, k)))", "d = features.demeaned(context.frame(asof.AsOf(POOLED, k + 1)))", "persistence panel built from a window one season ahead", "critical", PT + [LM])
a("ps19", PS, 'd = d[d.faced == 1] if side == "bat" else d', "d = d", "wides in batter panel", "major", PT)
a("ps20", PS, "HI = np.array([np.log(.6), np.log(.05), np.log(60.0), 1.4, np.log(2.0)])", "HI = np.array([np.log(.6), np.log(.05), np.log(60.0), 0.4, np.log(2.0)])", "gamma upper bound 0.4", "major", PT)
a("ps21", PS, "return np.exp(x[0]), 0.0, np.exp(x[1]), x[2], np.exp(x[3])", "return np.exp(x[0]), 1e-3, np.exp(x[1]), x[2], np.exp(x[3])", "q=0 null actually fixes q=1e-3", "critical", PT)
a("ps22", PS, "x0, l0 = fit(y, n, True, start=np.r_[x1[0], x1[2:]])\n    lr", "x0, l0 = fit(y, n, False, start=x1)\n    lr", "null model not constrained (q free)", "critical", PT)
a("ps23", PS, "K = P[obs] / S\n        m[obs] += K * v\n        P[obs] *= 1 - K\n    return m, P, ll\n\n\ndef nll", "K = P[obs] / S\n        m[obs] += K * v\n        P[obs] *= 1 + K\n    return m, P, ll\n\n\ndef nll", "persistence variance update sign", "critical", PT)

# ---------------------------------------------------------------- stabilisation
SB = "stabilisation"
ST = [T + "stabilisation.py"]
a("sb01", SB, "return M[tot >= minimum].reset_index(drop=True)", "return M[tot > minimum].reset_index(drop=True)", "minimum-balls boundary", "minor", ST)
a("sb02", SB, "z = f[col] * features.SIGN[side]", "z = f[col]", "match table loses bowler sign", "major", ST)
a("sb03", SB, "    rel = 2 * r / (1 + r)\n    return r, rel, float", "    rel = r\n    return r, rel, float", "stabilisation Spearman-Brown dropped", "critical", ST)
a("sb04", SB, "H = _season_demean(H.dropna(subset=[\"a\", \"b\"]), [\"a\", \"b\"])", "H = H.dropna(subset=[\"a\", \"b\"])", "halves not season-centred", "major", ST)
a("sb05", SB, "in_a[M.index.get_indexer(idx)] = M.loc[idx, \"match_id\"].isin(set(ids[0::2])).values", "in_a[M.index.get_indexer(idx)] = (np.arange(len(idx)) % 2 == 0)", "halves split by delivery/row, not by match", "critical", ST)
a("sb06", SB, "pick = set(rng.permutation(ids)[: len(ids) // 2])", "pick = set(rng.permutation(ids)[: len(ids) // 4])", "random split 1/4 vs 3/4", "major", ST)
a("sb07", SB, "if na <= nb:", "if na >= nb:", "balanced split adds to the larger half", "major", ST)
a("sb08", SB, "/ (1 - M.n / N).clip(lower=1e-9)", "", "HC2 leverage correction dropped", "major", ST)
a("sb09", SB, "/ (N.groupby([M.pid, M.season]).first() ** 2)", "/ (N.groupby([M.pid, M.season]).first())", "cluster variance divides by N not N^2", "critical", ST)
a("sb10", SB, "v = v.where(J.groupby([M.pid, M.season]).first() > 1)", "v = v", "single-match players kept in cluster variance", "major", ST)
a("sb11", SB, "* (Jf - 1) / Jf", "/ Jf", "jackknife factor (J-1)/J dropped", "critical", ST)
a("sb12", SB, "rel = 1 - F.v.mean() / F.ybar.var(ddof=1)", "rel = 1 - F.v.mean() / F.ybar.var(ddof=0)", "ybar variance ddof=0", "minor", ST)
a("sb13", SB, "rel = 1 - F.v.mean() / F.ybar.var(ddof=1)", "rel = 1 - F.v.median() / F.ybar.var(ddof=1)", "median noise variance", "major", ST)
a("sb14", SB, "F = _season_demean(F, [\"ybar\"])", "F = F", "ceiling rows not season-centred", "major", ST)
a("sb15", SB, "float(n_bar * (1 - rel) / rel) if rel > 0", "float(n_bar * rel / (1 - rel)) if rel > 0", "half-reliability point inverted", "major", ST)
a("sb16", SB, "ceiling_lo=float(np.sqrt(max(2 * np.quantile(rs, .025) / (1 + np.quantile(rs, .025)), 0))),\n                         ceiling_hi=float(np.sqrt(max(2 * np.quantile(rs, .975) / (1 + np.quantile(rs, .975)), 0))))", "ceiling_lo=float(np.sqrt(max(2 * np.quantile(rs, .975) / (1 + np.quantile(rs, .975)), 0))),\n                         ceiling_hi=float(np.sqrt(max(2 * np.quantile(rs, .025) / (1 + np.quantile(rs, .025)), 0))))", "split-estimator ceiling interval bounds swapped", "major", ST)
a("sb17", SB, "rr = rs.mean(); rl = 2 * rr / (1 + rr)", "rr = rs.mean(); rl = rr", "all_estimates Spearman-Brown dropped", "critical", ST)
a("sb18", SB, "ids[0::2]", "ids[1::2]", "odd/even swapped (symmetric: should be equivalent)", "equiv", ST)
a("sb19", SB, "resid2 = (M.s - M.n * ybar) ** 2", "resid2 = (M.s - ybar) ** 2", "cluster residual ignores match size", "critical", ST)

# ---------------------------------------------------------------- marcel
MC = "marcel"
MT = [T + "marcel.py"]
a("mc01", MC, "return (num / (den + n0)).rename(\"marcel\")", "return (num / den).rename(\"marcel\")", "ballast dropped", "critical", MT)
a("mc02", MC, "d = d[d.season.between(s - back, s - 1)]", "d = d[d.season.between(s - back, s)]", "history includes the target season", "critical", MT)
a("mc03", MC, "d = context.frame(asof.AsOf(POOLED, s - 1))\n        d = features.demeaned(d)", "d = context.frame(asof.AsOf(POOLED, s))\n        d = features.demeaned(d)", "context model fitted through the target season", "critical", MT + [LM])
a("mc04", MC, "lag=s - g.j", "lag=g.j - s", "lag sign (weights vanish)", "critical", MT)
a("mc05", MC, 'd["x"] = d.x - d.groupby(["league", "season", "phase"]).x.transform("mean")', 'd["x"] = d.x', "x not centred", "major", MT)
a("mc06", MC, "max(N0_GRID, key=lambda n0: np.nanmean([score[n0][(side, s - 2)], score[n0][(side, s - 1)]]))", "min(N0_GRID, key=lambda n0: np.nanmean([score[n0][(side, s - 2)], score[n0][(side, s - 1)]]))", "worst ballast chosen", "critical", MT)
a("mc07", MC, "np.nanmean([score[n0][(side, s - 2)], score[n0][(side, s - 1)]])", "np.nanmean([score[n0][(side, s - 1)], score[n0][(side, s)]])", "ballast chosen on the scored season", "critical", MT)
a("mc08", MC, "return out - out.groupby([D.side, D.season]).transform(\"mean\")", "return out", "attach not demeaned", "major", MT)
a("mc09", MC, "out[g.index] = f.reindex(key).fillna(0.0).values", "out[g.index] = f.reindex(key).fillna(f.mean()).values", "no-history fill = mean over all players", "minor", MT)
a("mc10", MC, '"5/4/3": {1: 5, 2: 4, 3: 3}', '"5/4/3": {1: 3, 2: 4, 3: 5}', "weights reversed (old seasons weigh most)", "critical", MT)
a("mc11", MC, "(f[c] * f.w).values * features.SIGN[side] for c in", "(f[c] * f.w).values for c in", "history sums lose bowler sign", "critical", MT)
a("mc12", MC, "T[T.n >= 60].assign(side=side", "T[T.n >= 1].assign(side=side", "marcel targets: eligibility floor removed", "major", MT)
a("mc13", MC, "return demean(D, list(COMPONENTS))", "return D", "marcel targets not demeaned", "major", MT)
a("mc14", MC, "for s in range(min(D.season) + 2, max(D.season) + 1):", "for s in range(min(D.season) + 1, max(D.season) + 1):", "choose_n0 range starts one early (NaN scores)", "minor", MT)
a("mc15", MC, "a = H.lag.map(weights).fillna(0.0)", "a = H.lag.map(weights).fillna(1.0)", "unlisted lags weigh 1", "major", MT)

# ---------------------------------------------------------------- wicketfc
WF = "wicketfc"
WT = [T + "wicketfc.py"]
a("wf01", WF, "n += np.corrcoef(x, yp)[0, 1] >= real", "n += np.corrcoef(x, yp)[0, 1] <= real", "permutation p wrong tail", "critical", WT)
a("wf02", WF, "return (n + 1) / (draws + 1)", "return n / draws", "permutation p without +1", "major", WT)
a("wf03", WF, 'groups = [g.index.values for _, g in E.groupby(["side", "season"])]', "groups = [E.index.values]", "permutation across all seasons and sides", "major", WT)
a("wf04", WF, "R[\"supported\"] = (R.r_m2 >= MARGIN) & (R.lo > 0) & (R.p_holm < 0.05)", "R[\"supported\"] = (R.r_m2 >= MARGIN) | (R.lo > 0) | (R.p_holm < 0.05)", "supported is OR", "critical", WT)
a("wf05", WF, "(R.r_m2 >= MARGIN)", "(R.r_m2 >= 0)", "margin not required", "critical", WT)
a("wf06", WF, "R.supported & (R.m2_minus_m1 >= GAIN) & (R.diff_lo > 0)", "R.supported & (R.m2_minus_m1 >= GAIN) & (R.diff_lo < 0)", "complexity rule bound sign", "major", WT)
a("wf07", WF, "(R.m2_minus_m1 >= GAIN)", "(R.m2_minus_m1 >= 0)", "gain margin not required", "major", WT)
a("wf08", WF, "lo, hi = np.percentile(b.r, [2.5, 97.5])", "lo, hi = np.percentile(b.r, [5, 95])", "correlation interval 90%", "major", WT)
a("wf09", WF, "diff = lambda t: dict(d=t.m2.corr(t.y_wk) - t.m1.corr(t.y_wk))", "diff = lambda t: dict(d=t.m1.corr(t.y_wk) - t.m2.corr(t.y_wk))", "m2 minus m1 reversed", "major", WT)
a("wf10", WF, 'R["p_holm"], _ = holm(R.p_perm.values)', 'R["p_holm"] = R.p_perm.values', "Holm not applied", "major", WT)
a("wf11", WF, "real = E[col].corr(E[target])", "real = E[col].corr(E[target]) + 0.05", "observed r shifted", "major", WT)

# ---------------------------------------------------------------- calibration
CB = "calibration"
CT = [T + "calibration.py"]
a("cb01", CB, "norm.ppf(0.5 + level / 2)", "norm.ppf(level)", "coverage uses one-sided quantile", "critical", CT)
a("cb02", CB, "np.abs(z) <= norm.ppf", "z <= norm.ppf", "coverage one-sided in z", "major", CT)
a("cb03", CB, "M[\"sd\"] = np.sqrt(M.level_var + P.noise_var(M.n.astype(float), M.a, M.gamma, M.b))", "M[\"sd\"] = np.sqrt(M.level_var)", "predictive sd omits observation noise", "critical", CT)
a("cb04", CB, "F = F.assign(season=F.k + 1)", "F = F.assign(season=F.k)", "forecast matched to the season it was fitted on (leak)", "critical", CT)
a("cb05", CB, 'M["mu"] = M["mean"] - M.groupby(["side", "season"])["mean"].transform("mean")', 'M["mu"] = M["mean"]', "mu not centred", "major", CT)
a("cb06", CB, 'M["z"] = (M.y_runs - M.mu) / M.sd', 'M["z"] = (M.y_runs - M.mu)', "z not scaled", "critical", CT)
a("cb07", CB, "past = g[g.season.isin([s - 2, s - 1])]", "past = g[g.season.isin([s - 1, s])]", "recalibration scale from the scored season", "critical", CT)
a("cb08", CB, "if len(past) >= 50:", "if len(past) >= 0:", "recalibration without minimum sample", "minor", CT)
a("cb09", CB, "float(np.sqrt((past.z ** 2).mean()))", "float((past.z ** 2).mean())", "scale factor = mean z^2, not sqrt", "major", CT)
a("cb10", CB, "return sd * (z * (2 * norm.cdf(z) - 1) + 2 * norm.pdf(z) - 1 / np.sqrt(np.pi))", "return sd * (z * (2 * norm.cdf(z) - 1) + 2 * norm.pdf(z) - 1 / np.pi)", "CRPS constant", "major", CT)
a("cb11", CB, "student.logpdf(y, df, mu, sd * np.sqrt((df - 2) / df))", "student.logpdf(y, df, mu, sd)", "t log-score scale", "minor", CT)
a("cb12", CB, 'M["level_var"] = M.level_var.fillna(M.tau ** 2 + M.q)', 'M["level_var"] = M.level_var.fillna(0.0)', "unseen player has no prior variance", "major", CT)
a("cb13", CB, 'M["mean"] = M["mean"].fillna(0.0)', 'M["mean"] = M["mean"].fillna(M["mean"].mean())', "unseen player mean fill", "minor", CT)
a("cb14", CB, "F.groupby([\"side\", \"season\"])[[\"tau\", \"q\", \"a\", \"gamma\", \"b\"]].first()", "F.groupby([\"side\", \"season\"])[[\"tau\", \"q\", \"a\", \"gamma\", \"b\"]].last()", "prior params from last row (all equal: equivalent)", "equiv", CT)

# ---------------------------------------------------------------- dependence
DP = "dependence"
DT = [T + "dependence.py"]
a("dp01", DP, "ok = group[lag:] == group[:-lag]\n    return e[lag:][ok], e[:-lag][ok], group[lag:][ok]", "ok = group[lag:] != group[:-lag]\n    return e[lag:][ok], e[:-lag][ok], group[lag:][ok]", "pairs across innings", "critical", DT)
a("dp02", DP, "return float((x * y).sum() / d) if d > 0 else 0.0", "return float((x * y).mean() / d) if d > 0 else 0.0", "rho scale", "critical", DT)
a("dp03", DP, "r - 1.96 * se), float(r + 1.96 * se)", "r - 1.0 * se), float(r + 1.0 * se)", "interval 68% not 95%", "critical", DT)
a("dp04", DP, "se = np.sqrt((contrib ** 2).sum()) / d", "se = np.sqrt((contrib ** 2).mean()) / d", "se uses mean not sum", "critical", DT)
a("dp05", DP, "np.lexsort((rng.random(len(e)), code))", "np.lexsort((rng.random(len(e)), np.zeros_like(code)))", "null shuffles across all innings", "critical", DT)
a("dp06", DP, "mu = null.mean()\n    return (np.sum(np.abs(null - mu) >= abs(real - mu)) + 1) / (draws + 1), float(real - mu)", "mu = 0.0\n    return (np.sum(np.abs(null - mu) >= abs(real - mu)) + 1) / (draws + 1), float(real - mu)", "excess over the null mean dropped", "critical", DT)
a("dp07", DP, "np.abs(null - mu) >= abs(real - mu)) + 1) / (draws + 1)", "np.abs(null - mu) <= abs(real - mu)) + 1) / (draws + 1)", "permutation p wrong tail", "critical", DT)
a("dp08", DP, "(draws + 1), float(real - mu)", "(draws + 1), float(mu - real)", "excess sign", "major", DT)
a("dp09", DP, "eff = player_effects(POOLED, context.frame(asof.AsOf(POOLED, s - 1)), s - 1)", "eff = player_effects(POOLED, context.frame(asof.AsOf(POOLED, s)), s)", "batter effect fitted on the analysed season (leak)", "critical", DT + [LM])
a("dp10", DP, "h = h[h.season.between(s - 3, s - 1)]", "h = h[h.season.between(s - 3, s)]", "pre-season boundary rate includes the season (leak)", "critical", DT)
a("dp11", DP, "d[\"e_runs\"] = d.xr - d.beff", "d[\"e_runs\"] = d.xr + d.beff", "batter effect added", "critical", DT)
a("dp12", DP, "d[\"e_runs\"] -= d.groupby(b).e_runs.transform(\"mean\")", "d[\"e_runs\"] -= 0", "no adjustment for balls faced", "critical", DT)
a("dp13", DP, "d = d[d.groupby(\"grp\").bf.transform(\"size\") >= MIN_BALLS]", "d = d[d.groupby(\"grp\").bf.transform(\"size\") >= 1]", "short innings kept", "major", DT)
a("dp14", DP, "d[out] = d[target].values - clf.fit(Z, d[target].values).predict_proba(Z)[:, 1]", "d[out] = d[target].values + clf.fit(Z, d[target].values).predict_proba(Z)[:, 1]", "classifier residual sign", "critical", DT)
a("dp15", DP, "f[\"bwk\"] = f.batter_pid.map(-hist.wk).fillna(0.0)", "f[\"bwk\"] = f.batter_pid.map(hist.wk).fillna(0.0)", "dismissal rate sign", "major", DT)
a("dp16", DP, "f = f[(f.season == s) & (f.faced == 1)].copy()", "f = f[(f.season == s)].copy()", "wides included as balls faced", "major", DT)
a("dp17", DP, "x3, y3, g3 = d.e_wkt.values[1:][ok], d.dot_c.values[:-1][ok], g[1:][ok]", "x3, y3, g3 = d.e_wkt.values[1:][ok], d.dot_c.values[1:][ok], g[1:][ok]", "H3 uses the same ball's dot, not the previous", "critical", DT)
a("dp18", DP, "d[\"dot_c\"] = d.is_dot - d.is_dot.mean()", "d[\"dot_c\"] = d.is_dot", "dot indicator not centred", "minor", DT)
a("dp19", DP, "d = d.sort_values([\"league\", \"match_id\", \"innings\", \"batter_pid\", \"over\", \"ball_idx\"], kind=\"stable\")", "d = d.sort_values([\"league\", \"match_id\", \"innings\", \"batter_pid\", \"ball_idx\", \"over\"], kind=\"stable\")", "ball order key swapped (over, ball_idx)", "critical", DT)

# ---------------------------------------------------------------- intent
IN = "intent"
IT = [T + "intent.py"]
a("in01", IN, 'P[f"intent_{x}"] = P[f"runs_residual_{x}"] - P[f"wk_{x}"]', 'P[f"intent_{x}"] = P[f"runs_residual_{x}"] + P[f"wk_{x}"]', "intent = ability", "critical", IT)
a("in02", IN, 'P[f"wk_{x}"] = P[f"full_residual_{x}"] - P[f"runs_residual_{x}"]', 'P[f"wk_{x}"] = P[f"runs_residual_{x}"] - P[f"full_residual_{x}"]', "wicket component sign", "critical", IT)
a("in03", IN, "np.cos(a) * P[f\"runs_residual_{x}\"] + np.sin(a) *", "np.sin(a) * P[f\"runs_residual_{x}\"] + np.cos(a) *", "rotation axes swapped", "major", IT)
a("in04", IN, '"ability": (g.R + g.K) / (g.wt + N0), "intent": (g.R - g.K) / (g.wt + N0)', '"ability": (g.R - g.K) / (g.wt + N0), "intent": (g.R + g.K) / (g.wt + N0)', "history ability and intent swapped", "critical", IT)
a("in05", IN, '"ability": (g.R + g.K) / (g.wt + N0)', '"ability": (g.R + g.K) / (g.wt)', "ballast dropped", "major", IT)
a("in06", IN, "if lag > 3:", "if lag > 2:", "lag 3 history dropped", "minor", IT)
a("in07", IN, 'M["past_intent"] = M.intent_lag1 * 5 + M.intent_lag2 * 4 + M.intent_lag3 * 3', 'M["past_intent"] = M.intent_lag1 * 3 + M.intent_lag2 * 4 + M.intent_lag3 * 5', "past-intent weights reversed", "major", IT)
a("in08", IN, "res = lambda c: t[c] - np.polyval(np.polyfit(t.past_intent, t[c], 1), t.past_intent)", "res = lambda c: t[c]", "partial correlation not partialled", "critical", IT)
a("in09", IN, "reduction=(abs(raw) - abs(part)) / abs(raw)", "reduction=(abs(part) - abs(raw)) / abs(raw)", "reduction sign", "critical", IT)
a("in10", IN, "Q = repeat_fair.centre(P, [name])", "Q = P", "reliability not centred", "major", IT)
a("in11", IN, 'P[f"ability_{x}"] = P[f"full_residual_{x}"]', 'P[f"ability_{x}"] = P[f"runs_residual_{x}"]', "ability is runs only", "major", IT)
a("in12", IN, "fill_value=0.0)\n    W.columns", "fill_value=1.0)\n    W.columns", "missing history filled with 1", "major", IT)

# ---------------------------------------------------------------- dismissal
DS = "dismissal"
DST = [T + "dismissal.py"]
a("ds01", DS, "var = (((O - m * E) ** 2 - m * E).sum()) / (E ** 2).sum()", "var = (((O - m * E) ** 2).sum()) / (E ** 2).sum()", "CV estimator: Poisson noise not subtracted", "critical", DST)
a("ds02", DS, "(E ** 2).sum()\n    return float(np.sqrt(max(var, 0.0)) / m)", "E.sum()\n    return float(np.sqrt(max(var, 0.0)) / m)", "CV estimator: E^2 weights lost", "critical", DST)
a("ds03", DS, "np.sqrt(max(var, 0.0)) / m)", "np.sqrt(abs(var)) / m)", "negative variance made positive", "major", DST)
a("ds04", DS, "np.sqrt(max(var, 0.0)) / m)", "np.sqrt(max(var, 0.0)))", "CV not divided by the mean", "critical", DST)
a("ds05", DS, 'CONTROL, SHARED, CNB = ("bowled", "lbw"), ("caught",), "caught and bowled"', 'CONTROL, SHARED, CNB = ("bowled",), ("caught",), "caught and bowled"', "lbw not controllable", "major", DST)
a("ds06", DS, 'CONTROL, SHARED, CNB = ("bowled", "lbw"), ("caught",), "caught and bowled"', 'CONTROL, SHARED, CNB = ("bowled", "lbw"), ("caught", "stumped"), "caught and bowled"', "stumped shared", "major", DST)
a("ds07", DS, 'ok = (d.W == 1) if who == "bowler" else (d.out_pid == d.batter_pid)', 'ok = (d.W >= 0) if who == "bowler" else (d.out_pid == d.batter_pid)', "non-wicket rows classified", "minor", DST)
a("ds08", DS, 'stratum=d.league.astype(str) + "_" + d.season.astype(str)', 'stratum=d.league.astype(str)', "expected counts from league rates, not league x season", "critical", DST)
a("ds09", DS, "g[\"Ec\"], g[\"Es\"] = g.n * g.rc, g.n * g.rs", "g[\"Ec\"], g[\"Es\"] = g.n * g.rs, g.n * g.rc", "expected counts swapped", "critical", DST)
a("ds10", DS, "return t[t.n >= min_balls]", "return t[t.n > 10 * min_balls]", "career threshold", "major", DST)
a("ds11", DS, "h = g[g.season.between(s - 3, s - 1)]", "h = g[g.season.between(s - 3, s)]", "H2 predictor includes the target season (leak)", "critical", DST)
a("ds12", DS, 'row["y"] -= row.y.mean()', 'row["y"] -= 0', "H2 target not demeaned", "major", DST)
a("ds13", DS, "mu * (1 - mu)", "mu", "shrink noise variance wrong", "major", DST)
a("ds14", DS, "h = h[h.n >= min_prior]", "h = h[h.n >= 10 * min_prior + 600]", "prior threshold", "minor", DST)
a("ds15", DS, 'ctrl=((d.W == 1) & d.out_kind.isin(CONTROL)).astype(int)', 'ctrl=((d.W == 1) & d.out_kind.isin(SHARED)).astype(int)', "controllable predictor uses caught", "critical", DST)
a("ds16", DS, "idx = np.lexsort((rng.random(len(stratum)), stratum))", "idx = np.lexsort((rng.random(len(stratum)), np.zeros(len(stratum))))", "label shuffle across strata", "critical", DST)
a("ds17", DS, "oc = np.bincount(pid[keep & new], minlength=len(tab))\n        os_ = np.bincount(pid[keep & ~new], minlength=len(tab))", "oc = np.bincount(pid[keep & ~new], minlength=len(tab))\n        os_ = np.bincount(pid[keep & new], minlength=len(tab))", "permutation null labels swapped (sign of null)", "major", DST)
a("ds18", DS, "return dict(cv_c=c, cv_s=s, diff=c - s)", "return dict(cv_c=c, cv_s=s, diff=s - c)", "H1 difference sign", "critical", DST)
a("ds19", DS, "return dict(ra=ra, rb=rb, diff=ra - rb)", "return dict(ra=ra, rb=rb, diff=rb - ra)", "H2 difference sign", "critical", DST)
a("ds20", DS, "bd = bootstrap_two_way(panel, _h2_stat, draws=draws)", "bd = bootstrap(panel, _h2_stat, draws=draws, player=\"pid\")", "H2 uses a player-only bootstrap", "major", DST)
a("ds21", DS, "k = 1 / cv ** 2", "k = 1 / cv", "size simulation gamma shape", "major", DST)
a("ds22", DS, "hits += bool(est[\"diff\"] >= H1_MARGIN and lo > 0)", "hits += bool(est[\"diff\"] >= H1_MARGIN or lo > 0)", "size simulation rule OR", "major", DST)
a("ds23", DS, "if len(t) < 20:", "if len(t) < 2000:", "seasons with <20 rows dropped", "minor", DST)
a("ds24", DS, 'unit, expo = ("bowler_pid", "legal") if who == "bowler" else ("batter_pid", "faced")', 'unit, expo = ("bowler_pid", "legal") if who == "bowler" else ("batter_pid", "legal")', "batter exposure = legal not faced", "minor", DST)

# ---------------------------------------------------------------- toss
TS = "toss"
TT = [T + "toss.py"]
a("ts01", TS, "ll = -np.logaddexp(0, -s * (eta[:, None] + sigma * _Z[None, :]))", "ll = -np.logaddexp(0, s * (eta[:, None] + sigma * _Z[None, :]))", "quadrature logit sign", "critical", TT)
a("ts02", TS, "_LW = np.log(_GW / np.sqrt(np.pi))", "_LW = np.log(_GW)", "quadrature weights not normalised", "critical", TT)
a("ts03", TS, "_Z = np.sqrt(2.0) * _GX", "_Z = _GX", "quadrature nodes not scaled", "critical", TT)
a("ts04", TS, "\nQUAD_NODES = 24\n", "\nQUAD_NODES = 2\n", "2 quadrature nodes", "major", TT)
a("ts05", TS, "stat = max(0.0, 2 * (ll - ll0))\n    return 1.0 if stat <= 1e-12 else float(0.5 * sps.chi2.sf(stat, 1))", "stat = max(0.0, 2 * (ll - ll0))\n    return 1.0 if stat <= 1e-12 else float(sps.chi2.sf(stat, 1))", "LRT boundary half dropped", "major", TT)
a("ts06", TS, "stat = max(0.0, 2 * (ll - ll0))", "stat = max(0.0, (ll - ll0))", "LRT statistic not doubled", "major", TT)
a("ts07", TS, "if ll < ll0:", "if ll > ll0:", "boundary fallback reversed", "major", TT)
a("ts08", TS, "return np.maximum(p, 1 - p) - np.where(field == 1, p, 1 - p)", "return np.maximum(p, 1 - p) - np.where(field == 1, 1 - p, p)", "gain: field/bat swapped", "critical", TT)
a("ts09", TS, "tr = df[~te]", "tr = df", "LOSO trains on the held-out season (leak)", "critical", TT)
a("ts10", TS, "av[j] = post[i] @ u", "av[j] = post[i] @ -u", "venue advantage sign", "critical", TT)
a("ts11", TS, "pv[j] = post[i] @ expit(eta[j] + u)", "pv[j] = expit(eta[j])", "posterior-predictive ignores venue", "critical", TT)
a("ts12", TS, 'm["chase_win"] = (m.bat2 == m.winner_c).astype(float)', 'm["chase_win"] = (m.bat2 != m.winner_c).astype(float)', "chase_win inverted", "critical", TT)
a("ts13", TS, 'm["field"] = (m.toss_decision == "field").astype(float)', 'm["field"] = (m.toss_decision == "bat").astype(float)', "field inverted", "critical", TT)
a("ts14", TS, "n = d.groupby(\"venue_c\")[\"chase_win\"].transform(\"size\")\n    return d[n >= min_n]", "n = d.groupby(\"venue_c\")[\"chase_win\"].transform(\"size\")\n    return d[n > min_n]", "restrict boundary", "minor", TT)
a("ts15", TS, "h1 = bool(rej[0] and r[\"sigma\"] >= SIGMA_MIN)", "h1 = bool(rej[0] or r[\"sigma\"] >= SIGMA_MIN)", "H1 OR", "critical", TT)
a("ts16", TS, "h2 = bool(rej[1] and r[\"slope\"] > 0 and r[\"slope_lo\"] > 0)", "h2 = bool(rej[1] and r[\"slope\"] > 0)", "H2 lower bound not required", "critical", TT)
a("ts17", TS, "h3 = bool(rej[2] and r[\"gain\"] >= MARGIN and r[\"gain_lo\"] > 0)", "h3 = bool(rej[2] and r[\"gain_lo\"] > 0)", "H3 margin not required", "major", TT)
a("ts18", TS, "if h1 and h2:", "if h1 or h2:", "verdict success needs one", "critical", TT)
a("ts19", TS, 'out["negctrl"] = (g["toss_win"].to_numpy()[f].mean() + g["toss_win"].to_numpy()[~f].mean()) / 2 - 0.5', 'out["negctrl"] = (g["toss_win"].to_numpy()[f].mean() + g["toss_win"].to_numpy()[~f].mean()) / 2', "negative control not centred", "major", TT)
a("ts20", TS, 's["gain_always"] = np.maximum(pp, 1 - pp) - pp', 's["gain_always"] = np.maximum(pp, 1 - pp) - 1 + pp', "always-field baseline", "minor", TT)
a("ts21", TS, 'ps = [r["lrt_p"], r["slope_p"], r["gain_p"]]', 'ps = [r["lrt_p"], r["slope_p"], r["gain_p"]][::-1]', "Holm p-values mis-assigned to hypotheses", "critical", TT)
a("ts22", TS, "ok = te & df[\"league\"].isin(info[\"leagues\"]).to_numpy()", "ok = te", "league with no other season not dropped", "minor", TT)
a("ts23", TS, 'x = x[~np.isnan(x)]\n    return float(np.quantile(x, 0.025)), float(np.quantile(x, 0.975))', 'x = x[~np.isnan(x)]\n    return float(np.quantile(x, 0.05)), float(np.quantile(x, 0.95))', "toss interval 90%", "critical", TT)
a("ts24", TS, 'drop_duplicates(["league", "match_id"])[["league", "match_id", "bat_team"]]', 'drop_duplicates(["league", "match_id"], keep="last")[["league", "match_id", "bat_team"]]', "(equivalent: bat_team const within innings 2)", "equiv", TT)
a("ts25", TS, 's["an"] = pd.Series(s["a"]).groupby(s["league"]).shift(-1)', 's["an"] = pd.Series(s["a"]).groupby(s["league"]).shift(1)', "placebo uses the previous match", "minor", TT)

# ---------------------------------------------------------------- asof / tune / varlog / descriptives
AO = "asof"
a("ao01", AO, "self.df = d[(d.season <= k) & d.fit_ok]", "self.df = d[(d.season <= k + 1) & d.fit_ok]", "AsOf includes the next season", "critical", [LF])
a("ao02", AO, "self.df = d[(d.season <= k) & d.fit_ok]", "self.df = d[(d.season <= k)]", "AsOf keeps matches that are not fit_ok", "critical", [LF, T + "models.py"])
a("ao03", AO, "assert self.df.empty or self.df.date.max() < self.cutoff", "assert self.df.empty or self.df.date.max() <= self.cutoff + pd.Timedelta(days=4000)", "AsOf guard loosened", "major", [LF])
a("ao04", AO, "return ingest.cutoffs(m)[season] if multi_league else start", "return start", "pooled window uses first match, not auction day", "critical", [LF])
TN = "tune"
a("tn01", TN, "train, test = d[d.season < s], d[d.season == s]\n        e = fit_effects(train, train[target]", "train, test = d[d.season <= s], d[d.season == s]\n        e = fit_effects(train, train[target]", "tuning fold trained on the scored season", "critical", [T + "leakage.py -k tuning", T + "guards.py"])
a("tn02", TN, "FOLDS = (2010, 2011, 2012)", "FOLDS = (2010, 2011, 2012, 2013)", "tuning folds extend beyond burn-in", "critical", [T + "leakage.py -k tuning", T + "guards.py"])
a("tn03", TN, "- test.bowler_pid.map(e.bowl_eff).fillna(0).values)", "+ test.bowler_pid.map(e.bowl_eff).fillna(0).values)", "tuning prediction bowler sign", "major", [T + "leakage.py -k tuning", T + "guards.py", T + "models.py"])
VL = "varlog"

# ---------------------------------------------------------------- extra leak mutants
a("lk01", "context", "r = predict(asof.spec, fit(asof.spec, asof.df), asof.df)",
  "r = predict(asof.spec, fit(asof.spec, (lambda t: t[t.fit_ok])(__import__('t20skill.asof', fromlist=['deliveries']).deliveries(asof.spec.multi_league))), asof.df)",
  "LEAK: context model fitted on all seasons", "critical", [T + "context.py", LF, T + "guards.py", LM, EXT[0]])
a("lk02", "forecast", 'X["runs_ipl"] = fi.runs.reindex(T.index).fillna(fi.runs.mean())', 'X["runs_ipl"] = fi.runs.reindex(T.index).fillna(fi.runs.reindex(T.index).mean())',
  "LEAK: fill by the mean of the selected (target-season) players", "major", FEA)
a("lk03", "forecast", 'X["runs_ipl"] = fi.runs.reindex(T.index).fillna(fi.runs.mean())', 'X["runs_ipl"] = fi.runs.reindex(T.index).fillna(fi.runs.mean()) + 0.1 * T.y_runs',
  "LEAK: target season outcome inside a predictor", "critical", FEA)

NEW = "tests/test_mut_core.py tests/test_mut_leak.py tests/test_mut_analysis.py tests/test_ingest.py tests/test_stats.py tests/test_guards.py"
M = [(i, f, o, n, no, sv, [NEW]) for (i, f, o, n, no, sv, st) in M]
