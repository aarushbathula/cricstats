"""Does the advantage of batting second differ by venue, and do toss winners' decisions follow it?

Model (scipy only): chase_win ~ league fixed effects + venue random intercept N(0, sigma_v^2); the marginal likelihood
integrates the intercept by Gauss-Hermite quadrature (QUAD_NODES = 24 nodes) and is maximised with L-BFGS-B (sigma_v >= 0).

Definitions chosen where the plan leaves room (all fixed before any result was seen):
- Sample: fit_ok and result missing (decisive: excludes ties and no-results), toss present, and a second innings exists.
  chase_win = 1 if the team that batted second (innings 2 bat_team) won (winner_c, same team canonicalisation as toss_winner).
- "Venues with >= 15 matches": counted in the sample being analysed (per league for league-specific runs, within the half for
  half-samples). The matches kept for H1, H2 and H3 are exactly the matches at those venues; the minimum is varied 10/15/20 and 1.
- H1: sigma_v hat >= 0.20 AND boundary-corrected LRT (0.5 chi2_0 + 0.5 chi2_1) p < 0.05, against the league-only logit.
- Leave-one-season-out advantage: for season s, refit the model on all other seasons (season = calendar-year label of the
  competition, all leagues together); a_v is the posterior mean of the venue intercept (0 for a venue unseen in other seasons) and
  p is the posterior-predictive chase-win probability (league effect + venue). A match whose league has no other season
  (cannot be estimated) is dropped from H2/H3 and counted in the note.
- H2: logistic regression chose_field ~ league fixed effects + a_v; slope = coefficient on a_v. Two-way bootstrap =
  stats.bootstrap_two_way resampling venues and seasons (2000 draws, seed 0). p = stats.p_two_sided of the slope draws.
- H3: gain = max(p, 1-p) - (p if the toss winner fielded else 1-p); estimate = mean over matches. By construction gain >= 0, so
  the interval excluding 0 is nearly automatic; the real test is the 0.01 margin. Hold = mean >= 0.01 AND lower bound > 0.
  Holm p-value = two-sided bootstrap p of the mean gain against 0; p against the 0.01 margin is logged as secondary.
- Holm over (H1 LRT p, H2 bootstrap p, H3 bootstrap p). Hold of H1/H2/H3 = Holm-rejected AND the stated margin/sign condition.
  Success: H1 and H2 hold. Failure wording as in the plan.
- Halves: seasons are split at the first season where the cumulative match share reaches 50%; each half is analysed on its own
  (leave-one-season-out within the half).
- Season-fixed-effects variant: season dummies in the venue model and in the H2 regression; H3 is not computed there.
- Controls: venue labels shuffled within league (200 permutations); placebo = advantage of the next match (same league, time
  order by date then match_id) in place of the match's own; negative-control outcome = mean of the toss winner's win rate among
  fielders and among batters, minus 0.5 (the adjustment for the decision), two-way bootstrap.
- Baselines for H3 (secondary): always-field and coin-flip gains relative to the venue-optimal choice, and the gain from
  following the league-only chase edge.
"""

import numpy as np
import pandas as pd
from scipy import optimize, stats as sps
from scipy.special import expit, logsumexp

from . import varlog
from .config import DERIVED, DRAWS, RESULTS, SEED
from .ingest import TEAM
from .stats import bootstrap_two_way, holm, p_two_sided

ANALYSIS = "toss"
QUAD_NODES = 24
_GX, _GW = np.polynomial.hermite.hermgauss(QUAD_NODES)
_LW = np.log(_GW / np.sqrt(np.pi))
_Z = np.sqrt(2.0) * _GX  # standard-normal nodes
SIGMA_MIN = 0.20
MARGIN = 0.01


# ---------------------------------------------------------------- models
def fit_logit(X, y, iters=50):
    """Plain logistic regression by Newton; returns (beta, loglik). Tiny ridge for stability."""
    b = np.zeros(X.shape[1])
    for _ in range(iters):
        p = expit(X @ b)
        W = np.maximum(p * (1 - p), 1e-9)
        H = X.T @ (X * W[:, None]) + 1e-8 * np.eye(X.shape[1])
        step = np.linalg.solve(H, X.T @ (y - p))
        b = b + step
        if np.abs(step).max() < 1e-9:
            break
    eta = X @ b
    return b, float(np.sum(-np.logaddexp(0, -(2 * y - 1) * eta)))


def _node_ll(eta, y, vidx, nv, sigma):
    """(venues x nodes) log of prod_i p(y_i | eta_i + sigma z_k); rows of eta must be sorted by venue index."""
    s = (2 * y - 1)[:, None]
    ll = -np.logaddexp(0, -s * (eta[:, None] + sigma * _Z[None, :]))
    starts = np.r_[0, np.flatnonzero(np.diff(vidx)) + 1]
    return np.add.reduceat(ll, starts, axis=0)


def marginal_ll(beta, sigma, X, y, vidx, nv):
    """Marginal log-likelihood of the random-intercept logit; vidx must be sorted and consecutive (0..nv-1)."""
    V = _node_ll(X @ beta, y, vidx, nv, sigma)
    return float(logsumexp(V + _LW[None, :], axis=1).sum())


def fit_re(X, y, vidx, nv):
    """Maximum marginal likelihood. Returns dict(beta, sigma, ll, ll0, beta0). vidx sorted/consecutive."""
    b0, ll0 = fit_logit(X, y)
    k = X.shape[1]
    f = lambda th: -marginal_ll(th[:k], th[k], X, y, vidx, nv)
    best = None
    for s0 in (0.3, 0.05):
        r = optimize.minimize(f, np.r_[b0, s0], method="L-BFGS-B", bounds=[(None, None)] * k + [(0.0, 3.0)])
        if best is None or r.fun < best.fun:
            best = r
    beta, sigma, ll = best.x[:k], float(best.x[k]), -best.fun
    if ll < ll0:  # sigma = 0 boundary beats the optimiser's answer
        beta, sigma, ll = b0, 0.0, ll0
    return dict(beta=beta, sigma=sigma, ll=ll, ll0=ll0, beta0=b0)


def lrt_p(ll, ll0):
    """Boundary-corrected LRT: 0.5 chi2_0 + 0.5 chi2_1."""
    stat = max(0.0, 2 * (ll - ll0))
    return 1.0 if stat <= 1e-12 else float(0.5 * sps.chi2.sf(stat, 1))


def posterior(fit, X, y, vidx, nv):
    """Per-venue posterior weights over the quadrature nodes (venues x nodes)."""
    V = _node_ll(X @ fit["beta"], y, vidx, nv, fit["sigma"]) + _LW[None, :]
    return np.exp(V - logsumexp(V, axis=1, keepdims=True))


# ---------------------------------------------------------------- design, sample
def design(df, leagues, seasons=()):
    cols = [(df["league"].to_numpy() == l).astype(float) for l in leagues]
    cols += [(df["season"].to_numpy() == s).astype(float) for s in seasons]
    return np.column_stack(cols)


def _prepare(df, season_fe, ref_df=None):
    """Column set from ref_df (training rows): leagues present, and (season FE) all but the first present season."""
    ref = df if ref_df is None else ref_df
    leagues = sorted(ref["league"].unique())
    seasons = sorted(ref["season"].unique())[1:] if season_fe else []
    return leagues, seasons


def fit_frame(df, season_fe=False):
    """Fit the venue model to a frame (columns league, season, venue_c, chase_win). Sorts by venue; returns (fit, order info)."""
    d = df.sort_values("venue_c", kind="stable")
    vi, vn = pd.factorize(d["venue_c"])
    leagues, seasons = _prepare(d, season_fe)
    X = design(d, leagues, seasons)
    y = d["chase_win"].to_numpy(float)
    return fit_re(X, y, vi, len(vn)), dict(d=d, X=X, y=y, vi=vi, vn=vn, leagues=leagues, seasons=seasons)


def loso(df, season_fe=False):
    """Leave-one-season-out venue advantage a, chase-win probability p, and the league-only probability p0 for every row.
    Row i of season s uses a model fitted without ANY match of season s. NaN where the league has no other season."""
    df = df.reset_index(drop=True)
    a, p, p0 = (np.full(len(df), np.nan) for _ in range(3))
    for s in sorted(df["season"].unique()):
        te = (df["season"] == s).to_numpy()
        tr = df[~te]
        if len(tr) == 0:
            continue
        fit, info = fit_frame(tr, season_fe)
        ok = te & df["league"].isin(info["leagues"]).to_numpy()
        if not ok.any():
            continue
        te_df = df[ok]
        Xt = design(te_df, info["leagues"], info["seasons"])
        eta = Xt @ fit["beta"]
        post = posterior(fit, info["X"], info["y"], info["vi"], len(info["vn"]))
        u = fit["sigma"] * _Z  # node values of the intercept
        vmap = {v: i for i, v in enumerate(info["vn"])}
        av, pv = np.zeros(len(te_df)), expit(eta).copy()
        for j, v in enumerate(te_df["venue_c"].to_numpy()):
            i = vmap.get(v)
            if i is not None:
                av[j] = post[i] @ u
                pv[j] = post[i] @ expit(eta[j] + u)
        a[ok], p[ok] = av, pv
        p0[ok] = expit(Xt @ fit["beta0"])
    return a, p, p0


def gain(p, field):
    return np.maximum(p, 1 - p) - np.where(field == 1, p, 1 - p)


def load_sample():
    m = pd.read_parquet(DERIVED / "matches_all.parquet")
    b = pd.read_parquet(DERIVED / "all_leagues.parquet", columns=["match_id", "league", "innings", "bat_team"])
    second = (
        b[b.innings == 2]
        .drop_duplicates(["league", "match_id"])[["league", "match_id", "bat_team"]]
        .rename(columns={"bat_team": "bat2"})
    )
    m = m.merge(second, on=["league", "match_id"], how="left")
    m = m[
        m.fit_ok
        & m.result.isna()
        & m.toss_winner.notna()
        & m.toss_decision.notna()
        & m.bat2.notna()
        & m.winner_c.notna()
    ].copy()
    m["toss_c"] = m.toss_winner.map(lambda x: TEAM.get(x, x))
    m["chase_win"] = (m.bat2 == m.winner_c).astype(float)
    m["field"] = (m.toss_decision == "field").astype(float)
    m["toss_win"] = (m.toss_c == m.winner_c).astype(float)
    return m.sort_values(["league", "date", "match_id"]).reset_index(drop=True)


def restrict(d, min_n):
    n = d.groupby("venue_c")["chase_win"].transform("size")
    return d[n >= min_n].reset_index(drop=True)


# ---------------------------------------------------------------- one analysis
def _drop_zero(X):
    return X[:, X.sum(0) > 0]


def _stat(g, lcols, with_placebo):
    X = g[lcols].to_numpy()
    X = X[:, X.sum(0) > 0]
    out = {}
    try:
        b, _ = fit_logit(np.column_stack([X, g["a"].to_numpy()]), g["field"].to_numpy())
        out["slope"] = b[-1]
        if with_placebo:
            k = g["an"].notna().to_numpy()
            Xk = X[k]
            Xk = Xk[:, Xk.sum(0) > 0]
            b2, _ = fit_logit(np.column_stack([Xk, g["an"].to_numpy()[k]]), g["field"].to_numpy()[k])
            out["placebo"] = b2[-1]
    except np.linalg.LinAlgError:
        out["slope"] = np.nan
    if "gain" in g:
        for k in ("gain", "gain_league", "gain_always", "gain_coin"):
            out[k] = g[k].mean()
    f = g["field"].to_numpy() == 1
    out["negctrl"] = (
        (g["toss_win"].to_numpy()[f].mean() + g["toss_win"].to_numpy()[~f].mean()) / 2 - 0.5
        if f.any() and (~f).any()
        else np.nan
    )
    return out


def _ci(x):
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    return float(np.quantile(x, 0.025)), float(np.quantile(x, 0.975))


def analyse(d, min_n, season_fe=False, boot=True, placebo=False, draws=DRAWS):
    """H1, H2, H3 (+ baselines, placebo, negative control) on sample d. Returns a flat dict."""
    s = restrict(d, min_n)
    r = dict(n=len(s), venues=s["venue_c"].nunique(), seasons=s["season"].nunique(), leagues=s["league"].nunique())
    if len(s) < 50 or r["venues"] < 5 or r["seasons"] < 2:
        r["status"] = "infeasible"
        return r
    fit, info = fit_frame(s, season_fe)
    r.update(sigma=fit["sigma"], lrt_p=lrt_p(fit["ll"], fit["ll0"]), ll=fit["ll"], ll0=fit["ll0"])
    a, p, p0 = loso(s, season_fe)
    s = s.assign(a=a, p=p, p0=p0)
    r["dropped_no_other_season"] = int(np.isnan(a).sum())
    s = s[~np.isnan(a)].reset_index(drop=True)
    leagues = sorted(s["league"].unique())
    for l in leagues:
        s["L_" + l] = (s["league"] == l).astype(float)
    lcols = ["L_" + l for l in leagues]
    if season_fe:
        for y in sorted(s["season"].unique())[1:]:
            s[f"S_{y}"] = (s["season"] == y).astype(float)
        lcols += [c for c in s.columns if c.startswith("S_")]
    if not season_fe:
        f = s["field"].to_numpy()
        pp = s["p"].to_numpy()
        s["gain"] = gain(pp, f)
        s["gain_league"] = gain(s["p0"].to_numpy(), f)
        s["gain_always"] = np.maximum(pp, 1 - pp) - pp
        s["gain_coin"] = np.maximum(pp, 1 - pp) - 0.5
    s["an"] = pd.Series(s["a"]).groupby(s["league"]).shift(-1)
    r["frame"] = s
    st = _stat(s, lcols, placebo)
    r.update({k: v for k, v in st.items()})
    if boot:
        bd = bootstrap_two_way(
            s, lambda g: _stat(g, lcols, placebo), draws=draws, seed=SEED, player="venue_c", season="season"
        )
        r["boot"] = bd
        for k in st:
            r[k + "_lo"], r[k + "_hi"] = _ci(bd[k])
        r["slope_p"] = p_two_sided(bd["slope"].dropna())
        if "gain" in bd:
            r["gain_p"] = p_two_sided(bd["gain"].dropna())
            r["gain_p_margin"] = p_two_sided(bd["gain"].dropna(), MARGIN)
        if placebo:
            r["placebo_p"] = p_two_sided(bd["placebo"].dropna())
        r["negctrl_p"] = p_two_sided(bd["negctrl"].dropna())
    r["status"] = "ok"
    return r


def verdict(r):
    """Holm over the three primaries and the plan's verdict. Returns dict."""
    ps = [r["lrt_p"], r["slope_p"], r["gain_p"]]
    adj, rej = holm(ps)
    h1 = bool(rej[0] and r["sigma"] >= SIGMA_MIN)
    h2 = bool(rej[1] and r["slope"] > 0 and r["slope_lo"] > 0)
    h3 = bool(rej[2] and r["gain"] >= MARGIN and r["gain_lo"] > 0)
    if h1 and h2:
        v = "success: venues differ and choices follow them"
    elif not h1:
        v = "failure: no detectable venue effect"
    else:
        v = "failure: venues differ but choices do not follow them (or follow unobserved cues)"
    return dict(holm_p=[float(x) for x in adj], h1=h1, h2=h2, h3=h3, verdict=v)


# ---------------------------------------------------------------- controls
def permuted_null(d, min_n, reps=200, seed=SEED):
    """Shuffle venue labels within league; refit. Returns arrays of sigma and LRT p."""
    s = restrict(d, min_n)
    rng = np.random.default_rng(seed)
    sig, pv = [], []
    for _ in range(reps):
        t = s.copy()
        t["venue_c"] = s.groupby("league")["venue_c"].transform(lambda x: rng.permutation(x.to_numpy()))
        fit, _ = fit_frame(t)
        sig.append(fit["sigma"])
        pv.append(lrt_p(fit["ll"], fit["ll0"]))
    return np.array(sig), np.array(pv)


# ---------------------------------------------------------------- main
def _row(vid, desc, r, role):
    keep = [
        "n",
        "venues",
        "seasons",
        "leagues",
        "sigma",
        "lrt_p",
        "slope",
        "slope_lo",
        "slope_hi",
        "slope_p",
        "gain",
        "gain_lo",
        "gain_hi",
        "gain_p",
        "gain_p_margin",
        "gain_league",
        "gain_always",
        "gain_coin",
        "placebo",
        "placebo_lo",
        "placebo_hi",
        "placebo_p",
        "negctrl",
        "negctrl_lo",
        "negctrl_hi",
        "negctrl_p",
        "dropped_no_other_season",
        "status",
    ]
    return dict(variant=vid, description=desc, role=role, **{k: r.get(k, np.nan) for k in keep})


def _log(rows, vid, desc, r, role, status="secondary"):
    rows.append(_row(vid, desc, r, role))
    if r.get("status") != "ok":
        varlog.log(
            ANALYSIS,
            vid,
            desc,
            status="failed",
            note="infeasible: n=%s venues=%s seasons=%s" % (r.get("n"), r.get("venues"), r.get("seasons")),
        )
        return
    note = (
        f"n={r['n']} venues={r['venues']} sigma={r['sigma']:.3f} lrt_p={r['lrt_p']:.4g} H2 slope={r['slope']:.3f} "
        f"[{r['slope_lo']:.3f},{r['slope_hi']:.3f}] p={r['slope_p']:.4g}"
    )
    if "gain" in r and not np.isnan(r.get("gain", np.nan)):
        note += f" H3 gain={r['gain']:.4f} [{r['gain_lo']:.4f},{r['gain_hi']:.4f}]"
    varlog.log(ANALYSIS, vid, desc, r["slope"], r["slope_lo"], r["slope_hi"], status, note)


def main():
    varlog.reset(ANALYSIS)
    RESULTS.mkdir(parents=True, exist_ok=True)
    d = load_sample()
    rows = []
    print(
        f"sample: {len(d)} decisive matches, {d.venue_c.nunique()} venues; chase win rate {d.chase_win.mean():.3f}; field rate {d.field.mean():.3f}"
    )

    # primary
    P = analyse(d, 15, placebo=True)
    V = verdict(P)
    _log(
        rows,
        "primary",
        "min 15 matches/venue, league FE, LOSO empirical-Bayes advantage (H2 slope in estimate column)",
        P,
        "primary",
        "primary",
    )
    varlog.log(
        ANALYSIS,
        "H1",
        "venue SD sigma_v (logit), boundary LRT",
        P["sigma"],
        None,
        None,
        "primary",
        f"lrt_p={P['lrt_p']:.4g} holm_p={V['holm_p'][0]:.4g} hold={V['h1']}",
    )
    varlog.log(
        ANALYSIS,
        "H2",
        "slope of chose_field on LOSO venue advantage",
        P["slope"],
        P["slope_lo"],
        P["slope_hi"],
        "primary",
        f"p={P['slope_p']:.4g} holm_p={V['holm_p'][1]:.4g} hold={V['h2']}",
    )
    varlog.log(
        ANALYSIS,
        "H3",
        "mean win-probability gain from following the venue advantage",
        P["gain"],
        P["gain_lo"],
        P["gain_hi"],
        "primary",
        f"p={P['gain_p']:.4g} holm_p={V['holm_p'][2]:.4g} p_vs_margin={P['gain_p_margin']:.4g} hold={V['h3']}",
    )
    for k, desc in [
        ("gain_league", "H3 baseline: follow league-only chase edge"),
        ("gain_always", "H3 baseline: always field, gain vs venue-optimal"),
        ("gain_coin", "H3 baseline: coin-flip, gain vs venue-optimal"),
    ]:
        varlog.log(ANALYSIS, k, desc, P[k], status="secondary")

    # controls
    varlog.log(
        ANALYSIS,
        "placebo",
        "slope of chose_field on the NEXT match's LOSO venue advantage",
        P["placebo"],
        P["placebo_lo"],
        P["placebo_hi"],
        "control",
        f"p={P['placebo_p']:.4g}",
    )
    varlog.log(
        ANALYSIS,
        "negctrl",
        "toss winner's win rate (mean of fielders' and batters' rates) minus 0.5",
        P["negctrl"],
        P["negctrl_lo"],
        P["negctrl_hi"],
        "control",
        f"p={P['negctrl_p']:.4g}",
    )
    sig, pv = permuted_null(d, 15)
    perm_p = float((1 + (sig >= P["sigma"]).sum()) / (1 + len(sig)))
    varlog.log(
        ANALYSIS,
        "perm_venue",
        "venue labels shuffled within league, 200 reps: null sigma_v (mean)",
        float(sig.mean()),
        float(np.quantile(sig, 0.025)),
        float(np.quantile(sig, 0.975)),
        "control",
        f"null LRT rejection rate at 5% = {(pv < 0.05).mean():.3f}; share null sigma>=0.20 = {(sig >= SIGMA_MIN).mean():.3f}; perm p of observed sigma = {perm_p:.4f}",
    )
    ctl = dict(
        perm_sigma_mean=sig.mean(),
        perm_sigma_q95=np.quantile(sig, 0.95),
        perm_lrt_reject=(pv < 0.05).mean(),
        perm_p=perm_p,
    )

    # variants
    for n in (10, 20, 1):
        _log(rows, f"min{n}", f"minimum {n} matches per venue", analyse(d, n), "variant")
    for l in sorted(d.league.unique()):
        _log(rows, f"league_{l}", f"{l} only, min 15", analyse(d[d.league == l], 15), "variant")
    _log(rows, "no_ipl", "excluding the IPL, min 15", analyse(d[d.league != "ipl"], 15), "variant")
    cum = d.groupby("season").size().cumsum() / len(d)
    cut = int(cum[cum >= 0.5].index[0])
    _log(rows, "first_half", f"seasons <= {cut}, min 15", analyse(d[d.season <= cut], 15), "variant")
    _log(rows, "second_half", f"seasons > {cut}, min 15", analyse(d[d.season > cut], 15), "variant")
    _log(
        rows,
        "season_fe",
        "season fixed effects added (H3 not computed), min 15",
        analyse(d, 15, season_fe=True),
        "variant",
    )

    out = pd.DataFrame(rows)
    out.to_csv(RESULTS / "toss_venue.csv", index=False)
    pd.set_option("display.width", 250, "display.max_columns", 40)
    print(
        out[
            [
                "variant",
                "n",
                "venues",
                "sigma",
                "lrt_p",
                "slope",
                "slope_lo",
                "slope_hi",
                "slope_p",
                "gain",
                "gain_lo",
                "gain_hi",
                "status",
            ]
        ]
        .round(4)
        .to_string()
    )
    print("verdict:", V)
    print(
        "controls:",
        {
            k: round(float(P[k]), 4)
            for k in (
                "placebo",
                "placebo_lo",
                "placebo_hi",
                "placebo_p",
                "negctrl",
                "negctrl_lo",
                "negctrl_hi",
                "negctrl_p",
            )
        },
        ctl,
    )
    print("baselines:", {k: round(float(P[k]), 4) for k in ("gain", "gain_league", "gain_always", "gain_coin")})
    print("dropped (no other season):", P["dropped_no_other_season"])
