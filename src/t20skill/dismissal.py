"""Dismissal types (the DIPS analogue). Do bowled+lbw carry more bowler-specific skill than caught dismissals?

Definitions chosen where the plan leaves room (all literal readings; alternatives are logged as variants):
- Controllable = bowled + lbw. Shared = caught (NOT caught and bowled). Excluded from both: run out, stumped, hit wicket,
  retirements, obstructing. Variant: caught and bowled added to controllable.
- Rows: fit_ok only. Careers are pooled over the eight leagues; a career threshold counts fit_ok legal balls.
- Expected count. For bowler i and kind k, E_ik = sum over their legal balls of the rate of kind k in that ball's league x season
  stratum (kind events per legal ball, all bowlers). Observed O_ik = their bowler-credited wickets of that kind.
- CV estimator (Poisson-mixture method of moments). O | theta ~ Poisson(theta * E), theta the true multiplicative bowler effect,
  mean m. Then E[(O - m E)^2] = m E + E^2 Var(theta), so with m = sum O / sum E:
      Var(theta) = sum[(O - m E)^2 - m E] / sum[E^2],    CV = sqrt(max(Var, 0)) / m.
  (E^2 weights; a negative variance estimate is truncated to CV 0.)
- H1: CV(controllable) - CV(shared) >= 0.05 and player-bootstrap (stats.bootstrap, 2000 draws, resampling bowlers) 95% lower
  bound > 0. A percentile interval is used.
- H2: for target seasons 2017..2026 (the `season` window column, all leagues pooled) and every bowler with >= 60 fit_ok legal
  balls in s: target = W per legal ball in s, demeaned within season. Predictors use seasons s-3..s-1 only: (a) controllable
  rate, (b) all-wicket rate (W, i.e. every bowler-credited wicket), each shrunk by stats.shrink fitted per target season on that
  season's history only, with per-ball noise s2 = mu(1 - mu), mu the history's grand rate. A bowler needs >= 1 prior legal ball
  (shrinkage handles thin histories; a >= 60 prior-ball variant is logged). Predictors are NOT demeaned (the plan demeans the
  target only; a demeaned-predictor variant is logged). Statistic: Pearson r(a, target) - r(b, target), pooled over rows,
  interval from stats.bootstrap_two_way (bowler x season, 2000 draws).
- p-values and decision. Each primary gets stats.p_two_sided(draws, null=margin) (strict: tests the difference against its
  margin, 0.05 / 0.03). The two p-values go through stats.holm. A hypothesis HOLDS iff estimate >= margin AND lower bound > 0
  AND the Holm-adjusted p <= 0.05. The notes also log the p against 0.
- Verdict (plan): both hold -> SUCCESS; H1 holds, H2 not -> FAILURE ("type matters for skill spread but not for forecasting");
  H1 fails -> "no detectable difference", logged as INCONCLUSIVE when the H1 interval still contains the margin (upper bound
  >= 0.05) and as FAILURE (gap below margin) otherwise; H1 fails and H2 holds is not covered by the plan and is INCONCLUSIVE.
- Permutation control. Permuting labels WITHIN a bowler-season preserving counts cannot change any bowler's count of either
  kind, so the statistic is unchanged (logged as an identity control). The informative reading that keeps bowler-season
  totals is to shuffle the controllable/shared labels among all such events within each league x season stratum (preserves
  each stratum's counts of each kind and every bowler's total controllable+shared count; breaks any link between bowler and
  type). Its null for the CV difference should be ~0. 2000 draws. This is the logged primary control.
- Equal-CV simulation (size): planted equal CV (0.3) for both kinds, independent effects, on the real exposures, Poisson counts.
- Batters (secondary): same estimator, exposure = balls faced, events = dismissals with out_pid == batter, careers >= 600
  balls faced.
"""

import numpy as np
import pandas as pd

from . import varlog
from .config import DERIVED, RESULTS, SEED
from .stats import bootstrap, bootstrap_two_way, holm, p_two_sided, shrink

ANALYSIS = "dismissal"
CONTROL, SHARED, CNB = ("bowled", "lbw"), ("caught",), "caught and bowled"
H1_MARGIN, H2_MARGIN = 0.05, 0.03
DRAWS = 2000


# ---------------------------------------------------------------- estimator
def cv_mixture(O, E):
    """Method-of-moments CV of the true multiplicative effect for O | theta ~ Poisson(theta E). See module docstring."""
    O, E = np.asarray(O, float), np.asarray(E, float)
    m = O.sum() / E.sum()
    var = (((O - m * E) ** 2 - m * E).sum()) / (E**2).sum()
    return float(np.sqrt(max(var, 0.0)) / m)


def _h1_stat(f):
    c, s = cv_mixture(f.Oc, f.Ec), cv_mixture(f.Os, f.Es)
    return dict(cv_c=c, cv_s=s, diff=c - s)


def h1(frame, draws=DRAWS):
    """frame: one row per bowler with pid, Oc, Ec, Os, Es. Returns (estimate dict, lo, hi, p vs margin, p vs 0, draws)."""
    est = _h1_stat(frame)
    bd = bootstrap(frame, _h1_stat, draws=draws, player="pid")
    lo, hi = np.percentile(bd["diff"], [2.5, 97.5])
    return est, float(lo), float(hi), p_two_sided(bd["diff"], H1_MARGIN), p_two_sided(bd["diff"], 0.0), bd


# ---------------------------------------------------------------- data prep
def kind_flags(d, who="bowler", cnb_in_control=False):
    """Add column cls: 'c' (controllable), 's' (shared) or '' . Bowler: W == 1 rows; batter: out_pid == batter_pid."""
    ctrl = set(CONTROL) | ({CNB} if cnb_in_control else set())
    ok = (d.W == 1) if who == "bowler" else (d.out_pid == d.batter_pid)
    cls = np.where(d.out_kind.isin(ctrl), "c", np.where(d.out_kind.isin(SHARED), "s", ""))
    d = d.copy()
    d["cls"] = np.where(ok, cls, "")
    return d


def bowler_table(d, who="bowler", min_balls=600, cnb_in_control=False):
    """One row per career with O/E for controllable and shared kinds; E from league x season rates."""
    unit, expo = ("bowler_pid", "legal") if who == "bowler" else ("batter_pid", "faced")
    d = kind_flags(d, who, cnb_in_control)
    d = d.assign(
        stratum=d.league.astype(str) + "_" + d.season.astype(str),
        c=(d.cls == "c").astype(int),
        s=(d.cls == "s").astype(int),
    )
    st = d.groupby("stratum").agg(n=(expo, "sum"), c=("c", "sum"), s=("s", "sum"))
    st["rc"], st["rs"] = st.c / st.n, st.s / st.n
    g = d.groupby([unit, "stratum"]).agg(n=(expo, "sum"), c=("c", "sum"), s=("s", "sum")).reset_index()
    g = g.merge(st[["rc", "rs"]], left_on="stratum", right_index=True)
    g["Ec"], g["Es"] = g.n * g.rc, g.n * g.rs
    t = g.groupby(unit).agg(n=("n", "sum"), Oc=("c", "sum"), Os=("s", "sum"), Ec=("Ec", "sum"), Es=("Es", "sum"))
    return t[t.n >= min_balls].reset_index().rename(columns={unit: "pid"})


# ---------------------------------------------------------------- H2
def forecast_panel(d, seasons=range(2017, 2027), min_target=60, min_prior=1, w_all=lambda x: x.W == 1):
    """Rows (pid, season, a, b, y): predictors from s-3..s-1 only, y = total wicket rate demeaned within season."""
    d = d.assign(ctrl=((d.W == 1) & d.out_kind.isin(CONTROL)).astype(int), allw=w_all(d).astype(int))
    g = (
        d.groupby(["bowler_pid", "season"])
        .agg(n=("legal", "sum"), ctrl=("ctrl", "sum"), allw=("allw", "sum"))
        .reset_index()
    )
    out = []
    for s in seasons:
        tgt = g[(g.season == s) & (g.n >= min_target)]
        h = g[g.season.between(s - 3, s - 1)].groupby("bowler_pid")[["n", "ctrl", "allw"]].sum()
        h = h[h.n >= min_prior]
        t = tgt[tgt.bowler_pid.isin(h.index)]
        if len(t) < 20:
            continue
        row = pd.DataFrame(dict(pid=t.bowler_pid.values, season=s, y=(t.allw / t.n).values))
        row["y"] -= row.y.mean()
        for name, col in (("a", "ctrl"), ("b", "allw")):
            mu = h[col].sum() / h.n.sum()
            sh = pd.Series(shrink(h[col].values, h.n.values, mu * (1 - mu)), index=h.index)
            row[name] = sh.loc[t.bowler_pid].values
        out.append(row)
    return pd.concat(out, ignore_index=True)


def _h2_stat(f):
    ra, rb = np.corrcoef(f.a, f.y)[0, 1], np.corrcoef(f.b, f.y)[0, 1]
    return dict(ra=ra, rb=rb, diff=ra - rb)


def h2(panel, draws=DRAWS):
    est = _h2_stat(panel)
    bd = bootstrap_two_way(panel, _h2_stat, draws=draws)
    lo, hi = np.percentile(bd["diff"], [2.5, 97.5])
    return est, float(lo), float(hi), p_two_sided(bd["diff"], H2_MARGIN), p_two_sided(bd["diff"], 0.0), bd


# ---------------------------------------------------------------- controls
def permute_within_strata(stratum, label, rng):
    """Shuffle labels among events within each stratum. Returns new labels; per-stratum label counts are preserved."""
    stratum, label = np.asarray(stratum), np.asarray(label)
    order = np.lexsort((np.arange(len(stratum)), stratum))  # events grouped by stratum, original order
    idx = np.lexsort((rng.random(len(stratum)), stratum))  # same grouping, random order within stratum
    new = np.empty_like(label)
    new[idx] = label[order]
    return new


def permutation_null(d, tab, draws=DRAWS, seed=SEED):
    """Null of the CV difference: shuffle controllable/shared labels within league x season strata (see docstring)."""
    d = kind_flags(d)
    d = d[d.cls != ""]
    stratum = (d.league.astype(str) + "_" + d.season.astype(str)).values
    pid = pd.Categorical(d.bowler_pid, categories=tab.pid).codes
    keep = pid >= 0
    lab = (d.cls == "c").values
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(draws):
        new = permute_within_strata(stratum, lab, rng)
        oc = np.bincount(pid[keep & new], minlength=len(tab))
        os_ = np.bincount(pid[keep & ~new], minlength=len(tab))
        out.append(cv_mixture(oc, tab.Ec) - cv_mixture(os_, tab.Es))
    return np.array(out)


def simulate_size(tab, cv=0.3, sims=300, draws=200, seed=SEED, shared_effect=False):
    """Equal true CV for both kinds on the real exposures. Returns (mean diff, share of sims in which H1 would be declared)."""
    rng = np.random.default_rng(seed)
    k = 1 / cv**2
    hits, diffs = 0, []
    for _ in range(sims):
        f = pd.DataFrame(dict(pid=tab.pid.values, Ec=tab.Ec.values, Es=tab.Es.values))
        tc = rng.gamma(k, 1 / k, len(f))
        ts = tc if shared_effect else rng.gamma(k, 1 / k, len(f))
        f["Oc"], f["Os"] = rng.poisson(f.Ec * tc), rng.poisson(f.Es * ts)
        est, lo, *_ = h1(f, draws=draws)
        diffs.append(est["diff"])
        hits += bool(est["diff"] >= H1_MARGIN and lo > 0)
    return float(np.mean(diffs)), hits / sims


# ---------------------------------------------------------------- driver
def _ci(a):
    return tuple(float(x) for x in np.percentile(a, [2.5, 97.5]))


def main():
    varlog.reset(ANALYSIS)
    RESULTS.mkdir(parents=True, exist_ok=True)
    d = pd.read_parquet(DERIVED / "all_leagues.parquet")
    d = d[d.fit_ok].reset_index(drop=True)
    rows = []

    def rec(vid, desc, est, lo, hi, status, note="", **extra):
        varlog.log(ANALYSIS, vid, desc, est, lo, hi, status, note)
        rows.append(dict(variant=vid, description=desc, estimate=est, lo=lo, hi=hi, status=status, note=note, **extra))

    # ---- primaries
    tab = bowler_table(d)
    e1, lo1, hi1, p1, p1_0, bd1 = h1(tab)
    panel = forecast_panel(d)
    e2, lo2, hi2, p2, p2_0, bd2 = h2(panel)
    adj, rej = holm([p1, p2])
    h1_holds = bool(e1["diff"] >= H1_MARGIN and lo1 > 0 and rej[0])
    h2_holds = bool(e2["diff"] >= H2_MARGIN and lo2 > 0 and rej[1])
    if h1_holds and h2_holds:
        verdict = "SUCCESS"
    elif h1_holds:
        verdict = "FAILURE"
    else:
        verdict = "INCONCLUSIVE" if hi1 >= H1_MARGIN else "FAILURE"
    n1 = (
        f"n={len(tab)} bowlers; CV ctrl={e1['cv_c']:.3f} shared={e1['cv_s']:.3f}; p(vs margin)={p1:.4f} p(vs 0)={p1_0:.4f} "
        f"Holm p={adj[0]:.4f}; holds={h1_holds}"
    )
    n2 = (
        f"n={len(panel)} bowler-seasons; r_ctrl={e2['ra']:.3f} r_all={e2['rb']:.3f}; p(vs margin)={p2:.4f} p(vs 0)={p2_0:.4f} "
        f"Holm p={adj[1]:.4f}; holds={h2_holds}"
    )
    rec(
        "H1",
        "CV(bowled+lbw) - CV(caught), bowler careers >= 600 balls, eight leagues",
        e1["diff"],
        lo1,
        hi1,
        "primary",
        n1 + f"; verdict={verdict}",
        p=p1,
        p_holm=adj[0],
        holds=h1_holds,
    )
    rec(
        "H2",
        "forecast r(controllable rate) - r(all-wicket rate), targets 2017-2026, 3 prior seasons",
        e2["diff"],
        lo2,
        hi2,
        "primary",
        n2 + f"; verdict={verdict}",
        p=p2,
        p_holm=adj[1],
        holds=h2_holds,
    )
    # other reading of the same rule: estimate >= margin, lower bound > 0, Holm on the p-values against 0 (not against the margin)
    adj0, rej0 = holm([p1_0, p2_0])
    a1 = bool(e1["diff"] >= H1_MARGIN and lo1 > 0 and rej0[0])
    a2 = bool(e2["diff"] >= H2_MARGIN and lo2 > 0 and rej0[1])
    alt = "SUCCESS" if a1 and a2 else "FAILURE" if a1 else "INCONCLUSIVE" if hi1 >= H1_MARGIN else "FAILURE"
    rec(
        "ALT_reading",
        "Decision with Holm on p-values against 0 instead of against the margins",
        float(a1) + float(a2),
        None,
        None,
        "secondary",
        f"H1 holds={a1} (Holm p={adj0[0]:.4f}); H2 holds={a2} (Holm p={adj0[1]:.4f}); verdict={alt}",
    )
    rec("H1_cv_ctrl", "CV of controllable (bowled+lbw)", e1["cv_c"], *_ci(bd1["cv_c"]), "secondary")
    rec("H1_cv_shared", "CV of shared (caught)", e1["cv_s"], *_ci(bd1["cv_s"]), "secondary")
    rec("H2_r_ctrl", "forecast r, controllable predictor", e2["ra"], *_ci(bd2["ra"]), "secondary")
    rec("H2_r_all", "forecast r, all-wicket predictor", e2["rb"], *_ci(bd2["rb"]), "secondary")
    rec(
        "H2_player_only",
        "H2 with a player-only bootstrap (stats.bootstrap)",
        e2["diff"],
        *_ci(bootstrap(panel, _h2_stat, draws=DRAWS, player="pid")["diff"]),
        "secondary",
    )

    # ---- H1 variants
    def h1_variant(vid, desc, t, label=("ctrl", "shared")):
        e, lo, hi, p, p0, _ = h1(t)
        rec(
            vid,
            desc,
            e["diff"],
            lo,
            hi,
            "secondary",
            f"n={len(t)}; CV {label[0]}={e['cv_c']:.3f} {label[1]}={e['cv_s']:.3f}; p(vs margin)={p:.4f} p(vs 0)={p0:.4f}",
        )

    for n in (300, 1000):
        h1_variant(f"H1_min{n}", f"H1 with careers >= {n} balls", bowler_table(d, min_balls=n))
    h1_variant(
        "H1_ipl", "H1, IPL only (careers >= 600 IPL balls, IPL league-season rates)", bowler_table(d[d.league == "ipl"])
    )
    h1_variant("H1_cnb", "H1 with caught-and-bowled added to controllable", bowler_table(d, cnb_in_control=True))
    h1_variant(
        "H1_batters",
        "Batters' dismissals (exposure = balls faced), careers >= 600 balls faced",
        bowler_table(d, who="batter"),
        ("bowled+lbw", "caught"),
    )

    # ---- H2 variants
    def h2_variant(vid, desc, pn):
        e, lo, hi, p, p0, _ = h2(pn)
        rec(
            vid,
            desc,
            e["diff"],
            lo,
            hi,
            "secondary",
            f"n={len(pn)}; r_ctrl={e['ra']:.3f} r_all={e['rb']:.3f}; p(vs margin)={p:.4f}",
        )

    for mt in (120, 240):
        h2_variant(f"H2_target{mt}", f"H2 with target >= {mt} balls", forecast_panel(d, min_target=mt))
    h2_variant("H2_prior60", "H2 requiring >= 60 prior balls", forecast_panel(d, min_prior=60))
    h2_variant(
        "H2_no_stumped",
        "H2 with all-wicket baseline and target excluding stumped and hit wicket",
        forecast_panel(d, w_all=lambda x: (x.W == 1) & ~x.out_kind.isin(["stumped", "hit wicket"])),
    )
    pn = panel.copy()
    for c in ("a", "b"):
        pn[c] = pn[c] - pn.groupby("season")[c].transform("mean")
    h2_variant("H2_pred_demeaned", "H2 with predictors demeaned within season too", pn)

    # ---- controls
    null = permutation_null(d, tab)
    lo, hi = _ci(null)
    rec(
        "C_perm_strata",
        "Permutation null of CV difference: ctrl/shared labels shuffled within league x season strata (2000 draws)",
        float(null.mean()),
        lo,
        hi,
        "control",
        f"null sd={null.std():.4f}; observed {e1['diff']:.4f}; share of null >= observed={(null >= e1['diff']).mean():.4f}",
    )
    rec(
        "C_perm_bowler_season",
        "Literal permutation within bowler-season preserving counts: counts unchanged, statistic = observed",
        e1["diff"],
        None,
        None,
        "control",
        "identity by construction; reported for completeness",
    )
    md, size = simulate_size(tab)
    rec(
        "C_equal_cv_size",
        "Equal-CV simulation (true CV 0.3 both kinds, real exposures, 300 sims, 200 boot draws): share declaring H1",
        size,
        None,
        None,
        "control",
        f"mean estimated diff={md:.4f}",
    )

    out = pd.DataFrame(rows)
    out.to_csv(RESULTS / "dismissal_types.csv", index=False)
    pd.set_option("display.width", 250, "display.max_colwidth", 140)
    print(out[["variant", "estimate", "lo", "hi", "note"]].to_string())
    print(
        f"\nHolm adjusted p: H1 {adj[0]:.4f}, H2 {adj[1]:.4f}; H1 holds={h1_holds}, H2 holds={h2_holds}; verdict={verdict}"
    )


if __name__ == "__main__":
    main()
