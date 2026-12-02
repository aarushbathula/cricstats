"""Reproductions for docs/audit/AUDIT.md. Diagnostics only: reads data/ and results/, writes nothing.

From the repo root, after `ingest` and a normal run have filled data/derived:
    PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src .venv/bin/python docs/audit/repro.py <name> [...]
names: repeat  wickets  ingest  value  ceiling  drift   (default: all). `repeat` takes about two minutes.
Context models are never refitted: a missing cache file stops the script."""
import json
import sys
import warnings

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import chi2

from t20skill import asof, context, features, ingest, reliability, repeatability, state_space
from t20skill.config import DERIVED, JOINT, LEAGUES, POOLED, RAW, SPLIT


def _refuse(*a, **k):
    raise SystemExit("residual cache miss: this script does not refit models")


context.fit = _refuse
BASE = ["effect_pooled", "effect_split", "runs_ipl", "runs_all", "bnd_all", "dot_all", "wk_all", "log_prior_ipl", "log_prior_other"]


def repeat():
    """C1. Adjacent-season r, pooled over seasons (as published) and with season means removed from each sample."""
    show = dict(bat=["strike_rate", "strike_rate_shrunk", "raw_net", "runs_residual", "runs_effect", "full_effect", "average"],
                bowl=["economy", "economy_shrunk", "raw_net", "runs_residual", "runs_effect", "full_effect", "average"])
    a = asof.AsOf(SPLIT, 2026)
    cost = float(context.residuals(a).V.mean())          # one constant wicket cost for the unadjusted comparator
    original = repeatability.sample_stats

    def with_raw_net(spec, d, k):
        out = original(spec, d, k)
        for side, key, sign in (("bat", "batter_pid", 1), ("bowl", "bowler_pid", -1)):
            net = (d.R - cost * d.W).groupby(d[key]).mean()
            out[side]["raw_net"] = sign * net.reindex(out[side].index)
        return out
    repeatability.sample_stats = with_raw_net
    repeatability.METRICS = {s: v + ["raw_net"] for s, v in repeatability.METRICS.items()}
    rng = np.random.default_rng(0)
    print(f"constant wicket cost for raw_net: {cost:.3f} runs")
    for spec in (JOINT, SPLIT):
        P = repeatability.pairs(spec)
        P = P[P.design == "adjacent"]
        for side, g in P.groupby("side"):
            cols = [f"{c}_{x}" for c in show[side] for x in "AB"]
            h = g.copy()
            h[cols] = h[cols] - h.groupby("season")[cols].transform("mean")
            h = h.reset_index(drop=True)
            r = lambda f, c: f[f"{c}_A"].corr(f[f"{c}_B"])
            print(f"\n{spec.name} {side}: {len(g)} pairs\n{'metric':22s}{'pooled':>8s}{'demeaned':>10s}")
            for c in show[side]:
                print(f"{c:22s}{r(g, c):8.3f}{r(h, c):10.3f}")
            rows = [v.index.values for _, v in h.groupby("pid")]
            raw = show[side][0]
            for x, y in (("full_effect", raw), ("runs_effect", raw), ("full_effect", "raw_net")):
                draws = []
                for _ in range(1000):
                    f = h.iloc[np.concatenate([rows[i] for i in rng.integers(len(rows), size=len(rows))])]
                    draws.append(r(f, x) - r(f, y))
                lo, hi = np.percentile(draws, [2.5, 97.5])
                print(f"  demeaned {x} - {y}: {r(h, x) - r(h, y):+.3f} [{lo:+.3f}, {hi:+.3f}]")


def wickets():
    """C2. Is the wicket component (y_full - y_runs) forecastable? Chained OLS on saved rows, train 2017+, score 2020+."""
    E = pd.read_parquet(DERIVED / "forecast_rows.parquet").reset_index(drop=True)
    E["y_wk"] = E.y_full - E.y_runs
    rng = np.random.default_rng(0)
    for side, g in E.groupby("side"):
        for target in ("y_runs", "y_wk", "y_full"):
            p = pd.Series(np.nan, index=g.index)
            for s in range(2020, 2027):
                tr, te = g[g.season < s], g[g.season == s]
                A = lambda f: np.c_[np.ones(len(f)), f[BASE].values]
                p[te.index] = A(te) @ np.linalg.lstsq(A(tr), tr[target].values, rcond=None)[0]
            h = g.assign(p=p).dropna(subset=["p"]).reset_index(drop=True)
            rows = [v.index.values for _, v in h.groupby("pid")]
            d = []
            for _ in range(1000):
                i = np.concatenate([rows[k] for k in rng.integers(len(rows), size=len(rows))])
                d.append(np.corrcoef(h.p.values[i], h[target].values[i])[0, 1])
            lo, hi = np.percentile(d, [2.5, 97.5])
            print(f"{side:5s} {target:7s} r={h.p.corr(h[target]):+.3f} [{lo:+.3f}, {hi:+.3f}] n={len(h)}")
        print(f"  saved column linear_blend: r(y_runs)={g.linear_blend.corr(g.y_runs):.4f}  r(y_full)={g.linear_blend.corr(g.y_full):.4f}")


def ingest_checks():
    """Data issues: missing targets, shortened chases, D/L ties in fit data, retirements counted as wickets."""
    d = asof.table("all_leagues")
    fit = d[d.fit_ok]
    chase = fit[fit.is_chase == 1]
    miss = chase[chase.need.isna()]
    print(f"chase deliveries without a target: {len(miss):,} in {miss.match_id.nunique()} matches")
    print("  share of chase deliveries, by league:", chase.need.isna().groupby(chase.league).mean().round(3).to_dict())
    keys = set(zip(fit.league, fit.match_id))

    def raw():
        yield from (("ipl", m, j) for m, j in ingest.read_folder(RAW / "cricsheet_json"))
        for lg in LEAGUES[1:]:
            yield from ((lg, m, j) for m, j in ingest.read_zip(RAW / f"{lg}_male_json.zip"))
    method, short, retired = [], [], 0
    for lg, m, j in raw():
        if (lg, m) not in keys:
            continue
        if j["info"].get("outcome", {}).get("method"):
            method.append(m)
        for n, inn in enumerate(j["innings"], 1):
            if inn.get("super_over"):
                continue
            if n == 2 and inn.get("target", {}).get("overs", 20) < 20:
                short.append(m)
            retired += sum(w["kind"] in ("retired hurt", "retired not out") for o in inn.get("overs", []) for x in o["deliveries"] for w in x.get("wickets", []))
    print(f"fit matches with an outcome.method (should be 0): {len(method)} {method}")
    print(f"fit chases with a target under 20 overs, coded as 20: {len(short)}")
    print(f"retired hurt / not out counted as wickets in wkts_before: {retired}")
    m = asof.table("ipl").groupby("season").R.mean().round(3)
    print("IPL runs per delivery by season:", m.to_dict())


def value():
    """V, the cost of a wicket, in the cached residuals used for the 2026 target."""
    a = asof.AsOf(SPLIT, 2026)
    r = context.residuals(a)
    w = a.df.wkts_before.values
    print(f"V == 0 on {np.mean(r.V.values == 0):.1%} of deliveries, {np.mean(r.V.values[w == 9] == 0):.1%} of those with 9 down")
    took = a.df.W.values == 1
    print(f"bowler wickets valued at exactly 0: {int(np.sum(took & (r.V.values == 0))):,} of {int(took.sum()):,}")
    print("mean V by wickets down:", pd.Series(r.V.values).groupby(w).mean().round(2).to_dict())


def ceiling(splits=200):
    """Noise ceiling for y_runs under the published odd/even split and under random match splits."""
    rng = np.random.default_rng(0)
    cache = []
    for s in range(2017, 2027):
        t = context.frame(asof.AsOf(SPLIT, s))
        t = t[t.season == s]
        for side in ("bat", "bowl"):
            T = features.targets(t, side)
            cache.append((s, side, t[[features.KEY[side], "match_id", "xr"]], T[T.n >= 60].index))

    def run(random):
        H = []
        for s, side, t, players in cache:
            ids = np.array(sorted(t.match_id.unique()))
            if random:
                ids = rng.permutation(ids)
            odd = t.match_id.isin(ids[0::2])
            f = lambda x: x.groupby(features.KEY[side]).xr.mean().reindex(players)
            H.append(pd.DataFrame({"a": f(t[odd]), "b": f(t[~odd])}).rename_axis("pid").reset_index().assign(side=side, season=s))
        H = pd.concat(H).dropna(subset=["a", "b"])
        H[["a", "b"]] -= H.groupby(["side", "season"])[["a", "b"]].transform("mean")
        return {side: reliability._reliability(g)["ceiling"] for side, g in H.groupby("side")}
    print("published odd/even:", {k: round(v, 3) for k, v in run(False).items()})
    R = pd.DataFrame([run(True) for _ in range(splits)])
    print(f"{splits} random match splits, mean:", R.mean().round(3).to_dict())
    print("  2.5%:", R.quantile(.025).round(3).to_dict(), " 97.5%:", R.quantile(.975).round(3).to_dict())


def drift():
    """Is q = 0 for bowlers? Continuous maximum likelihood on the same panel the project uses (cutoff 2025)."""
    d = features.demeaned(context.frame(asof.AsOf(POOLED, 2025)))
    for label, f in (("eight leagues", d), ("IPL only", d[d.league == "ipl"])):
        for side, key, sign in (("bat", "batter_pid", 1.0), ("bowl", "bowler_pid", -1.0)):
            y, n, _ = state_space.panel(f, key, sign)
            s2 = float(np.average(f.xr ** 2, weights=f.w))
            ll = lambda tau, q: state_space.kalman(y, n, s2, tau ** 2, q)[2]
            free = minimize(lambda p: -ll(np.exp(p[0]), np.exp(p[1])), [np.log(.08), np.log(5e-4)], method="Nelder-Mead",
                            options=dict(xatol=1e-6, fatol=1e-8, maxiter=2000))
            null = minimize(lambda p: -ll(np.exp(p[0]), 0.0), [np.log(.08)], method="Nelder-Mead", options=dict(xatol=1e-6, fatol=1e-8))
            lr = 2 * (null.fun - free.fun)
            print(f"{label:14s} {side:5s} tau={np.exp(free.x[0]):.3f} q={np.exp(free.x[1]):.5f}  LR vs q=0: {lr:7.2f}"
                  f"  p={0.5 * chi2.sf(max(lr, 0), 1):.2g}   (model's own noise assumptions; see AUDIT.md)")


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    todo = dict(repeat=repeat, wickets=wickets, ingest=ingest_checks, value=value, ceiling=ceiling, drift=drift)
    for name in sys.argv[1:] or list(todo):
        print(f"\n===== {name} =====", flush=True)
        todo[name]()
