"""Are the predictive intervals of the state-space model honest, and how many top players can be told apart?

For a player the model predicts the next season's runs residual y ~ N(m, V + a n^-gamma + b): m the filtered level, V its
variance after one more step (from persistence.py, fitted noise), n the player's balls in the target season (the forecast
conditions on their playing). y and m are centred within side x season over the players who play, as the forecast targets are.
Proper scores: the log score and the CRPS of the Gaussian. Rank intervals follow Laird and Louis (posterior draws of the levels)."""

import numpy as np
import pandas as pd
from scipy.stats import norm, t as student

from . import persistence as P
from . import varlog
from .config import DERIVED, DRAWS, RESULTS, SEED
from .stats import bootstrap_two_way, holm

LEVELS = (0.5, 0.8, 0.9)


def predictive(E, F):
    """E: evaluation rows (side, season, pid, y_runs, n). F: persistence forecasts (k, side, pid, mean, level_var, tau, q, a, gamma, b).
    Returns E with predictive centre `mu` (centred within side x season) and scale `sd`. A player without history gets the prior."""
    F = F.assign(season=F.k + 1)
    M = E.merge(F, on=["side", "season", "pid"], how="inner" if False else "left", suffixes=("", "_f"))
    par = F.groupby(["side", "season"])[["tau", "q", "a", "gamma", "b"]].first()
    for c in ("tau", "q", "a", "gamma", "b"):
        M[c] = M[c].fillna(M.set_index(["side", "season"]).index.map(par[c]).to_series(index=M.index))
    M["mean"] = M["mean"].fillna(0.0)
    M["level_var"] = M.level_var.fillna(M.tau**2 + M.q)
    M["mu"] = M["mean"] - M.groupby(["side", "season"])["mean"].transform("mean")
    M["sd"] = np.sqrt(M.level_var + P.noise_var(M.n.astype(float), M.a, M.gamma, M.b))
    M["z"] = (M.y_runs - M.mu) / M.sd
    return M


def coverage(z, level):
    return float((np.abs(z) <= norm.ppf(0.5 + level / 2)).mean())


def log_score(y, mu, sd, df=None):
    return norm.logpdf(y, mu, sd) if df is None else student.logpdf(y, df, mu, sd * np.sqrt((df - 2) / df))


def crps_gaussian(y, mu, sd):
    z = (y - mu) / sd
    return sd * (z * (2 * norm.cdf(z) - 1) + 2 * norm.pdf(z) - 1 / np.sqrt(np.pi))


def recalibrated(M):
    """Walk-forward scale factor: for season s, k = sqrt(mean z^2) over seasons s-2 and s-1 of the same side (earlier fits only)."""
    k = pd.Series(1.0, index=M.index)
    for side, g in M.groupby("side"):
        for s in sorted(g.season.unique()):
            past = g[g.season.isin([s - 2, s - 1])]
            if len(past) >= 50:
                k[g.index[g.season == s]] = float(np.sqrt((past.z**2).mean()))
    return k


def main():
    RESULTS.mkdir(parents=True, exist_ok=True)
    varlog.reset("calibration")
    E = pd.read_parquet(DERIVED / "forecast_rows.parquet")
    F = pd.read_parquet(DERIVED / "persistence_forecast.parquet")
    M = predictive(E[E.season >= 2018].reset_index(drop=True), F)
    rows = []
    for side, g in M.groupby("side"):
        g = g.reset_index(drop=True)
        f = lambda t: {f"cov{int(l * 100)}": coverage(t.z, l) for l in LEVELS}
        b = bootstrap_two_way(g[["pid", "season", "z"]], f, draws=DRAWS)
        base = f(g)
        for l in LEVELS:
            key = f"cov{int(l * 100)}"
            lo, hi = np.percentile(b[key], [2.5, 97.5])
            rows.append(dict(side=side, level=l, coverage=base[key], lo=lo, hi=hi, n=len(g)))
    C = pd.DataFrame(rows)
    C["ok"] = (C.level == 0.8) & C.coverage.between(0.75, 0.85) & (C.lo <= 0.8) & (C.hi >= 0.8)
    C.round(4).to_csv(RESULTS / "calibration.csv", index=False)
    for _, r in C[C.level == 0.8].iterrows():
        varlog.log(
            "calibration",
            f"primary|{r.side}",
            f"80% interval coverage within [0.75, 0.85] and CI covering 0.80: {r.ok}",
            r.coverage,
            r.lo,
            r.hi,
            "primary",
        )
    print(C.round(3).to_string(index=False))
    scores(M)
    ranks(F)


def scores(M):
    """Complexity rule for recalibration, plus variants and controls."""
    M = M.copy()
    M["k"] = recalibrated(M)
    rows = []
    for side, g in M.groupby("side"):
        g = g.reset_index(drop=True)
        ls0, ls1 = log_score(g.y_runs, g.mu, g.sd), log_score(g.y_runs, g.mu, g.sd * g.k)
        diff = lambda t: dict(d=float((t.ls1 - t.ls0).mean()))
        h = g.assign(ls0=ls0, ls1=ls1)
        b = bootstrap_two_way(h[["pid", "season", "ls0", "ls1"]], diff, draws=DRAWS)
        lo, hi = np.percentile(b.d, [2.5, 97.5])
        kept = diff(h)["d"] >= 0.01 and lo > 0
        varlog.log(
            "calibration",
            f"recalibration|{side}",
            f"walk-forward scale factor; kept={kept}",
            diff(h)["d"],
            lo,
            hi,
            "primary",
            "complexity rule: >= 0.01 nat with interval above 0",
        )
        varlog.log(
            "calibration",
            f"crps|{side}",
            "mean CRPS, uncalibrated Gaussian",
            float(crps_gaussian(g.y_runs, g.mu, g.sd).mean()),
            status="secondary",
        )
        varlog.log(
            "calibration",
            f"crps|{side}|constant variance",
            "baseline: constant sd = rms of past errors",
            float(crps_gaussian(g.y_runs, g.mu, np.sqrt(((g.y_runs - g.mu) ** 2).mean())).mean()),
            status="secondary",
        )
        t5 = coverage(g.z, 0.8)
        varlog.log(
            "calibration",
            f"variant|{side}|student t5",
            "log score, Student-t(5) predictive minus Gaussian",
            float((log_score(g.y_runs, g.mu, g.sd, 5) - ls0).mean()),
            status="secondary",
        )
        for lab, mask in (
            ("short target (balls below median)", g.n < g.n.median()),
            ("long target (balls above median)", g.n >= g.n.median()),
        ):
            varlog.log(
                "calibration", f"variant|{side}|{lab}", "80% coverage", coverage(g.z[mask], 0.8), status="secondary"
            )
        rng = np.random.default_rng(SEED)
        zp = (g.y_runs - rng.permutation(g.mu.values)) / g.sd
        varlog.log(
            "calibration",
            f"control|{side}|permuted forecasts",
            "80% coverage of intervals centred on permuted forecasts (must be far below 0.80)",
            coverage(zp, 0.8),
            status="control",
        )


def ranks(F, draws=4000, seed=SEED):
    """Laird-Louis rank intervals at the latest cutoff: draw levels from N(mean, level_var), rank, take the 95% interval of each rank."""
    rng = np.random.default_rng(seed)
    out = []
    for side, g in F[F.k == F.k.max()].groupby("side"):
        g = g.reset_index(drop=True)
        th = g["mean"].values[None, :] + rng.normal(size=(draws, len(g))) * np.sqrt(g.level_var.values)[None, :]
        rk = (-th).argsort(1).argsort(1) + 1  # 1 = best
        lo, hi = np.percentile(rk, [2.5, 97.5], axis=0)
        order = np.argsort(-g["mean"].values)
        top = order[:10]
        out.append(
            pd.DataFrame(
                dict(
                    side=side,
                    pid=g.pid.values[top],
                    rank_by_mean=np.arange(1, 11),
                    rank_lo=lo[top],
                    rank_hi=hi[top],
                    players=len(g),
                )
            )
        )
        share = float((hi[top] <= len(g) / 2).mean())
        varlog.log(
            "calibration",
            f"ranking|{side}",
            "share of the top 10 whose 95% rank interval lies in the top half",
            share,
            status="secondary",
            note=f"{len(g)} players",
        )
    pd.concat(out).round(1).to_csv(RESULTS / "rank_intervals.csv", index=False)
