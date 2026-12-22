"""Expected remaining runs U and win probability, monotone in the way cricket is, and the wicket value built from them.

U(balls, wickets, target) = expected runs the batting side still scores. It must not increase with wickets lost, must not
decrease with balls left, is zero with ten down, and in a chase runs beyond the target are worthless. This is a
Duckworth-Lewis-style resource function, fitted by least squares on first-innings states:

    Z(b, w) = m_league * Z0_w * (1 - exp(-b * K_w / Z0_w)),   Z0_w and K_w non-increasing in w, Z(b, 10) = 0

and in a chase U = E[min(Rem, need)] with Rem gamma-distributed with mean Z and variance PHI * Z. The cost of a wicket is
V = U(b, w) - U(b, w+1) at the same b and need. (The earlier V was a clipped difference of an unconstrained
tree model and was zero for about one wicket in five. A monotone tree model was tried first and extrapolated to -57 runs at
ten down.)"""

import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from scipy.special import gammainc
from sklearn.ensemble import HistGradientBoostingClassifier

NO_CAP = np.inf
NW = 10  # wickets 0..9 carry value
WP_ITER = dict(
    max_iter=120,
    learning_rate=0.08,
    max_leaf_nodes=16,
    min_samples_leaf=600,
    l2_regularization=1.0,
    random_state=0,
    early_stopping=False,
)


def _unpack(theta, n_leagues):
    z0 = theta[0] * np.concatenate([[1.0], np.cumprod(theta[1:NW])])
    k0 = theta[NW] * np.concatenate([[1.0], np.cumprod(theta[NW + 1 : 2 * NW])])
    m = np.concatenate([[1.0], theta[2 * NW : 2 * NW + n_leagues - 1]])
    return z0, k0, m


def resource(b, w, league, par):
    """Z(b, w): expected remaining runs with no target. b, w, league are arrays; w = 10 gives 0."""
    z0, k0, m = par["z0"], par["k0"], par["m"]
    wi = np.minimum(np.asarray(w).astype(int), NW - 1)
    z = z0[wi] * (1 - np.exp(-np.asarray(b, float) * k0[wi] / z0[wi]))
    return np.where(np.asarray(w) >= NW, 0.0, z * m[np.asarray(league).astype(int)])


def fit_remaining(df, multi_league):
    """Fit Z on first-innings states of full-length matches; returns the parameter dict."""
    d = df[df.is_chase == 0]
    league = d["league_code"].values.astype(int) if multi_league else np.zeros(len(d), int)
    n_leagues = int(league.max()) + 1 if multi_league else 1
    cell = pd.DataFrame(
        {"l": league, "w": d.wkts_before.clip(0, NW - 1).values, "b": d.balls_left.values, "y": d.rem_runs.values}
    )
    g = cell.groupby(["l", "w", "b"]).y.agg(["mean", "size"]).reset_index()
    ones = np.ones(NW - 1)
    x0 = np.r_[170.0, 0.93 * ones, 1.6, 0.93 * ones, np.ones(n_leagues - 1)]
    lo = np.r_[50.0, 0.4 * ones, 0.5, 0.4 * ones, 0.5 * np.ones(n_leagues - 1)]
    hi = np.r_[600.0, 0.999 * ones, 4.0, 0.999 * ones, 2.0 * np.ones(n_leagues - 1)]
    sw = np.sqrt(g["size"].values)

    def resid(theta):
        z0, k0, m = _unpack(theta, n_leagues)
        return sw * (
            resource(g.b.values, g.w.values, g.l.values, dict(z0=z0, k0=k0, m=np.r_[m, np.ones(max(0, 8 - len(m)))]))
            - g["mean"].values
        )

    sol = least_squares(resid, x0, bounds=(lo, hi), method="trf", max_nfev=300)
    z0, k0, m = _unpack(sol.x, n_leagues)
    par = dict(z0=z0, k0=k0, m=np.r_[m, np.ones(max(0, 8 - len(m)))])
    if multi_league:  # a league with no innings here has no estimate, and the optimiser leaves its start value anywhere
        par["m"][~np.isin(np.arange(len(par["m"])), league)] = 1.0
    z = resource(d.balls_left.values, d.wkts_before.clip(0, NW - 1).values, league, par)
    ok = z > 5
    par["phi"] = float(np.mean((d.rem_runs.values[ok] - z[ok]) ** 2 / z[ok]))
    return par


def remaining(par, balls_left, wkts, need, league=None):
    """U: expected runs still to come, capped by the runs needed when need is finite. need = np.inf in the first innings."""
    league = np.zeros(len(balls_left), int) if league is None else league
    z = resource(balls_left, wkts, league, par)
    need = np.asarray(need, float)
    capped = np.isfinite(need)
    if not capped.any():
        return z
    a = np.maximum(z / par["phi"], 1e-6)
    theta = par["phi"]
    n = np.where(capped, np.maximum(need, 0.0), 1.0)
    cap = z * gammainc(a + 1, n / theta) + n * (1 - gammainc(a, n / theta))
    return np.where(capped, np.where(z <= 0, 0.0, cap), z)


def wicket_value(par, df, multi_league):
    """V per delivery: the expected runs lost if a wicket falls on this ball, evaluated before the next ball."""
    after = (df["balls_left"].values - df["legal"].values).clip(0)
    w0 = df["wkts_before"].values.clip(0, NW - 1)
    need = np.where(df["is_chase"].values == 1, np.maximum(df["need"].values, 0.0), np.inf)
    league = df["league_code"].values.astype(int) if multi_league else None
    return np.maximum(remaining(par, after, w0, need, league) - remaining(par, after, w0 + 1, need, league), 0.0)


# ---- win probability -------------------------------------------------------------------------------------------------


def wp_cols(chase, multi_league):
    return ["balls_left", "wkts_before", "need" if chase else "runs_before"] + (["league_code"] if multi_league else [])


def fit_winprob(df, multi_league):
    """Two monotone classifiers: innings 1 (runs so far) and innings 2 (runs needed). Returns {1: model, 2: model}."""
    out = {}
    for chase in (0, 1):
        c, d = wp_cols(chase, multi_league), df[df.is_chase == chase]
        sign = {"balls_left": 1, "wkts_before": -1, "need": -1, "runs_before": 1}
        kw = dict(categorical_features=[c.index("league_code")]) if multi_league else {}
        out[chase + 1] = HistGradientBoostingClassifier(monotonic_cst=[sign.get(x, 0) for x in c], **WP_ITER, **kw).fit(
            d[c].astype(float), d["bat_won"].values
        )
    return out


def predict_winprob(models, df, multi_league):
    p = np.full(len(df), np.nan)
    for chase in (0, 1):
        m = df["is_chase"].values == chase
        if m.any():
            p[m] = models[chase + 1].predict_proba(df.loc[m, wp_cols(chase, multi_league)].astype(float))[:, 1]
    return p


# ---- evaluation ----------------------------------------------------------------------------------------------


def _baseline_remaining(df, multi_league):
    """The pre-audit model: an unconstrained boosted regressor of remaining runs on (chase, balls left, wickets, league)."""
    from sklearn.ensemble import HistGradientBoostingRegressor

    c = ["is_chase", "balls_left", "wkts_before"] + (["league_code"] if multi_league else [])
    kw = dict(categorical_features=[c.index("league_code")]) if multi_league else {}
    m = HistGradientBoostingRegressor(
        max_iter=100,
        learning_rate=0.1,
        max_leaf_nodes=24,
        min_samples_leaf=400,
        random_state=0,
        early_stopping=False,
        **kw,
    )
    return c, m.fit(df[c].astype(float), df["rem_runs"].values)


def _calibration_slope(p, y):
    """Slope of a logistic regression of the outcome on logit(p): 1 is perfect, below 1 is over-confident."""
    from sklearn.linear_model import LogisticRegression

    z = np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))[:, None]
    return float(LogisticRegression(C=1e6, max_iter=500).fit(z, y).coef_[0, 0])


def main():
    from . import asof, varlog
    from .config import EVAL_FROM, LAST_SEASON, POOLED, RESULTS
    from sklearn.linear_model import LogisticRegression

    RESULTS.mkdir(parents=True, exist_ok=True)
    varlog.reset("runvalue")
    d = asof.deliveries(True)
    d = d[d.fit_ok & d.bat_won.notna()]
    rows, props = [], []
    for s in range(EVAL_FROM, LAST_SEASON + 1):
        tr, te = d[d.season < s], d[d.season == s]
        if te.empty:
            continue
        sub = tr.iloc[::3]  # a third of the training rows for the classifiers and the baseline tree
        par = fit_remaining(tr, True)
        league = te.league_code.values.astype(int)
        need = np.where(te.is_chase.values == 1, np.maximum(te.need.values, 0.0), np.inf)
        u = remaining(par, te.balls_left.values, te.wkts_before.clip(0, 9).values, need, league)
        c, base = _baseline_remaining(sub, True)
        b = base.predict(te[c].astype(float))
        bcap = np.minimum(b, np.where(np.isfinite(need), need, np.inf))
        y = np.minimum(te.rem_runs.values, need)
        V = wicket_value(par, te, True)
        props.append(
            dict(
                season=s,
                v_min=float(V.min()),
                v_at_nine_down=float(V[te.wkts_before.values == 9].mean())
                if (te.wkts_before.values == 9).any()
                else np.nan,
                v_zero_share=float((V == 0).mean()),
            )
        )
        for split, m in (
            ("all", np.ones(len(te), bool)),
            ("first innings", te.is_chase.values == 0),
            ("chases", te.is_chase.values == 1),
        ):
            rows.append(
                dict(
                    season=s,
                    split=split,
                    n=int(m.sum()),
                    mse_new=float(np.mean((y[m] - u[m]) ** 2)),
                    mse_baseline=float(np.mean((y[m] - bcap[m]) ** 2)),
                )
            )
        # win probability
        mono = fit_winprob(sub, True)
        p = predict_winprob(mono, te, True)
        lr = {}
        for chase in (0, 1):
            cc = wp_cols(chase, True)
            a = sub[sub.is_chase == chase]
            lr[chase] = LogisticRegression(max_iter=300).fit(a[cc].astype(float), a.bat_won)
        pb = np.full(len(te), np.nan)
        for chase in (0, 1):
            mk = te.is_chase.values == chase
            pb[mk] = lr[chase].predict_proba(te.loc[mk, wp_cols(chase, True)].astype(float))[:, 1]
        rows.append(
            dict(
                season=s,
                split="winprob",
                n=len(te),
                brier_new=float(np.mean((p - te.bat_won.values) ** 2)),
                brier_logistic=float(np.mean((pb - te.bat_won.values) ** 2)),
                calibration_slope=_calibration_slope(p, te.bat_won.values),
            )
        )
        print("runvalue", s, flush=True)
    R, P = pd.DataFrame(rows), pd.DataFrame(props)
    mse = (
        R[R.split.isin(["all", "first innings", "chases"])]
        .groupby("split")
        .apply(
            lambda g: pd.Series(
                dict(mse_new=np.average(g.mse_new, weights=g.n), mse_baseline=np.average(g.mse_baseline, weights=g.n))
            )
        )
    )
    mse["relative_difference"] = mse.mse_new / mse.mse_baseline - 1
    wp = R[R.split == "winprob"]
    summary = dict(
        v_min=P.v_min.min(),
        v_nine_down_min=P.v_at_nine_down.min(),
        v_zero_share=P.v_zero_share.mean(),
        brier_new=np.average(wp.brier_new, weights=wp.n),
        brier_logistic=np.average(wp.brier_logistic, weights=wp.n),
        calibration_slope=wp.calibration_slope.mean(),
    )
    R.round(5).to_csv(RESULTS / "runvalue.csv", index=False)
    mse.round(5).to_csv(RESULTS / "runvalue_mse.csv")
    pd.Series(summary).round(5).to_csv(RESULTS / "runvalue_summary.csv", header=["value"])
    ok_a = summary["v_min"] >= 0 and summary["v_nine_down_min"] > 0
    ok_b = bool((mse.relative_difference <= 0.01).all())
    ok_c = 0.9 <= summary["calibration_slope"] <= 1.1 and summary["brier_new"] <= summary["brier_logistic"] + 0.001
    for k, ok, note in (
        ("a_monotone_positive_V", ok_a, summary),
        ("b_mse_non_inferior_within_1pct", ok_b, mse.relative_difference.to_dict()),
        ("c_winprob_calibrated_and_brier", ok_c, ""),
    ):
        varlog.log("runvalue", k, "success rule", float(ok), status="primary", note=str(note))
    print(mse.round(4).to_string())
    print(pd.Series(summary).round(4).to_string())
