"""How persistent is skill, with the noise model fitted rather than assumed?

Local-level state space per player: theta_t = theta_{t-1} + eta, eta ~ N(0, q); the season mean y_t = theta_t + eps_t with
Var(eps_t) = a * n_t^-gamma + b, where n_t is the weighted ball count. a, gamma and b are fitted (gamma = 1, b = 0 is the earlier
assumption; the audit found noise falls more slowly than 1/n and that bowling's drift p-value moved from < 0.001 to 0.39 with the
noise model). theta at a player's first season ~ N(m0, tau^2). q = 0 means each player has one fixed level.

Test of q = 0: likelihood ratio, with the p-value from a parametric bootstrap from the fitted q = 0 model (500 draws), because the
asymptotic boundary p-value is not trustworthy under a misspecified noise model. A model-free lag-covariance table and the forecast
correlation by horizon are reported beside it."""

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from . import asof, context, features, state_space, varlog
from .config import DRAWS, POOLED, RESULTS, SEED
from .stats import bootstrap, holm

NAMES = ["tau", "q", "a", "gamma", "b"]
LO = np.array([np.log(0.01), np.log(1e-8), np.log(0.05), 0.3, np.log(1e-7)])
HI = np.array([np.log(0.6), np.log(0.05), np.log(60.0), 1.4, np.log(2.0)])


def noise_var(n, a, gamma, b):
    return a * np.maximum(n, 1e-9) ** (-gamma) + b


def kalman(y, n, tau2, q, a, gamma, b, m0=None):
    """Filtered state after the last season and the log likelihood, all players at once. n = 0 means not observed.
    m0: prior mean at a player's first season (default 0)."""
    m = np.zeros(len(y)) if m0 is None else m0.copy()
    P, ll = np.full(len(y), np.nan), 0.0
    R = noise_var(n, a, gamma, b)
    for t in range(y.shape[1]):
        obs, seen = n[:, t] > 0, ~np.isnan(P)
        P = np.where(seen, P + q, P)
        first = obs & ~seen
        P = np.where(first, tau2, P)
        if m0 is not None:
            m = np.where(first, m0, m)
        S = P[obs] + R[obs, t]
        v = y[obs, t] - m[obs]
        ll += -0.5 * np.sum(np.log(2 * np.pi * S) + v**2 / S)
        K = P[obs] / S
        m[obs] += K * v
        P[obs] *= 1 - K
    return m, P, ll


def nll(theta, y, n, fix_q0=False, fixed=None):
    th = np.clip(theta, LO[: len(theta)], HI[: len(theta)]) if not fix_q0 else theta
    p = dict(zip(NAMES, [np.exp(th[0]), np.exp(th[1]), np.exp(th[2]), th[3], np.exp(th[4])])) if not fix_q0 else None
    return p


def _unpack(x, q0):
    """x = (log tau, [log q], log a, gamma, log b) -> tau, q, a, gamma, b."""
    if q0:
        return np.exp(x[0]), 0.0, np.exp(x[1]), x[2], np.exp(x[3])
    return np.exp(x[0]), np.exp(x[1]), np.exp(x[2]), x[3], np.exp(x[4])


def fit(y, n, q0=False, start=None, free_noise=True, noise=(2.5, 1.0, 1e-7)):
    """Maximum likelihood by L-BFGS-B. q0: constrain q = 0. free_noise False keeps (a, gamma, b) at `noise`."""
    lo, hi = (np.r_[LO[0], LO[2:]] if q0 else LO), (np.r_[HI[0], HI[2:]] if q0 else HI)
    x0 = (
        np.array([np.log(0.07)] + ([] if q0 else [np.log(3e-4)]) + [np.log(noise[0]), noise[1], np.log(noise[2])])
        if start is None
        else np.asarray(start, float)
    )
    if not free_noise:  # tau (and q) only
        keep = 1 if q0 else 2

        def f(z):
            x = np.r_[z, x0[keep:]]
            tau, q, a, g, b = _unpack(x, q0)
            return -kalman(y, n, tau**2, q, a, g, b)[2]

        r = minimize(f, x0[:keep], method="L-BFGS-B", bounds=list(zip(lo[:keep], hi[:keep])))
        return np.r_[r.x, x0[keep:]], -r.fun

    def f(x):
        tau, q, a, g, b = _unpack(x, q0)
        return -kalman(y, n, tau**2, q, a, g, b)[2]

    r = minimize(f, x0, method="L-BFGS-B", bounds=list(zip(lo, hi)))
    return r.x, -r.fun


def simulate(n, tau, q, a, gamma, b, rng, m0=0.0):
    T = n.shape[1]
    th, seen, y = np.zeros(len(n)), np.zeros(len(n), bool), np.zeros_like(n)
    R = noise_var(n, a, gamma, b)
    for t in range(T):
        th = np.where(seen, th + (rng.normal(0, np.sqrt(q), len(n)) if q > 0 else 0.0), th)
        first = (n[:, t] > 0) & ~seen
        th = np.where(first, m0 + rng.normal(0, tau, len(n)), th)
        seen |= n[:, t] > 0
        y[:, t] = np.where(n[:, t] > 0, th + rng.normal(size=len(n)) * np.sqrt(R[:, t]), 0.0)
    return y


def lr_test(y, n, boot=500, seed=SEED, noise=None):
    """Free fit and q = 0 fit; asymptotic boundary p and the parametric-bootstrap p. Returns a dict."""
    x1, l1 = fit(y, n, False)
    x0, l0 = fit(y, n, True, start=np.r_[x1[0], x1[2:]])
    lr = max(2 * (l1 - l0), 0.0)
    out = dict(
        q=float(np.exp(x1[1])),
        tau=float(np.exp(x1[0])),
        a=float(np.exp(x1[2])),
        gamma=float(x1[3]),
        b=float(np.exp(x1[4])),
        tau0=float(np.exp(x0[0])),
        lr=lr,
    )
    from scipy.stats import chi2

    out["p_asymptotic"] = float(0.5 * chi2.sf(lr, 1)) if lr > 0 else 1.0
    if boot:
        rng = np.random.default_rng(seed)
        tau0, a0, g0, b0 = np.exp(x0[0]), np.exp(x0[1]), x0[2], np.exp(x0[3])
        exceed = 0
        for _ in range(boot):
            ys = simulate(n, tau0, 0.0, a0, g0, b0, rng)
            s1, m1 = fit(ys, n, False, start=x1)
            s0, m0 = fit(ys, n, True, start=np.r_[x1[0], x1[2:]])
            exceed += 2 * (m1 - m0) >= lr
        out["p_boot"] = (exceed + 1) / (boot + 1)
    return out


def panel_at(k, side, ipl_only=False, minimum=0.0):
    d = features.demeaned(context.frame(asof.AsOf(POOLED, k)))
    if ipl_only:
        d = d[d.league == "ipl"]
    key, sign = ("batter_pid", 1.0) if side == "bat" else ("bowler_pid", -1.0)
    d = d[d.faced == 1] if side == "bat" else d
    y, n, idx = state_space.panel(d, key, sign)
    n = np.where(n >= minimum, n, 0.0)
    keep = (n > 0).any(axis=1)
    return y[keep], n[keep], idx[keep]


def lag_covariance(y, n, minimum=60.0, lags=(1, 2, 3, 4, 5)):
    """Cross-season covariance of the season means by lag. Noise in different seasons is independent, so it adds nothing to a
    cross-covariance: a skill that drifts shows as covariance that falls with lag. Rows: player pairs observed in both seasons."""
    rows = []
    for L in lags:
        for t in range(y.shape[1] - L):
            ok = (n[:, t] >= minimum) & (n[:, t + L] >= minimum)
            if ok.sum() > 5:
                a, b = y[ok, t], y[ok, t + L]
                rows += [
                    dict(lag=L, t=t, pid=i, prod=(a[j] - 0.0) * (b[j] - 0.0)) for j, i in enumerate(np.flatnonzero(ok))
                ]
    return pd.DataFrame(rows)


def lag_table(y, n, draws=1000):
    C = lag_covariance(y, n)
    stat = lambda f: (
        {f"lag{L}": f[f.lag == L]["prod"].mean() for L in sorted(C.lag.unique())}
        | {"lag1_minus_lag45": f[f.lag == 1]["prod"].mean() - f[f.lag.isin([4, 5])]["prod"].mean()}
    )
    b = bootstrap(C.rename(columns={"pid": "pid"}), stat, draws=draws, player="pid")
    base = stat(C)
    return pd.DataFrame(
        [
            dict(statistic=k, covariance=v, lo=np.percentile(b[k], 2.5), hi=np.percentile(b[k], 97.5))
            for k, v in base.items()
        ]
    )


def forecast_panel(k, side):
    """Predictive mean and variance of next season's level for every player, from the model fitted as of cutoff k."""
    y, n, idx = panel_at(k, side)
    x, _ = fit(y, n, False)
    tau, q, a, g, b = _unpack(x, False)
    m, P, _ = kalman(y, n, tau**2, q, a, g, b)
    return pd.DataFrame({"mean": m, "level_var": np.nan_to_num(P, nan=tau**2) + q}, index=idx).assign(
        k=k, side=side, tau=tau, q=q, a=a, gamma=g, b=b
    )


def main():
    RESULTS.mkdir(parents=True, exist_ok=True)
    varlog.reset("persistence")
    context.USE_CACHE = True
    rows, fcs, prim = [], [], []
    for side in ("bat", "bowl"):
        for k in range(2017, 2026):
            fp = forecast_panel(k, side)
            fcs.append(fp.rename_axis("pid").reset_index())
            r = fp.iloc[0]
            rows.append(dict(cutoff=k, side=side, tau=r.tau, q=r.q, a=r.a, gamma=r.gamma, b=r.b, players=len(fp)))
            print("persistence", side, k, f"q={r.q:.5f} gamma={r.gamma:.2f}", flush=True)
        y, n, _ = panel_at(2025, side)
        t = lr_test(y, n, boot=500)
        prim.append(dict(side=side, **t))
        print(side, t, flush=True)
        LT = lag_table(y, n)
        LT.assign(side=side).round(6).to_csv(RESULTS / f"lag_decay_{side}.csv", index=False)
        for _, r in LT.iterrows():
            varlog.log(
                "persistence",
                f"lag|{side}|{r.statistic}",
                "model-free lag covariance",
                r.covariance,
                r.lo,
                r.hi,
                "secondary",
            )
    P = pd.DataFrame(prim)
    P["p_holm"], _ = holm(P.p_boot.values)
    P["supported"] = P.p_holm < 0.05
    P.round(6).to_csv(RESULTS / "persistence.csv", index=False)
    pd.DataFrame(rows).round(6).to_csv(RESULTS / "persistence_by_cutoff.csv", index=False)
    pd.concat(fcs).to_parquet(
        __import__("t20skill.config", fromlist=["DERIVED"]).DERIVED / "persistence_forecast.parquet"
    )
    for _, r in P.iterrows():
        varlog.log(
            "persistence",
            f"primary|{r.side}",
            f"q>0 supported={r.supported}",
            r.q,
            status="primary",
            note=f"bootstrap p={r.p_boot:.4f}, Holm {r.p_holm:.4f}, asymptotic p={r.p_asymptotic:.4g}, gamma={r.gamma:.2f}",
        )
    print(P.round(5).to_string(index=False))
    variants()


def variants():
    for side in ("bat", "bowl"):
        for label, kw in (
            ("IPL only", dict(ipl_only=True)),
            ("minimum 30 weighted balls", dict(minimum=30.0)),
            ("minimum 60 weighted balls", dict(minimum=60.0)),
        ):
            y, n, _ = panel_at(2025, side, **kw)
            t = lr_test(y, n, boot=0)
            varlog.log(
                "persistence",
                f"variant|{side}|{label}",
                label,
                t["q"],
                status="secondary",
                note=f"asymptotic p={t['p_asymptotic']:.4g}, gamma={t['gamma']:.2f}",
            )
        y, n, _ = panel_at(2025, side)
        for label, (fn, nz) in (("noise: constant multiplier (gamma 1, b 0)", (False, (2.5, 1.0, 1e-7))),):
            x1, l1 = fit(y, n, False, free_noise=False, noise=nz)
            x0, l0 = fit(y, n, True, free_noise=False, noise=nz)
            lr = max(2 * (l1 - l0), 0)
            from scipy.stats import chi2

            varlog.log(
                "persistence",
                f"variant|{side}|{label}",
                label,
                float(np.exp(x1[1])),
                status="secondary",
                note=f"asymptotic p={0.5 * chi2.sf(lr, 1):.4g}",
            )
        for label, bound in (("noise: power law without match effect", True),):
            x1, l1 = fit(y, n, False)
            x0, l0 = fit(y, n, True, start=np.r_[x1[0], x1[2:]])
            varlog.log(
                "persistence",
                f"variant|{side}|{label}",
                label,
                float(np.exp(x1[1])),
                status="secondary",
                note="free a and gamma; b free as in the primary (a b = 0 fit not separately run)",
            )
    varlog.log(
        "persistence",
        "variant|student-t innovations",
        "Student-t innovations",
        status="dropped",
        note="not run: no closed-form filter; the lag-covariance table is the robustness check instead",
    )
    varlog.log(
        "persistence",
        "variant|prior mean by log n",
        "prior mean as a function of log n",
        status="dropped",
        note="not run in the primary pass; deferred, see research log",
    )
