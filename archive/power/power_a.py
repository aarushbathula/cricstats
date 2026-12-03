"""Power for T1 (equivalence of repeatability) and T2 (drift). Noise structures from real data; effect sizes are grids, not estimates."""
import sys, time, numpy as np, pandas as pd
from scipy.optimize import minimize
from scipy.stats import norm
from t20skill import asof, context, features, state_space
from t20skill.config import POOLED
rng = np.random.default_rng(1)

def t1():
    se585 = 0.057                                  # bootstrap SE of (full rating - raw statistic) in the audit, 585 pairs
    print("T1: SE scaled as 1/sqrt(n) from 0.057 at 585 pairs; two-sided alpha .05, power .80")
    for label, n in (("IPL only", 585), ("IPL + 2027 season (about +80)", 665), ("all leagues, pairs summed", 1777)):
        se = se585 * np.sqrt(585 / n); mde = (norm.ppf(.975) + norm.ppf(.8)) * se
        for margin in (0.10, 0.15):
            # TOST power when the true difference is 0 (equivalence margin = margin)
            p0 = max(0, 2 * norm.cdf(margin / se - norm.ppf(.95)) - 1)
            p5 = max(0, norm.cdf((margin - 0.05) / se - norm.ppf(.95)) - norm.cdf(-(margin + 0.05) / se + norm.ppf(.95)))
            print(f"  {label:32s} n={n:5d} SE={se:.3f} MDE(diff)={mde:.3f} | TOST power margin {margin:.2f}: true diff 0 -> {p0:.2f}, true diff 0.05 -> {p5:.2f}")

def lr_fit(y, n, s2):
    ll = lambda tau, q: state_space.kalman(y, n, s2, tau ** 2, q)[2]
    free = minimize(lambda p: -ll(np.exp(p[0]), np.exp(p[1])), [np.log(.07), np.log(3e-4)], method="Nelder-Mead", options=dict(xatol=1e-3, fatol=1e-3, maxiter=120))
    null = minimize(lambda p: -ll(np.exp(p[0]), 0.0), [np.log(.07)], method="Nelder-Mead", options=dict(xatol=1e-3, fatol=1e-3))
    return max(2 * (null.fun - free.fun), 0.0), float(np.exp(free.x[1]))

def t2(reps=60):
    d = features.demeaned(context.frame(asof.AsOf(POOLED, 2025)))
    s2 = float(np.average(d.xr ** 2, weights=d.w))
    print(f"T2: panel from the eight-league window, s2={s2:.2f}; LR test of q=0 with boundary-corrected p<.05 (LR>2.71); {reps} reps")
    for side, key, sign, tau, qs in (("bat", "batter_pid", 1.0, .072, (0, 3e-4, 6e-4, 1e-3)), ("bowl", "bowler_pid", -1.0, .059, (0, 1e-4, 2e-4, 5e-4, 1e-3))):
        _, n, _ = state_space.panel(d, key, sign)
        T = n.shape[1]
        for c in (1.0, 1.3):                       # true noise multiplier; the model always assumes 1
            row = []
            for q in qs:
                rej = 0; qh = []
                for _ in range(reps):
                    th = np.zeros(n.shape[0]); seen = np.zeros(n.shape[0], bool); y = np.zeros_like(n)
                    for t in range(T):
                        step = rng.normal(0, np.sqrt(q), n.shape[0]) if q > 0 else 0
                        th = np.where(seen, th + step, th); first = (n[:, t] > 0) & ~seen
                        th = np.where(first, rng.normal(0, tau, n.shape[0]), th); seen |= n[:, t] > 0
                        y[:, t] = np.where(n[:, t] > 0, th + rng.normal(0, 1, n.shape[0]) * np.sqrt(c * s2 / np.maximum(n[:, t], 1e-9)), 0)
                    lr, qhat = lr_fit(y, n, s2); rej += lr > 2.71; qh.append(qhat)
                row.append(f"q={q:g}: {rej / reps:.2f}")
            print(f"  {side} tau={tau} true noise x{c}: rejection rate  " + " | ".join(row), flush=True)

if __name__ == "__main__":
    import warnings; warnings.filterwarnings("ignore")
    context.fit = lambda *a, **k: (_ for _ in ()).throw(SystemExit("cache miss"))
    t1(); t0 = time.time(); t2(int(sys.argv[1]) if len(sys.argv) > 1 else 60); print("seconds", round(time.time() - t0))
