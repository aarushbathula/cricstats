"""T2b: drift test when the noise multiplier c is a free parameter (null and alternative both fit c)."""
import sys, numpy as np
from scipy.optimize import minimize
from t20skill import asof, context, features, state_space
from t20skill.config import POOLED
rng = np.random.default_rng(2)
def lr_free_c(y, n, s2):
    nll = lambda tau, q, c: -state_space.kalman(y, n, s2 * c, tau ** 2, q)[2]
    o = dict(xatol=2e-3, fatol=2e-3, maxiter=200)
    a = minimize(lambda p: nll(np.exp(p[0]), np.exp(p[1]), np.exp(p[2])), [np.log(.07), np.log(3e-4), 0.0], method="Nelder-Mead", options=o)
    b = minimize(lambda p: nll(np.exp(p[0]), 0.0, np.exp(p[1])), [np.log(.07), 0.0], method="Nelder-Mead", options=o)
    return max(2 * (b.fun - a.fun), 0.0)
def sim(n, tau, q, c, s2):
    T = n.shape[1]; th = np.zeros(n.shape[0]); seen = np.zeros(n.shape[0], bool); y = np.zeros_like(n)
    for t in range(T):
        th = np.where(seen, th + (rng.normal(0, np.sqrt(q), n.shape[0]) if q > 0 else 0), th)
        first = (n[:, t] > 0) & ~seen; th = np.where(first, rng.normal(0, tau, n.shape[0]), th); seen |= n[:, t] > 0
        y[:, t] = np.where(n[:, t] > 0, th + rng.normal(0, 1, n.shape[0]) * np.sqrt(c * s2 / np.maximum(n[:, t], 1e-9)), 0)
    return y
if __name__ == "__main__":
    import warnings; warnings.filterwarnings("ignore")
    context.fit = lambda *a, **k: (_ for _ in ()).throw(SystemExit("miss"))
    reps = int(sys.argv[1]); d = features.demeaned(context.frame(asof.AsOf(POOLED, 2025))); s2 = float(np.average(d.xr ** 2, weights=d.w))
    print(f"T2b: free noise multiplier; true c=1.3; reject if LR>2.71 (two extra parameters under the alternative are q only); {reps} reps")
    for side, key, sign, tau, qs in (("bat", "batter_pid", 1.0, .072, (0, 3e-4, 1e-3)), ("bowl", "bowler_pid", -1.0, .059, (0, 1e-4, 2e-4, 5e-4, 1e-3))):
        _, n, _ = state_space.panel(d, key, sign)
        print(f"  {side} tau={tau}: " + " | ".join(f"q={q:g}: {np.mean([lr_free_c(sim(n, tau, q, 1.3, s2), n, s2) > 2.71 for _ in range(reps)]):.2f}" for q in qs), flush=True)
