"""I19 (interval calibration), I02 (prospective wicket-component test), I34 (within-innings dependence), I01 (non-IPL leagues only)."""
import numpy as np, pandas as pd
from scipy.stats import norm, binom
from t20skill import asof, context
from t20skill.config import SPLIT
rng = np.random.default_rng(4)
print("I19: power of a two-sided binomial test (alpha .05) that an 80% predictive interval has the right coverage")
for n in (714, 1467):
    row = []
    for k in (1.1, 1.15, 1.2, 1.3):                      # true predictive SD = k x the model's
        cov = 2 * norm.cdf(norm.ppf(.9) / k) - 1; lo, hi = binom.ppf([.025, .975], n, .8)
        pw = binom.cdf(lo - 1, n, cov) + 1 - binom.cdf(hi, n, cov); row.append(f"SD x{k}: coverage {cov:.3f}, power {pw:.2f}")
    print(f"  n={n}: " + " | ".join(row))
print("I02: prospective one-sided test (alpha .05) that the batting wicket-component forecast has r>0; true r = .19")
for label, n in (("IPL 2027 only", 80), ("IPL + other leagues, one season each (about)", 500)):
    se = (1 - .19 ** 2) / np.sqrt(n); print(f"  {label}: n={n}, SE(r)={se:.3f}, power {norm.cdf(.19 / se - norm.ppf(.95)):.2f}")
context.fit = lambda *a, **k: (_ for _ in ()).throw(SystemExit("miss"))
df = context.frame(asof.AsOf(SPLIT, 2026)); df = df[df.faced == 1].sort_values(["match_id", "innings", "over", "ball_idx"])
e = (df.xr - df.xr.mean()).values; g = pd.factorize(df.match_id.astype(str) + "_" + df.innings.astype(str) + "_" + df.batter_pid)[0]
same = g[1:] == g[:-1]; ok = np.flatnonzero(same)
order = np.argsort(g, kind="stable"); e_s, g_s = e[order], g[order]
bounds = np.r_[0, np.flatnonzero(np.diff(g_s)) + 1, len(g_s)]
null = []
for _ in range(60):
    x = e_s.copy()
    for a, b in zip(bounds[:-1], bounds[1:]):
        if b - a > 1: x[a:b] = rng.permutation(x[a:b])
    p = (g_s[1:] == g_s[:-1]); null.append((x[1:][p] * x[:-1][p]).sum() / (x ** 2).sum())
print(f"I34 within-innings dependence: {int(same.sum()):,} consecutive same-batter ball pairs (IPL); permutation SD of the lag-1 autocorrelation {np.std(null):.4f}; MDE {2.8 * np.std(null):.4f}")
# I01 without the IPL
for label, n in (("non-IPL leagues only (1,192 pairs, 1,3xx bowling)", 1192),):
    se = 0.057 * np.sqrt(585 / n)
    for margin in (0.10, 0.15):
        print(f"I01 {label}: SE {se:.3f}, MDE {2.8 * se:.3f}; TOST power at true diff 0, margin {margin}: {max(0, 2 * norm.cdf(margin / se - norm.ppf(.95)) - 1):.2f}")
