"""Power for T3 (form), T5 (dismissal types), T6 (tandem), T7 (toss/venue), T8 (workload). Noise from real data, effects are grids."""
import collections, sys, numpy as np, pandas as pd
from t20skill import asof, context, ingest
from t20skill.config import RAW, SPLIT, POOLED
rng = np.random.default_rng(3)

def t3(reps=300):
    ip = asof.table("ipl"); ip = ip[ip.fit_ok & (ip.faced == 1)]
    pm = ip.groupby(["batter_pid", "season", "match_id"]).agg(b=("R", "size"), date=("date", "first")).reset_index().sort_values(["batter_pid", "season", "date"])
    pm["k"] = pm.groupby(["batter_pid", "season"]).cumcount(); pm["m"] = pm.groupby(["batter_pid", "season"]).k.transform("max") + 1
    pm = pm[(pm.m >= 8) & (pm.k < 20)]; ids = pd.factorize(pm.batter_pid.astype(str) + "_" + pm.season.astype(str))[0]
    L = 20; B = np.zeros((ids.max() + 1, L)); M = np.zeros_like(B, bool); B[ids, pm.k.values] = pm.b.values; M[ids, pm.k.values] = True
    sd = np.where(M, np.sqrt(2.4 / np.maximum(B, 1) + 0.012), 0)            # ball variance 2.4, match effect .012
    def stat(sf, phi):
        f = np.zeros_like(B); e = rng.normal(size=B.shape)
        f[:, 0] = sf * e[:, 0]
        for k in range(1, L): f[:, k] = phi * f[:, k - 1] + np.sqrt(1 - phi ** 2) * sf * e[:, k]
        y = (f + sd * rng.normal(size=B.shape)) * M
        y = (y - (y.sum(1, keepdims=True) / M.sum(1, keepdims=True))) * M
        near = (y[:, 1:] * y[:, :-1])[M[:, 1:] & M[:, :-1]].mean()
        far = np.mean([ (y[:, : L - l] * y[:, l:])[M[:, : L - l] & M[:, l:]].mean() for l in range(5, 12)])
        return near - far
    null = np.array([stat(0, .8) for _ in range(reps)]); thr = np.quantile(null, .95)
    print(f"T3 form: {ids.max() + 1} batter-seasons with >=8 matches; null sd of statistic {null.std():.2e}")
    for phi in (0.8, 0.5):
        print(f"  persistence phi={phi} per match: " + " | ".join(f"form sd {sf:.2f}: power {np.mean([stat(sf, phi) > thr for _ in range(reps)]):.2f}" for sf in (0.01, 0.02, 0.04, 0.06, 0.09)))

def cvhat(X, N):
    m = X.sum() / N.sum(); rate = X / N; tau2 = ((N * (rate - m) ** 2).sum() - (len(N) - 1) * m) / N.sum()
    return np.sqrt(max(tau2, 0)) / m

def t5(reps=400):
    balls = collections.Counter()
    for mid, j in ingest.read_folder(RAW / "cricsheet_json"):
        for inn in j["innings"]:
            if inn.get("super_over"): continue
            for ov in inn.get("overs", []):
                for dl in ov["deliveries"]:
                    if not dl.get("extras", {}).get("wides") and not dl.get("extras", {}).get("noballs"): balls[dl["bowler"]] += 1
    N = np.array([v for v in balls.values() if v >= 600], float); rc, rk = 0.012, 0.0333
    print(f"T5 dismissal types: {len(N)} IPL careers with >=600 legal balls, median {int(np.median(N))}")
    def draw(sc, sk):
        z1, z2 = rng.normal(size=len(N)), rng.normal(size=len(N))
        Xc = rng.poisson(N * rc * np.exp(sc * z1 - sc ** 2 / 2)); Xk = rng.poisson(N * rk * np.exp(sk * z2 - sk ** 2 / 2))
        return cvhat(Xc, N) - cvhat(Xk, N)
    null = np.array([draw(0.2, 0.2) for _ in range(reps)]); thr = np.quantile(null, .95)
    print(f"  null (both true CV .20): sd of CV difference {null.std():.3f}")
    for sc, sk in ((0.3, 0.2), (0.4, 0.2), (0.4, 0.1), (0.5, 0.1)):
        print(f"  true CV bowled+lbw {sc} vs caught {sk}: power {np.mean([draw(sc, sk) > thr for _ in range(reps)]):.2f}")

def t7(reps=2000):
    m = asof.table("matches"); mf = m[m.fit_ok]; d = asof.table("all_leagues"); f = d[d.fit_ok]
    ipl_n = mf.venue_c.value_counts(); ipl_n = ipl_n[ipl_n >= 10].values
    all_n = f.groupby(["league", "match_id"]).venue_c.first().reset_index().groupby(["league", "venue_c"]).size(); all_n = all_n[all_n >= 10].values
    print(f"T7 venue chase advantage: IPL venues with >=10 matches {len(ipl_n)} ({ipl_n.sum()} matches); all-league venues {len(all_n)} ({all_n.sum()} matches)")
    from scipy.stats import chi2
    def power(ns, su):
        rej = 0
        for _ in range(reps):
            p = 1 / (1 + np.exp(-rng.normal(0, su, len(ns)))); x = rng.binomial(ns, p); ph = x.sum() / ns.sum()
            Q = (((x - ns * ph) ** 2) / (ns * ph * (1 - ph))).sum(); rej += Q > chi2.ppf(.95, len(ns) - 1)
        return rej / reps
    for su in (0.1, 0.2, 0.3, 0.4):
        print(f"  venue sd of chase advantage {su:.1f} logit (about {25 * su:.0f} pp): power IPL {power(ipl_n, su):.2f}, all leagues {power(all_n, su):.2f}")

def t6(draws=15):
    out = {}
    for name, spec, k in (("IPL", SPLIT, 2026), ("eight leagues", POOLED, 2025)):
        df = context.frame(asof.AsOf(spec, k)); df = df[df.legal == 1] if False else df
        df = df.sort_values(["match_id", "innings", "over", "ball_idx"])
        ov = df.groupby(["match_id", "innings", "over"]).bowler_pid.first().reset_index()
        ov["prev"] = ov.groupby(["match_id", "innings"]).bowler_pid.shift(1)
        df = df.merge(ov[["match_id", "innings", "over", "prev"]], on=["match_id", "innings", "over"])
        df = df[df.prev.notna() & (df.prev != df.bowler_pid)]
        cl = pd.factorize(df.match_id.astype(str) + "_" + df.innings.astype(str))[0]; e = (df.xr - df.xr.mean()).values; ids = pd.factorize(df.prev)[0]
        ses = []
        for _ in range(draws):
            x = rng.normal(0, 0.05, ids.max() + 1)[ids]; x = x - x.mean(); b = (x * e).sum() / (x * x).sum()
            r = e - b * x; num = np.bincount(cl, weights=x * r); ses.append(np.sqrt((num ** 2).sum()) / (x * x).sum())
        out[name] = (len(df), np.mean(ses))
        print(f"T6 tandem: {name}: {len(df):,} balls, cluster-robust SE of the pass-through coefficient b = {np.mean(ses):.3f}; MDE (80% power) = {2.8 * np.mean(ses):.3f}")

def t8():
    df = context.frame(asof.AsOf(POOLED, 2025))
    g = df.groupby(["bowler_pid", "match_id"]).agg(date=("date", "first"), n=("xr", "size"), y=("xr", "mean")).reset_index().sort_values(["bowler_pid", "date"])
    g["d"] = g.date.values.astype("datetime64[D]").astype(int)
    prior = []
    for pid, h in g.groupby("bowler_pid", sort=False):
        d, n = h.d.values, h.n.values; prior.append(np.array([n[(d >= x - 4) & (d < x)].sum() for x in d]) / 6.0)
    g["w"] = np.concatenate(prior)
    yy = g.y - g.groupby("bowler_pid").y.transform("mean"); xx = g.w - g.groupby("bowler_pid").w.transform("mean")
    wt = g.n.values; b = (wt * xx * yy).sum() / (wt * xx * xx).sum(); r = yy - b * xx
    cl = pd.factorize(g.bowler_pid)[0]; num = np.bincount(cl, weights=wt * xx * r); se = np.sqrt((num ** 2).sum()) / (wt * xx * xx).sum()
    print(f"T8 workload: {len(g):,} bowler-matches, {int((g.w > 0).sum()):,} with bowling in the previous 4 days; SD of prior overs {xx.std():.2f}; SE of runs-per-ball per prior over = {se:.4f}; MDE = {2.8 * se:.4f} (per 10 prior overs {28 * se:.3f})")

if __name__ == "__main__":
    import warnings; warnings.filterwarnings("ignore")
    context.fit = lambda *a, **k: (_ for _ in ()).throw(SystemExit("miss"))
    for name in sys.argv[1:] or ["t3", "t5", "t7", "t6", "t8"]:
        globals()[name]()
