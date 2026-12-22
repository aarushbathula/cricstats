# Method

Notation: delivery *i*, batter *b*, bowler *w*, season *s*. "As of *k*" means deliveries up to season *k*, all dated before the cutoff for season *k*+1. All code is in `src/t20skill`; every step reads data through `AsOf`.

## 1. Data and rules
Cricsheet ball-by-ball JSON, eight men's 20-over competitions. A match is **fitted** if it has two regular innings, no rain method, a result (or a tie decided by a super over), and was played to full length (the first innings used 120 legal balls or lost ten wickets, and any stated target is for 20 overs). A chase with no stated target gets the first innings total plus one. Runs charged to the bowler are the batter's runs, wides and no-balls (not byes or leg byes). A wicket is credited to the bowler for bowled, lbw, caught, caught and bowled, stumped and hit wicket; every dismissal except retired hurt and retired not out costs the batting side a wicket. Super overs are dropped.

## 2. Cutoffs
The cutoff for season *s* is the day of that season's IPL auction (or the first match, before 2013). Other competitions play between the two, so this is stricter than the season start. A season at or after 2013 with no cutoff day is an error, not a fallback.

## 3. Context residual and the wicket value
Boosted trees, fitted as of *k* on the match state alone, predict runs charged *R* and the probability of a bowler-credited wicket *W*.

    xr = R − E[R | state]                       the runs part
    x  = xr − V · (W − E[W | state])            runs and wickets

The state is innings, over, ball, balls left, wickets lost, runs needed and required rate (and competition). The model never sees a player, team, venue or season. Early stopping is off, so the tree counts are the counts.

**Wicket value *V*.** V = U(b, w) − U(b, w+1) at the same balls left and runs needed, where U is the expected runs still to come. It is a Duckworth–Lewis-style resource function fitted by least squares on first-innings states:

    Z(b, w) = m_comp · Z0_w · (1 − exp(−b · K_w / Z0_w)),      Z0_w and K_w non-increasing in w,  Z(b, 10) = 0

where m_comp is one scale per competition, relative to the IPL. A competition with no first innings in the training data gets a scale of one.

So V is positive and the ninth wicket is worth the expected runs of the last pair. In a chase U = E[min(Rem, need)] with Rem gamma-distributed with mean Z and variance φZ, so no wicket costs more than the runs left to win. For any V that depends on the state only, E[x | state] = 0.

## 4. Player effects
    residual = season×phase + venue + role + α_b − γ_w + ε
estimated jointly by ridge. A bowler coefficient is signed so that positive is good for the bowler; a ball the batter did not face (a wide) carries no batter term. Penalties were chosen on 2008–2012 by forward chaining and then fixed. Ridge equals a Gaussian posterior mean only if penalty = σ²/τ², which is not imposed (the likelihood-implied batting penalty on runs is about four times smaller).

## 5. Persistence
    θ_t = θ_{t−1} + η, η ~ N(0, q);   y_t = θ_t + ε_t, Var(ε_t) = a·n_t^(−γ) + b;   θ_first ~ N(0, τ²)
with n the weighted balls. τ, q, a, γ, b are fitted by maximum likelihood. The test of q = 0 uses the likelihood-ratio statistic with its null distribution from 500 simulations from the fitted q = 0 model, because the noise model matters (the audit's finding).

A check without a noise model compares the covariance of a player's seasons one apart with that of seasons four or five apart; drift makes the first larger.

The `drift` forecast in §6 is a simpler version: Var(ε_t) = s²/n_t, with s² the variance of a single ball, and τ and q chosen from a grid at each cutoff. For batters it counts wides, which they do not face. `wides.py` scores it beside a version without them.

## 6. Forecast design
- **Sample:** players with at least 60 balls faced or delivered in the target season, 2017–2026. This conditions on being selected to play.
- **Targets:** `y_runs`, `y_full`, and the wicket component `y_wk = y_full − y_runs`, season means of xr and x from the context model fitted through the target season; centred within side × season. That fit sets the yardstick and never enters a predictor.
- **Predictors:** rates over three seasons, centred by league and season, shrunk; `split` and `pooled` effects; sizes; then phase splits, form and position; then drift.
- **Validation:** the model for *s* trains on seasons < *s*. Settings are picked on *s*−2 and *s*−1, each predicted from earlier data, then refit.
- **Scoring:** Pearson *r* after centring by side and season. Intervals resample players and seasons together (two-way bootstrap, 2,000 draws); player-only intervals are reported beside them. Differences are paired.
- **Baseline:** a three-season weighted average with regression to the mean. A model counts as better only if it beats it by 0.03 with the paired interval above zero.

## 7. Noise ceiling
A player-season mean = skill + match-level noise + ball-level noise. The ceiling on a forecast's correlation with it is √reliability. Reliability is estimated by splitting each player's matches into two halves of nearly equal balls (random order, mean over splits) and by a match-cluster variance (HC2) estimator; both recover a planted truth within 0.03, and the odd/even split used before runs 0.05 to 0.1 low. Persistent within-season form would make all of them too high; the data cannot rule that out.

## 8. Repeatability
Adjacent-season correlations pair the same player in the same competition. Each sample is centred within competition × season first: without that, league-wide drift counts as skill for raw statistics. The comparison is adjusted minus raw, paired, with equivalence declared if the two-way 95% interval lies inside ±0.15 (and a Holm-adjusted TOST *p* below 0.05).

## 9. The other analyses
Toss and venue: random-intercept logistic model (Gauss–Hermite quadrature), boundary-corrected likelihood ratio, leave-one-season-out advantage. Dismissal types: Poisson-mixture moment estimator of between-bowler spread. Wicket-value fit: squared error on each season's remaining runs against an unconstrained boosted tree, from models trained on earlier seasons, with a margin of 1%. Within-innings dependence: lag-1 correlation of state-adjusted residuals against a within-innings permutation null, excess over the null mean. Intent and ability: R + K and R − K of the runs and wicket parts. Calibration: Gaussian predictive distributions, coverage, log score, CRPS, rank intervals.
