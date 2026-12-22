# How predictable is T20 cricket skill? A technical note

*Exploratory analysis of 2008–2026 ball-by-ball data from eight men's T20 competitions. Code, plans and every logged variant are in the repository; figures and numbers in this note are rendered from `results/v2`.*

## Abstract

I rate players ball by ball relative to the match state and ask how much of that rating carries over to the next season. A perfect forecast of runs-based skill would correlate about 0.58 with a batter's season and 0.49 with a bowler's, if skill is constant within a season. Walk-forward forecasts reach 0.33 and 0.25 on runs, and none of the more elaborate models is distinguishable from a three-season weighted average (0.30 and 0.26). A fitted model finds that skill drifts slowly for both batters and bowlers, but a simpler check confirms it only for batters; forecast intervals from the fitted model are too narrow. An earlier version of this work reported that adjusting for context made ratings less repeatable, that wickets are not forecastable and that bowling skill does not drift; an audit found each of those to rest on a flaw in the comparison or the noise model, and this note reports the corrected results, including those that got worse. Every season has been examined, so all of it is exploratory.

## 1. Data and definitions

Cricsheet ball-by-ball JSON for the IPL, BBL, BPL, CPL, T20 Blast, PSL, SA20 and the Syed Mushtaq Ali Trophy (1,295,748 deliveries, 5,571 matches). A match is used only if it was decided without a rain method and played to full length; chases with no stated target get the first innings total plus one; retirements are not wickets. The corrected rules change the fitted matches from 5,319 to 5,225 and remove 78,457 chase balls that had no target. Seasons are windows between consecutive IPL auction days, so other competitions are assigned to the forecast they can inform.

The unit of analysis is a player-season with at least 60 balls faced or delivered in the target season (2017–2026). This conditions on being chosen to play: 74% of batters and 63% of bowlers with 60 balls in a season reach 60 in the next.

## 2. Method

**Context residual.** For each delivery, a boosted-tree model fitted as of the cutoff predicts the runs charged to the bowler R and the probability of a bowler-credited wicket W from the match state alone. The residual of a ball is x = (R − E[R | s]) − V(s)(W − E[W | s]), and xr = R − E[R | s] is its runs part. Whatever state-dependent V is used, E[x | s] = 0; V only sets the weight on wickets.

**The wicket value.** V(s) = U(b, w) − U(b, w+1) where U is the expected runs still to come. U is a resource function Z(b, w) = m · Z0_w (1 − exp(−b K_w / Z0_w)) fitted by least squares to first-innings states, with Z0_w and K_w non-increasing in wickets lost, zero at ten down, and in a chase U = E[min(Rem, need)] under a gamma distribution for the remaining runs. A tree-based version was tried first (an unconstrained tree valued a fifth of wickets at zero, a monotone one extrapolated to a negative value at ten down). Out of sample, the resource function's squared error differs from the unconstrained tree's by -0.05% in first innings and -22% in chases, which meets the pre-specified non-inferiority rule. It did not when first run: see section 4.

**Effects and shrinkage.** Batter and bowler effects come from one ridge regression with season-by-phase, venue and role terms (a ball the batter did not face carries no batter term); empirical-Bayes shrinkage is applied to raw rates. The ridge penalties were chosen on seasons up to 2012 and then fixed.

**Persistence.** For each player, θ_t = θ_{t−1} + η with η ~ N(0, q), and the season mean y_t = θ_t + ε_t with Var(ε_t) = a·n_t^(−γ) + b, n_t the weighted ball count. All five parameters are fitted by maximum likelihood; the test of q = 0 uses a likelihood-ratio statistic whose null distribution comes from 500 simulations of the fitted q = 0 model.

**Reliability and the ceiling.** A forecast independent of a season's noise cannot correlate with the season mean above √reliability. Reliability is estimated from random splits of each player's matches into halves of nearly equal balls, and from a match-cluster variance of the player-season mean; a simulation with a planted skill spread, match effect and ball noise shows both within three hundredths of the truth and the odd/even split used before five to ten hundredths low.

**Repeatability and equivalence.** The same player in the same competition in adjacent seasons, at least 120 balls in both; each sample is centred within competition and season; the difference in Pearson r between an adjusted and a raw measure has a two-way bootstrap interval; "equivalent" means the interval lies inside ±0.15.

A boosted-tree model of runs and wicket probabilities from the match state alone (never a player, team, venue or season) gives a context residual per ball: xr = R − E[R | state] for the runs part, and x = xr − V(W − E[W | state]) with the wicket value V. Player effects come from one crossed ridge regression, shrunk. V is the expected runs lost to a wicket from a Duckworth–Lewis-style resource function fitted to first innings, capped by the target in a chase (`docs/method.md` §3). Targets are season means of xr (`y_runs`), x (`y_full`) and their difference (`y_wk`), centred within season. Forecasts are walk-forward: the model for season *s* trains on seasons before *s*; settings are chosen on *s*−2 and *s*−1. Every history is read through a window that raises if any row is dated on or after the cutoff, which is the day of the IPL auction.

Uncertainty: intervals resample players and seasons together (2,000 draws); player-only intervals are reported in the tables. Eleven plans, fixed and hashed before the corrected results existed, name each hypothesis, margin and rule; 494 variants were logged.

## 3. Results

**Noise ceiling.** A season mean is skill plus match-level and ball-level noise. Two estimators that recover a planted truth  within three hundredths (balanced splits of each player's matches, and a match-cluster variance) agree: about 0.58 for batting (95% interval 0.39 to 0.68) and 0.49 for bowling (0.23 to 0.61). The odd/even split used before gives 0.56 and 0.37. Persistent within-season form would lower all of these; the data cannot detect form as large as the whole spread of skill.

| side | estimator | reliability | ceiling | ceiling_lo | ceiling_hi |
|---|---|---|---|---|---|
| Batting | odd_even | 0.31 | 0.56 |  |  |
| Batting | random | 0.31 | 0.56 | 0.48 | 0.62 |
| Batting | balanced | 0.34 | 0.58 | 0.52 | 0.64 |
| Batting | cluster | 0.34 | 0.58 | 0.39 | 0.68 |
| Batting | cluster_hc0 | 0.48 | 0.69 |  |  |
| Batting | jackknife | 0.25 | 0.50 | 0.16 | 0.63 |
| Bowling | odd_even | 0.14 | 0.37 |  |  |
| Bowling | random | 0.23 | 0.48 | 0.40 | 0.56 |
| Bowling | balanced | 0.23 | 0.48 | 0.40 | 0.55 |
| Bowling | cluster | 0.24 | 0.49 | 0.23 | 0.61 |
| Bowling | cluster_hc0 | 0.39 | 0.62 |  |  |
| Bowling | jackknife | 0.22 | 0.47 | 0.17 | 0.60 |

**Repeatability.** Adjacent-season correlations pooled across seasons credit raw statistics with league-wide drift. Removing it, the IPL's strike-rate repeatability falls from 0.46 to 0.34 and economy from 0.51 to 0.38. Outside the IPL, where nothing had been looked at, the context-adjusted runs rating differs from strike rate by +0.00 (-0.05 to +0.05, equivalent) and from economy by -0.12 (-0.19 to -0.06, worse). The pre-specified success rule required both to be equivalent or better; it was not met. Against a like-for-like unadjusted rating that also counts wickets the two sides differ by -0.00 and -0.03, both equivalent within ±0.15. Lower repeatability does not by itself show a worse rating: adjustment removes stable phase and role content.

| side | adjusted | raw | pairs | diff | lo | hi | label | p_tost_holm |
|---|---|---|---|---|---|---|---|---|
| bat | runs_residual | strike_rate | 1144 | +0.005 | -0.045 | +0.054 | EQUIVALENT | 0.002 |
| bowl | runs_residual | economy | 1329 | -0.123 | -0.189 | -0.060 | WORSE | 0.207 |
| bat | full_residual | raw_net | 1144 | -0.004 | -0.062 | +0.054 | EQUIVALENT | 0.002 |
| bowl | full_residual | raw_net | 1329 | -0.029 | -0.078 | +0.020 | EQUIVALENT | 0.002 |

![Adjusted minus raw repeatability, season-corrected](../figures/v2/repeatability.png)

**Forecasts.** On runs the linear blend reaches 0.33 (interval 0.18 to 0.46) for batting and 0.25 (0.10 to 0.38) for bowling; the drift model 0.32 and 0.30; a shrunk rate 0.24 and 0.22; the best of twelve larger models 0.36 and 0.27, a maximum rather than an estimate. A three-season weighted average with regression to the mean reaches 0.30 and 0.26. The paired differences from it are +0.03 and -0.01 for the blend and +0.02 and +0.04 for the drift model, all with intervals spanning zero, so complexity is not justified at the pre-specified margin of 0.03. With wickets the blend scores 0.12 and 0.16.

| target | side | predictor | n | r | lo | hi | lo_player | hi_player |
|---|---|---|---|---|---|---|---|---|
| y_runs | bat | runs_all | 699 | 0.242 | 0.096 | 0.372 | 0.147 | 0.328 |
| y_runs | bat | effect_pooled | 699 | 0.297 | 0.169 | 0.420 | 0.213 | 0.367 |
| y_runs | bat | ss_mean | 699 | 0.323 | 0.193 | 0.445 | 0.235 | 0.392 |
| y_runs | bat | linear_blend | 699 | 0.325 | 0.176 | 0.458 | 0.236 | 0.399 |
| y_runs | bowl | runs_all | 751 | 0.215 | 0.083 | 0.335 | 0.104 | 0.307 |
| y_runs | bowl | effect_pooled | 751 | 0.261 | 0.090 | 0.400 | 0.107 | 0.367 |
| y_runs | bowl | ss_mean | 751 | 0.302 | 0.151 | 0.420 | 0.162 | 0.393 |
| y_runs | bowl | linear_blend | 751 | 0.252 | 0.098 | 0.377 | 0.122 | 0.350 |
| y_wk | bat | runs_all | 699 | -0.083 | -0.217 | 0.048 | -0.168 | 0.005 |
| y_wk | bat | effect_pooled | 699 | -0.147 | -0.285 | -0.009 | -0.248 | -0.050 |
| y_wk | bat | ss_mean | 699 | -0.158 | -0.296 | -0.018 | -0.256 | -0.059 |
| y_wk | bat | linear_blend | 699 | 0.234 | 0.084 | 0.386 | 0.127 | 0.336 |
| y_wk | bowl | runs_all | 751 | 0.002 | -0.110 | 0.126 | -0.079 | 0.082 |
| y_wk | bowl | effect_pooled | 751 | -0.039 | -0.170 | 0.090 | -0.111 | 0.037 |
| y_wk | bowl | ss_mean | 751 | -0.017 | -0.124 | 0.097 | -0.080 | 0.047 |
| y_wk | bowl | linear_blend | 751 | -0.082 | -0.204 | 0.047 | -0.156 | -0.012 |
| y_full | bat | runs_all | 699 | 0.162 | 0.032 | 0.293 | 0.074 | 0.240 |
| y_full | bat | effect_pooled | 699 | 0.176 | 0.049 | 0.306 | 0.098 | 0.247 |
| y_full | bat | ss_mean | 699 | 0.192 | 0.064 | 0.323 | 0.116 | 0.263 |
| y_full | bat | linear_blend | 699 | 0.125 | -0.018 | 0.262 | 0.046 | 0.196 |
| y_full | bowl | runs_all | 751 | 0.170 | 0.052 | 0.285 | 0.068 | 0.252 |
| y_full | bowl | effect_pooled | 751 | 0.184 | 0.033 | 0.314 | 0.051 | 0.287 |
| y_full | bowl | ss_mean | 751 | 0.227 | 0.088 | 0.340 | 0.116 | 0.315 |
| y_full | bowl | linear_blend | 751 | 0.158 | 0.024 | 0.272 | 0.044 | 0.252 |

| target | side | model | r | diff_vs_marcel | diff_lo | diff_hi | justified |
|---|---|---|---|---|---|---|---|
| y_runs | bat | marcel | 0.300 |  |  |  |  |
| y_runs | bat | linear_blend | 0.325 | 0.026 | -0.074 | 0.135 | False |
| y_runs | bat | drift | 0.323 | 0.023 | -0.032 | 0.070 | False |
| y_runs | bowl | marcel | 0.260 |  |  |  |  |
| y_runs | bowl | linear_blend | 0.252 | -0.009 | -0.081 | 0.068 | False |
| y_runs | bowl | drift | 0.302 | 0.042 | -0.022 | 0.106 | False |
| y_wk | bat | marcel | 0.174 |  |  |  |  |
| y_wk | bat | linear_blend | 0.234 | 0.060 | -0.055 | 0.162 |  |
| y_wk | bat | drift | -0.158 | -0.332 | -0.590 | -0.100 |  |
| y_wk | bowl | marcel | 0.001 |  |  |  |  |
| y_wk | bowl | linear_blend | -0.082 | -0.083 | -0.249 | 0.081 |  |
| y_wk | bowl | drift | -0.017 | -0.018 | -0.194 | 0.147 |  |
| y_full | bat | marcel | 0.135 |  |  |  |  |
| y_full | bat | linear_blend | 0.125 | -0.010 | -0.148 | 0.137 |  |
| y_full | bat | drift | 0.192 | 0.057 | -0.030 | 0.153 |  |
| y_full | bowl | marcel | 0.153 |  |  |  |  |
| y_full | bowl | linear_blend | 0.158 | 0.005 | -0.080 | 0.091 |  |
| y_full | bowl | drift | 0.227 | 0.074 | -0.005 | 0.161 |  |

![Forecast correlation by model](../figures/v2/forecast.png)

**The wicket component.** For batting it is forecast at 0.23 (interval 0.08 to 0.39), which meets the plan's rule; its own recent history alone gives 0.17. For bowling there is no forecast (-0.08). An independent check found the persistent part of the component to be close to the mirror image of the persistent run-scoring trait (the disattenuated correlation between the two is near −1): the context model has no player term, so players who beat it on runs are also dismissed more than it expects. The batting forecast is therefore the runs-for-dismissals trade-off, not a separate dismissal skill. The within-season reliability estimators return negative values for this component, which is infeasible and means their noise estimates are too high for a rare, heavy-tailed term; they are not usable here.

**Persistence.** With the noise variance modelled as a·n^(−γ) + b and fitted, a local-level model gives yearly drift variance 0.00069 for batting and 0.00036 for bowling; a simulated-null likelihood-ratio test gives p = 0.002 on both (the floor of 500 draws). The fitted γ is 0.79 for batting, so noise falls more slowly than one over the ball count; for bowling it is 1.07.

A check that needs no noise model agrees for batters only. If skill drifts, seasons one apart should covary more than seasons four or five apart. The difference is +0.0030 for batting (+0.0015 to +0.0048) and +0.0008 for bowling (-0.0002 to +0.0019), which includes zero. The drift forecast in the tables above uses a simpler noise model, and for bowlers it chooses no drift in 6 of the 10 scored seasons. Bowling drift therefore rests on the likelihood-ratio test alone.

| side | q | tau | a | gamma | lr | p_boot | p_holm |
|---|---|---|---|---|---|---|---|
| bat | 0.00069 | 0.102 | 0.94 | 0.79 | 34.7 | 0.002 | 0.004 |
| bowl | 0.00036 | 0.061 | 2.79 | 1.07 | 24.8 | 0.002 | 0.004 |

**Calibration.** Predictive intervals from the state-space model contain 0.73 (batting) and 0.66 (bowling) of outcomes at a nominal 80%.

| side | level | coverage | lo | hi | n |
|---|---|---|---|---|---|
| bat | 0.50 | 0.436 | 0.364 | 0.507 | 638 |
| bat | 0.80 | 0.732 | 0.671 | 0.789 | 638 |
| bat | 0.90 | 0.846 | 0.796 | 0.895 | 638 |
| bowl | 0.50 | 0.384 | 0.319 | 0.446 | 679 |
| bowl | 0.80 | 0.660 | 0.600 | 0.712 | 679 |
| bowl | 0.90 | 0.772 | 0.718 | 0.822 | 679 |

**Other pre-specified tests.** Venue chase advantage: a venue spread of 0.03 logit (p = 0.46, 4,620 matches), no tracking by toss decisions established. Dismissal types: bowled-or-lbw spread exceeds caught spread by +0.09, but forecasts total wicket-taking worse (-0.09, -0.15 to -0.03). Between-ball dependence: +0.004 for runs and +0.002 for boundaries, below the 0.006 margin; after a dot ball +0.007, of which +0.004 survives a change of bowler. Intent (runs bought with dismissals) is a steadier trait than ability (0.39 versus 0.19), but its role in the runs/wicket trade-off is not established.

| hypothesis | rho | excess | lo | hi | p_holm | supported |
|---|---|---|---|---|---|---|
| runs | 0.0164 | 0.0042 | 0.0017 | 0.0066 | 0.0020 | False |
| boundary | 0.0101 | 0.0015 | -0.0008 | 0.0039 | 0.1820 | False |
| dismissal_after_dot | 0.0073 | 0.0073 | 0.0052 | 0.0095 | 0.0000 | True |

## 4. What the audit changed

The audit found: season-pooled repeatability; leakage tests that a shared model cache made blind to a leak in the context model; shortened and rain-affected matches treated as 20 overs; chases without a target; a wicket value of zero for one wicket in five; retirements counted as wickets; batters scored on balls they did not face; a README check that accepted swapped numbers. Each fix has a test that failed first; seven guard tests plant leaks and require the leakage checks to fail. Comparing before and after, the linear blend's correlations fell on both sides, and fell most with wickets. Not every model lost: 13 of 48 correlations rose, including the drift model's on runs.

A second review, in December 2026, tried to break the corrected version. It found no leak, but it did find:

- **A league with no history.** The wicket value scales runs by league. A league's first season had nothing to estimate its scale from, so the fit left an arbitrary value, and SA20 in 2023 was predicted at about twice its scoring. That alone made the first-innings fit look 15% worse than the tree and fail its rule. Such a league now gets a scale of one. The rule was therefore met only after a correction made with the failure in view. No player rating or forecast changes, because each is fitted on every league it rates.
- **Wides in the batting drift forecast.** It counts wides, which a batter does not face. The original is kept, because every other result here uses it; the 2027 test carries both. Without wides, its correlation on runs is 0.327 against 0.323 (difference +0.004, -0.008 to +0.019), and the two sets of forecasts correlate at 0.997. The phase, form and career rates in the larger models also count wides, and have not been corrected.
- **Statements stronger than their tables,** now reworded: that every forecast correlation fell, that there was no evidence of a hot hand, that bowling drift was settled, and that three in four of all players return the next season.

## 5. Limitations

All seasons have been examined; margins and some rules were fixed after the IPL was seen; the hash of the earlier plans has no outside timestamp. The sample conditions on being selected to play. The ceiling assumes constant skill within a season. League strength is identified only by players who moved, and forecasts for newcomers are weak. Fielding, bowling style, batting hand, age and prices are not in the data. Nothing here is causal.

## 6. A prospective test

The [2027 IPL plan](forward-test-2027.md) is frozen: a forecast for every player seen in a fitted match before the cutoff, the code that made them, the scored sample and the rule were published before the season. It will be scored once. The earlier hashed plans were never published, so this test does not rely on them.

## 7. Reproducibility

`make venv test` runs the tests on a synthetic world; `make all` regenerates `results/v2` from the raw files.
