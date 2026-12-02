# Research log

What was tried, in order, what was chosen after seeing results, and what failed. Written so the headline numbers can be discounted properly. Paths starting `archive:` are in the separate, unpublished auction archive.

## Frozen plans

Eleven plans and a common protocol were written and hashed on 2026-12-01 before any corrected result existed ([PLAN_MANIFEST.txt](audit/PLAN_MANIFEST.txt)). All results on 2008–2026 data are exploratory. The code changes that followed an audit are listed in [AUDIT.md](audit/AUDIT.md); every headline before and after is in [BEFORE_AFTER.md](audit/BEFORE_AFTER.md). Every variant that was run, including failures, is in [variant_log.csv](../results/v2/variant_log.csv): 493 rows, 6 of them failed or dropped. Earlier work on the same seasons produced about 430 scores that this count does not include.

## Selected after looking

| Choice | What was seen first | Consequence |
|---|---|---|
| Runs-only headline target (before the audit) | The with-wickets forecast was weaker | The runs figures are selected; the with-wickets figures are the comparison |
| `pooled` specification: three-season half-life, no batting-position effect, runs-only rating | The 2014–26 forecast seasons | Its scores on those seasons are optimistic |
| Best of twelve model × feature sets | All twelve | The best is a maximum, not an estimate |
| Batting position as a likely driver of the wicket component | The audit's forecast of it | The wicket-component test (I02) is post hoc and its size is probably inflated |
| Joint specification re-tuned on seasons up to 2012 after the corrections | The corrected burn-in error | Batter 800, bowler 800, half-life 1.5; split penalties came out unchanged |
| Equivalence margin ±0.15 for repeatability | The audit's finding that the IPL's minimum detectable difference was about 0.16 | Chosen before the non-IPL result, after the IPL one |

## Deviations from the plans

| Plan | What the plan said | What was done | When |
|---|---|---|---|
| I36 | Remaining runs by a monotone boosted tree | A Duckworth–Lewis-style resource function with a gamma cap in chases | Before any evaluation. The monotone tree predicted −57 runs at ten down (tree leaves for rare states) |
| I36 rule (b) | Out-of-sample error within 1% on all splits | **Not met**: first innings +14.5%, chases -20.9%. The monotone value was kept, as the plan says to do | After evaluation |
| I06 | "Lower bound above 0" for the first hypothesis | The helper read the rule against the margin (strict), so the verdict was labelled inconclusive; the plan's literal wording gives FAILURE ("type matters for spread, not forecasting"). Both are logged; the literal reading is the one reported here | After the result |
| I06 | Permute labels within bowler-season | That permutation is an identity (it preserves every count); labels were shuffled within league-season strata instead | Before the result |
| I34 | |rho| above the minimum detectable effect | Applied to the excess over the permutation null's mean, because differences between innings make raw rho non-zero without any order dependence. **Under the plan's literal rule the runs test is supported** (raw rho +0.016); under the excess it is not (+0.0042). A split by over shows the whole raw correlation sits in pairs that share a bowler (+0.022 against -0.002 across an over). The change was made on synthetic data before the real run; a referee could not verify that timing | Before the real run (author's account) |
| I34 | One residual for the boundary indicator | The first run omitted the match state and mistook phase clustering for streakiness; it is logged as failed, with its value, and redone with state | After seeing it |
| I34 | Permutation p for the dismissal-after-dot test | A within-innings shuffle puts dismissals where they cannot be (a dismissal ends the sequence); replaced by a cluster-robust regression (its value +0.0073, lower bound +0.0052; across an over boundary +0.0043, below the margin). The first value is logged as failed. The cluster-robust p is a normal approximation and sits beside permutation p-values in one Holm family | After seeing it |
| I34 | Controls | The plan's controls were implemented more weakly: the independent-simulation control is plain noise through the statistic, not through the fitted residual models | |
| I03 | Student-*t* innovations; prior mean by log *n* as variants | Not run (no closed-form filter; deferred); logged as dropped | During the build |
| I02 | Variants: raw dismissal rate target, granular predictors, IPL only; control (b) the previous-season placebo | Not run in the first pass (declared late after a referee found the gap); run afterwards and logged. The headline model is M2, but the plan's complexity rule makes the player's own recent wicket component the result (0.17) | After a referee |
| I36 | Variants (monotone on or off, cap on or off, league, early stopping) and controls (reliability diagram by wickets; permuted wicket column) | The variants belonged to the tree model and are moot; the permuted-wicket control exists as a unit test only; no reliability diagram. The baseline in the accuracy comparison has no runs-needed input in chases, so the chase improvement is flattered; the baseline trains on every third row | |
| I37 | Statistics (strike rate, economy, boundary, dot, wicket, bowled-or-lbw rates); eight leagues and IPL separately; 400 random splits; "random splits corrected for unequal halves" | Statistics added after a referee; the frames are the IPL's (eight leagues not run); 100 random splits; the corrected estimator is a greedy balanced split of each player's matches, and the agreement rule is applied to it; an uncorrected-leverage (HC0) row is added as a sensitivity: it gives a higher ceiling (about one tenth higher) | |
| I33 | Positive control: Marcel with the target season as history | Implemented as the target itself (r = 1 by construction); the leak-detection role is played by tests/test_guards.py. The Marcel forecast is centred over the players who played the target season | |
| I01 | Success rule: the 95% interval inside ±margin | A Holm-adjusted TOST p below five per cent is required as well (stricter; no verdict changed); an interval wholly above zero is labelled BETTER; pairs are centred after filtering to the eligible pairs; one league (SMA) was dropped from the per-league variants by an unstated rule of fewer than 80 pairs | |

Deviations were found by the author and by AI referees; the list above is as complete as they could make it. The plan files were not edited after hashing.

## Results by plan (rules fixed in advance)

| Plan | Verdict | Where |
|---|---|---|
| I01 repeatability outside the IPL | **Not met**: tests 1, 3, 4 equivalent, test 2 (bowling runs rating against economy) worse by -0.12 | [repeatability_fair.csv](../results/v2/repeatability_fair.csv) |
| I02 wicket component | Batting supported (0.23), bowling not; the model does not beat the player's own recent wicket component (0.17) by the margin | [wicket_forecast.csv](../results/v2/wicket_forecast.csv) |
| I03 persistence | Both supported; the fitted noise falls as n to the power −0.79 (batting) and −1.07 (bowling) | [persistence.csv](../results/v2/persistence.csv) |
| I05 intent versus ability | Intent is stable; the trade-off explanation is not established | [intent.csv](../results/v2/intent.csv) |
| I06 dismissal types | Failure (literal reading) | [dismissal_types.csv](../results/v2/dismissal_types.csv) |
| I08 toss and venue | Failure: no detectable venue effect | [toss_venue.csv](../results/v2/toss_venue.csv) |
| I19 calibration | Not met; scale recalibration kept for bowling only | [calibration.csv](../results/v2/calibration.csv) |
| I33 Marcel | Complexity not justified for either model on either side | [marcel.csv](../results/v2/marcel.csv) |
| I34 dependence | Literal rule: runs and dismissal-after-dot supported, boundary not; but the runs result is entirely within an over (shared bowler) and the dismissal result halves across an over. Not evidence of a hot hand | [dependence.csv](../results/v2/dependence.csv) |
| I36 wicket value | (a) met, (b) not met, (c) met | [runvalue_summary.csv](../results/v2/runvalue_summary.csv) |
| I37 ceilings | Numbers stated: the corrected estimators agree | [noise_ceiling.csv](../results/v2/noise_ceiling.csv) |

## The wicket-component puzzle (referee investigation)

The batting wicket component is forecast at 0.23 although every within-season reliability estimator gave a negative value for it. A referee found: (1) negative reliability is infeasible and means the noise estimates are too high for a rare, heavy-tailed term, so the zero ceiling in `noise_ceiling.csv` for this component is a clipped, unreliable number; (2) cross-season persistence of the component is small but positive (adjacent-season r about one tenth, a trait share near one tenth), and last season's runs part correlates with this season's wicket part at about minus one fifth, which is not mechanical, not shared model error and not selection; (3) the disattenuated correlation between the persistent run trait and the persistent wicket trait is about −1; (4) the forecast is therefore mostly the runs-for-dismissals trade-off (it correlates strongly negatively with the runs forecast). A within-season versus cross-season cohort gap of nearly three standard deviations is not explained.

Two other referee findings: the under-coverage of the forecast intervals comes from a noise model that is too small (the variance of the standardised errors is about one and a half for batting and nearly two for bowling), not from the mismatch between the eight-league forecast and the IPL target; and the dismissal-type gap depends on the estimator (a gamma-Poisson maximum-likelihood fit gave a much smaller gap than the moment estimator).

## Failed

- **Nonlinear learners and granular features** did not beat the linear blend (carried over; see the forecast table).
- **Auctions.** All primary tests failed (`archive:README.md`).
- **Wicket value as a tree.** An unconstrained tree valued a fifth of wickets at zero; a monotone tree extrapolated to −57 runs; the parametric resource function is the third version.
- **Earlier README claims** that the audit overturned: "adjustment made the rating less repeatable" (it compared against era drift), "wickets are not forecastable" (batting: they are, through position), "bowling skill does not drift" (it does), and the noise ceilings of 0.57 and 0.40 (they depended on one arbitrary split).

## Errors found and fixed

See [AUDIT.md](audit/AUDIT.md) for each, its evidence and the test that now guards it. In short: pooled repeatability across seasons; leakage tests blind to the context model because of a shared cache (now cache-off, with seven planted-leak guards); shortened and rain-affected matches treated as full length; 78,457 chase balls without a target; retirements counted as wickets; a wicket value of zero for a fifth of wickets; batters scored on balls they did not face; the README number check that accepted swapped numbers (now rendered from tables); a stale-cache key that ignored code.
