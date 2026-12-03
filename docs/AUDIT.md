# Audit of cricstats, Phase 1 (1 December 2026)

A record of the code and README as they stood on 1 December 2026, before the fixes. Condensed afterwards: notes on the working setup and on matters outside this repository were removed, so some finding numbers are skipped. Line numbers, and scripts or outputs not linked here, belonged to that earlier state.

## Bottom line

I found no leak that changes a headline number. The problems are in **what the numbers are said to mean**. One README finding rests on an unfair comparison, two assert more than the evidence supports, one headline number is fragile, and the tests would not catch the kind of error the README says they guard against.

| README claim | Verdict | What I would say today |
|---|---|---|
| 1. Noise ceiling 0.57 bat, 0.40 bowl (0.00 to 0.55) | **Fragile** (C4) | Roughly 0.6 and 0.5, model-dependent and possibly optimistic. The 0.00 is an artefact. |
| 2. Adjustment made the rating less repeatable (0.168/0.257 vs 0.457/0.512) | **Overstated, partly wrong** (C1) | With season means removed it is 0.17/0.26 vs 0.34/0.39. The runs-only rating is level with the raw statistics. Most of the remaining gap comes from adding wickets. |
| 3. Runs forecastable; wickets are not | **Wrong for batting** (C2) | Runs forecast better than runs plus wickets. The wicket part alone is weakly forecastable for batters, not detectably for bowlers. |
| 4. Shrinkage does the work | **Under-supported** (M2) | No paired interval for the ablation; the blend beats shrunk raw runs when players alone are resampled. |
| 5. Batting skill drifts; bowling does not | **Not supported** (C3) | Batting drift is robust. Bowling drift is weaker and model-dependent, but cannot be ruled out. |
| Leakage is tested by attack | **Overstated** (C5) | Today's code looks leak-free; the tests would not show it if it stopped being so. |

## Evidence labels and who checked what

- **[V]** verified by running something. **[I]** inference from verified facts or code reading. **[G]** guess.
- **Me**: I ran it. **Auditor**: one of four AI subagents (data, leakage, maths, engineering). **Referee**: a separate AI subagent told to disprove the finding with its own code. None of this is human or peer review.
- Every critical finding went to a referee. Major and minor findings mostly did not; each says who checked it.

## Critical findings

Ranked by effect on conclusions.

### C1. Repeatability compares drifting raw statistics with centred ratings

[repeatability.py](../src/t20skill/repeatability.py). Checked by me, data and maths auditors, referee (**partly upheld**).

- [V] `table()` correlates (season *s*, season *s*+1) pairs pooled over 2008–2026 and removes no season mean. IPL runs per delivery were 1.17–1.37 in 2008–22 and 1.55 in 2026, so raw statistics earn correlation from league-wide drift. The ratings are centred within each sample and earn none.
- [V] This contradicts the README ("Correlations are within season") and [method.md](method.md). Only the forecasts had been fixed.

Adjacent seasons, `joint` specification, 585 batting and 549 bowling pairs:

| Metric | Bat pooled → within season | Bowl pooled → within season |
|---|---|---|
| Strike rate / economy | 0.457 → 0.335 | 0.512 → 0.386 |
| Shrunk strike rate / economy | 0.560 → 0.335 | 0.605 → 0.356 |
| Full rating | 0.168 → 0.165 | 0.257 → 0.257 |
| Runs-only rating | 0.384 → 0.390 | 0.387 → 0.392 |
| Unadjusted runs minus 4.73 × wickets | 0.347 → 0.234 | 0.335 → 0.219 |

| Within-season difference, 95% player bootstrap | Bat | Bowl |
|---|---|---|
| Full rating − raw, `joint` | −0.170 [−0.285, −0.063] | −0.129 [−0.254, −0.026] |
| Full rating − raw, `split` | −0.123 [−0.228, −0.020] | −0.083 [−0.216, +0.023] |
| Runs rating − raw, `joint` | +0.055 [−0.038, +0.154] | +0.006 [−0.127, +0.106] |
| Full rating − like-for-like, `joint` | −0.070 [−0.187, +0.032] | +0.038 [−0.054, +0.121] |

- **The headline direction survives against its stated comparators, at about half the size.** It disappears for the runs-only rating.
- [V] Against runs minus a constant wicket cost, bowlers are level. Batters are slightly lower at some costs (referee: −0.068 [−0.127, −0.006] at 4.4 runs) and not at others. The comparator is sensitive to the cost chosen.
- [V] Counter-evidence (referee): on within-season ranks the bowling runs rating is lower, −0.123 [−0.221, −0.030]. For batting, the same ridge on raw runs repeats at 0.58 against 0.39, which is batting-position persistence.
- [V] The README quotes `joint`, which is flawed (it conditions on the batter's own score) and had been replaced by `split`. `split` gives 0.213/0.301.
- [V] Also affected: split-half rows (economy 0.429 → 0.258), the `within_role` rows (role demeaned across seasons: batting full rating 0.033, but 0.184 by season and role), the shrunk-statistic "improvement", and the figure and its title.

- [V] Do role or venue persistence in raw statistics explain it? Little. Season-demeaned raw runs per ball repeat at 0.324 (bat) and 0.340 (bowl). Removing season-by-batting-position means gives 0.309 and 0.348; removing venue-season and over means gives 0.376 and 0.299 (609 and 549 pairs, a slightly different batting sample). Venue and over were removed together, so their separate effects are not identified here.

**Fix.** Demean by design, side and season (and role) in `table()`; add a test with planted season drift; report both specifications and a wicket-inclusive baseline; rewrite finding 2. The registered hypothesis (adjustment beats raw) still is not supported. Say that a corrected comparison was chosen after seeing this audit.

### C2. "Wickets are not forecastable" is not what the evidence shows

the README, Checked by me and referee (**upheld**, effect modest).

- [V] −0.07 and +0.03 are correlations of a wicket-part **predictor** with next-season **total** value. They say nothing about whether the wicket outcome can be forecast. The current code has no wicket-only target, and no saved script produces the pair.
- [V] Wicket component (`y_full − y_runs`), walk-forward OLS on the base predictors:

| Test | Batting *r* | Bowling *r* |
|---|---|---|
| Train 2017+, score 2020–26 (me) | +0.189 [0.079, 0.284] | −0.038 [−0.110, 0.030] |
| Train 2014+, score 2017–26 (referee) | +0.218 [0.127, 0.312] | −0.055 [−0.116, 0.004] |
| Within target-season role (referee) | +0.220 | −0.063 |
| At least 120 balls (referee) | +0.243 | +0.065 |

- [V] Batting permutation p = 0.0005, but out-of-sample R² is only about 0.04, and a player's own wicket history alone gives 0.09 with an interval spanning zero.
- [V] Batting shows a trade-off: the runs forecast correlates −0.16 [−0.24, −0.07] with the later wicket component. This is one reason the total is harder to forecast than runs. Bowling shows none.
- Post hoc: this test was chosen after seeing the claim.

**Fix.** Add the wicket component as a reported target; replace the claim with "Runs are forecast better than runs plus wickets (0.35/0.27 vs 0.19/0.20); alone, the wicket part is weakly forecastable for batters and not detectably for bowlers".

### C3. "Bowling skill does not drift" is not supported

the README, [state_space.py](../src/t20skill/state_space.py). Maths auditor, me, referee (**partly upheld**).

- [V] The grid is coarse (`0, 1e-4, …`) and all but one published bowling fit sits at 0 or 1e-4. Continuous maximum likelihood on the same data (cutoff 2025) gives q = 0.00012, likelihood ratio 3.47, boundary-corrected p = 0.031; IPL only, q = 0.0012.
- [V] Calibrated: parametric bootstrap p = 0.028, season-order permutation p = 0.027; IPL permutation p = 0.002 (the asymptotic 3e-9 is far too small).
- [V] The answer depends on the noise model: bowling p ranges from far below 0.001 to 0.39. The best-fitting alternative the referee tried (variance falling as a power of sample size) gives q ≈ 0.0002, p = 0.003 pooled and 0.023 IPL only, with drift relative to skill spread about equal on both sides (0.052 batting, 0.053 bowling).
- [V] **Strongest counter-argument:** bowling's cross-season covariance does not fall detectably with lag, while batting's does. That is compatible with small drift but gives no independent support for it.
- [V] Batting rejects q = 0 under every specification tried.

**Fix.** "Batting skill changes between seasons under every noise model tried; evidence for bowling is weaker and model-dependent; the data do not show that bowling is static." Report a profile likelihood, not a grid point, with a fitted noise model.

### C4. The noise ceiling depends on one arbitrary split

[reliability.py](../src/t20skill/reliability.py), [method.md](method.md). Me, maths auditor, referee (**partly upheld**).

- [V] Published odd/even: 0.573 and 0.401. Over random match splits the mean is 0.55 and 0.48 (2.5–97.5%: 0.48–0.62 and 0.38–0.56). **The bowling value is at about the 6th percentile**; the batting value is not unusual.
- [V] The 0.00 lower bound comes from clipping negative reliability on one noisy split. Averaged over 100 splits the lower bound is 0.35.
- [V] In simulations with known truth and no form effects, odd/even Spearman–Brown is biased low (batting by 0.07–0.09, bowling 0.03–0.04), and so is the random-split mean. Corrected estimators give about 0.61–0.62 and 0.49–0.50. The simple match-cluster estimate (0.65) is slightly high.
- [V] With persistent within-season form every estimator is too **high** (by 0.09–0.26 in the scenarios tried). The data cannot rule this out. [method.md](method.md) says form is treated as noise; for form lasting across adjacent matches it counts as signal.
- [V] The ceiling uses 706/728 players with both halves, the score uses 714/753.
- No ceiling is reported for the with-wickets target; its estimates range from 0 to 0.49 (auditor).

**Fix.** Report an unequal-half-corrected or many-split estimate, with the estimator sensitivity and the form caveat; compute on the scored sample. Keep "no share of the ceiling is claimed".

### C5. The leakage tests would not catch a context-model leak

[context.py](../src/t20skill/context.py), [test_leakage.py](../tests/test_leakage.py), the README. Engineering auditor, referee (**upheld**).

- [V] The cache key hashes only the as-of frame. The clean run writes the cache and the "future scrambled" run reads it back.
- [V] With the context model changed to fit on **all seasons**, or on seasons ≤ *k*+1: 40 passed, 1 skipped. Same change with the cache off: 6 fail.
- [V] Separately, 10 of 11 other planted leaks passed (leakage auditor), including the target added into a predictor, the forest training on the scored season, and post-cutoff other-league matches in a count. The tests scramble only `R`, `W`, `runs_bat` at dataset level and never exercise `prepare()`, tree learners or the ablation.
- [V] No live leak was found in the current code. This is about the guarantee, not today's numbers.

**Fix.** Give each run in the scramble tests its own empty cache; scramble all columns, rows and participation after the cutoff; add end-to-end tests through `prepare`, all learners and `shrinkage.chain`; narrow the README sentence.

---

## Major findings

### M2. Findings 3 and 4 claim more than the table shows
the README. Me.
- [V] "The best simple model reaches … 0.268": the two-parameter drift model scores 0.298 for bowling (difference +0.031 [−0.012, +0.068]).
- [V] "Shrinkage does the work": the ablation reports no intervals and leaves out player effects. The blend beats shrunk eight-league runs per ball by 0.116 [0.051, 0.186] batting and 0.071 [0.021, 0.118] bowling (player-resampled intervals; see M4).
- [I] An unreported positive result: the eight-league adjusted effect forecasts better than shrunk raw runs (0.29/0.27 vs 0.23/0.20; no direct interval computed). Its settings were selected on these seasons (M3), and the IPL-only effect is worse for batting (0.08).

**Fix:** reword; add paired intervals to the ablation.

### M3. Selection on the scored seasons is wider than the README says
[forecast.py](../src/t20skill/forecast.py). Leakage auditor; facts [V], size [I]/[G].
- The `pooled` half-life, absence of a batting-position effect and runs-only rating were chosen after seeing 2014–26. That rating is in the blend and every larger model. The README flags only the target.
- Not in the log: the blend drops `log_recent` (0.345/0.268 against 0.337/0.256 with it; whether chosen after looking is unknown); granular features, drift and the nested search were added after earlier results; the target's context features were changed after an all-season look and logged as a bug fix.
- Dropping `pooled` from a refit blend on saved rows lowers *r* by 0.02–0.04. [G] The selection premium is no larger than that.

**Fix:** say so beside findings 3 and 5; report the blend with the pre-selection variant.

### M4. Uncertainty and sample sensitivity are understated
[stats.py](../src/t20skill/stats.py), [forecast.py](../src/t20skill/forecast.py). Me and maths auditor.
- [V] Resampling players only ignores season clustering. Drift model, batting: player interval [0.24, 0.39]; player-and-season [0.20, 0.45]. Season-by-season *r* ranges from 0.10 to 0.58. The gain of `ols | base`, a near-twin of the blend, over shrunk runs has two-way intervals spanning zero in both disciplines (auditor).
- [V] Thresholds matter: batting `ols | base` goes from 0.34 (≥ 60 balls) to 0.43 (≥ 200). Weighting by balls moves bowling from 0.26 to 0.31. Neither is reported.
- [V] Selection: only 75% (bat) and 63% (bowl) of 60-ball player-seasons are scored the next year, and those dropped were weaker. Repeatability pairs keep 69% and 61%.
- [V] Reassuring: controlling for past role barely changes forecast *r* (0.318 → 0.316 batting, 0.298 → 0.283 bowling).
- [I] About 430 earlier scores plus those added since; no interval is adjusted. Researcher choices include target, specification, thresholds, split, grid, half-life, role terms, feature set and the best of 12.

**Fix:** two-way intervals and a threshold/weighting table; state the selection condition.

### M5. 719 chases have no target
[ingest.py](../src/t20skill/ingest.py). Data auditor and me. [V] `need` and `rrr` are missing on 78,457 chase deliveries: 87% of Syed Mushtaq Ali (SMA) chase balls and 8% of T20 Blast. In SMA this is confounded with season. [I] The effect on ratings needs a refit; one cheap check showed no clear bias. **Fix:** derive the target from the first innings where rain did not intervene; otherwise exclude.

### M6. Shortened matches are treated as 20 overs
[ingest.py](../src/t20skill/ingest.py). Data auditor and me.
- [V] 76 fit chases had targets under 20 overs but are coded with 120 balls. Mean runs residual in those matches is +0.33 / +0.20 per ball by innings (IPL specification, 1,620 rows) against about 0.00 elsewhere.
- [V] `A & B | tie` precedence admits 4 rain-affected ties into fit data.
- [I] Auditor: about 100 IPL player-seasons per side are touched; mean target shift about 0.04 (includes noise).

**Fix:** use the real allotment or exclude; parenthesise the filter.

### M7. About one wicket in five is valued at zero
[context.py](../src/t20skill/context.py). Maths auditor, me, referee (**upheld**).
- [V] The wicket cost V is zero on 17.5% of deliveries and for 2,659 of 13,237 wickets (20%), including every wicket at nine down, because "ten down" never occurs in training.
- [V] 37% of chase wickets are zero against 4% in first innings: the remaining-runs model has no target.
- [V] Against a simple monotone lookup, player-season values with wickets correlate 0.98 and forecast *r* moves by at most 0.008; against a constant cost, 0.93 and 0.023. The runs-only target is unaffected. Effect on repeatability not tested.
- [V] scikit-learn early stopping is on (random 10% of deliveries), so the configured tree counts are upper limits. Neither fact is documented.

**Fix:** terminal value zero, monotone in wickets, target-aware in chases; set `early_stopping` explicitly.

### M8. League strength is barely identified
[effects.py](../src/t20skill/effects.py), [features.py](../src/t20skill/features.py). Maths auditor only; not refereed.
- [V] Context and league × season × phase terms absorb league level. Players seen in both do worse in the IPL than elsewhere by 0.07 (bat) and 0.08 (bowl) runs per ball. In a simulation on the real player network, only 8–22% of a planted league gap was recovered.
- [I] Newcomers may be misrated. The real scored newcomers show no uniform over-rating, and selection confounds that. Raw rates and the drift model have no league adjustment.

### M9. Shrinkage and noise assumptions are mis-specified
[stats.py](../src/t20skill/stats.py), [state_space.py](../src/t20skill/state_space.py), `penalties.json`. Maths auditor only.
- [V] Sample size correlates about 0.5 with performance, yet small samples shrink toward the ball-weighted mean; debutants average well below the drift model's zero prior.
- [V] Drift noise ignores match effects and treats half-weighted league balls as noisier than they are. Simulation shows season noise can create false drift.
- [V] Likelihood-implied batting penalties on runs are about 4 times smaller than those used. The docs do not claim equality. [I] Forecast effect untested.

### M10. Tests and CI would pass on wrong code
Engineering auditor.
- [V] 27 of 230 non-equivalent mutants killed (12%). Survivors include flipping or removing the wicket term, `xr` replaced by raw runs, a reversed bowler sign, no-op season demeaning, row instead of player bootstrap, and minimising the drift likelihood.
- [V] The synthetic world has no no-balls, byes, super overs, one-innings matches and several dismissal types.
- [V] [test_docs.py](../tests/test_docs.py) accepts a number found anywhere in the README: swapping rating and raw correlations, which reverses finding 2, still passes. Method numbers are unchecked.
- [V] CI has never run on this tree; real-data tests are not in CI; nothing imports `repeatability`, `shrinkage`, `descriptives` or `figures`.

**Fix:** small hand-computed tests per module and a hand-written match file; sentence-level README checks.

### M11. The residual cache can serve stale results
[context.py](../src/t20skill/context.py). [V] (engineering, referee, synthetic) The key omits code and library versions: changing `predict()` returns the old output. [I] Current cache files postdate the code; whether they match it can only be shown by a refit. **Fix:** hash the source and versions; write atomically.

## Minor findings

All [V] unless marked. "A" = auditor only.

| # | Where | Issue | Effect now | Fix |
|---|---|---|---|---|
| m1 | `forecast.py` | Saved `linear_blend` column is the with-wickets blend (0.272/0.258 against runs) | Tables right; trap for reuse | Name by target |
| m2 | `forecast.py` | `ss_sd` filled with the maximum over all seasons | None: the maximum is in 2014 (A). Latent look-ahead | Fill per season and side |
| m3 | `forecast.py`; `asof.py` | Raw histories bypass `AsOf`; cached tables are mutable. "One class" claim is false | None (A) | Route through `AsOf` |
| m4 | `config.py`, `asof.py` | No 2027 cutoff day: silently uses the first match | None until 2027 data (A) | Raise |
| m5 | `forecast.py` | Centring uses the players who appear next season | At most 0.001 on single predictors (A) | State or use an as-of group |
| m6 | `tune.py`; `test_leakage.py` | Tuning intercept uses the test season's mean, and a test depends on it | [I] Small | Use training mean |
| m7 | `ingest.py` | 100 retired-hurt events counted as wickets | Small | Exclude |
| m8 | `repeatability.py` | Batting "average" ignores 1,215 of 14,411 dismissals (A) | 0.17 → 0.21 | Count by player out |
| m9 | `features.py` | Batter targets include wides; histories do not | *r* 0.996 between versions (A) | Use faced balls |
| m10 | `repeatability.py` | Shrunk economy is per delivery, economy per legal ball | Unmeasured | Match them |
| m11 | `ingest.py` | One ground under two spellings; non-boundary fours count as boundaries; penalty runs ignored (A) | Small | Fix and test |
| m12 | data | SMA ends 2024-12-15; only 8 matches in the 2025 window (A) | [G] Cricsheet coverage or old file | Document, refresh |
| m13 | `README.md:5` | SMA is a domestic tournament; only the IPL covers 2008–10; 38,991 counted balls are never fitted and 68,472 postdate the last cutoff (A) | Wording | Say it |
| m14 | registry | Three ids appear to merge two people (A) | [I] Few matches | Note |
| m15 | `forecast.py`; `features.py` | Tiny nondeterminism; unstable sort | [I] Ties could flip | `n_jobs=1`; stable sort |
| m17 | requirements | Direct pins only; [G] Python 3.9 is end-of-life | Future breakage | Lock file |
| m18 | repo | Unused columns | Clarity | Remove |
| m19 | `figures.py` | With-wickets points drawn against the runs-only ceiling; both titles assert contested claims | Misleads | Redraw after fixes |
| m20 | `README.md` | No sample definition or specification beside headline numbers; AI statement omits what you checked yourself | Referee stop | Add |
| m21 | `context.py`; `features.py` | No season term, so scoring-era shifts (including Impact Player seasons) enter residuals: IPL mean per ball −0.12 in 2009, +0.22 in 2026. No code assumes eleven players | Removed from targets and effects; raw histories keep it. Season-centring them moves single-predictor *r* 0.229 → 0.240 and 0.197 → 0.219 (A) | Centre and report |
| m22 | `ingest.py` | Only bowler-credited wickets enter `W`: run-outs change the state but are charged to no one | By design; undocumented effect on batters | State it; consider a batter-side dismissal term |

## Maths: what the checks cover

- [V] Residual: with correct conditional expectations and a wicket cost that depends only on the state, the residual has mean zero for any such cost, so M7 distorts the weight on wickets rather than biasing the residual. The three context models are not forced to be mutually consistent.
- [V] Ridge: the solution is the posterior mean when each penalty equals the noise variance over the effect variance (M9). The system is identified through tiny fixed penalties and centring; league translation is the weak point (M8).
- [V] Shrinkage: the variance estimator is nearly unbiased when sample size is unrelated to skill, which it is not (M9).
- [V] Spearman–Brown holds for equal, independent halves; unequal halves bias it downward and persistent form biases the ceiling upward (C4).
- [V] Attenuation: removing stable context from a rating lowers repeatability even when the rating is better, so lower repeatability alone never shows that adjustment is worse (C1).
- [I] Aging: there is no age term and no birth date. A drift model with zero mean step cannot forecast systematic improvement or decline; the auditor's seasons-since-debut proxy showed no clear curve and is not a test.

## Where a sceptical referee stops

- Why `joint` for finding 2 when it is known to be flawed? (C1)
- Why a half weight on other leagues, a 3-season half-life, a venue penalty of 500, these role thresholds, and 60 and 120 ball minimums? No sensitivity is reported for any of them in the current project.
- "Written down before the run" has no outside record. The README says so; do not call it pre-registration.
- A correlation of 0.2–0.35 is never translated into runs or a decision. Out-of-sample R² for the blend on runs is 0.12 (bat).
- The one check that the rating relates to winning (0.70 with team win percentage, in-sample) is in `descriptives.csv` and not discussed.
- "Best simple model", "complexity adds nothing" and "wickets are not forecastable" have no test designed for them (M2, C2).

## Checked and found sound

- [V] No live leak found: windows end before their cutoffs for every season; tuning data end in 2012; model fitting trains on earlier seasons only; player ids resolve per match.
- [V] No duplicate matches across competitions; super overs excluded; runs charged to bowlers handle extras correctly; IPL season labels and venue mapping are consistent.
- [V] The drift likelihood matches an independent implementation to about 1e-12 and recovers known truth when its assumptions hold; ridge signs and indexing are right; intervals resample players.
- [V] In-sample context fitting and unequal split-ball effects on ratings are negligible; role does not explain the forecast correlations.

## Not checked

- Any pipeline rerun, full clean-copy reproduction, or before/after effect needing a refit (M5–M9).
- Completeness against Cricsheet; CI on Linux for this tree.
- Tree iteration counts on real data; an ageing curve (no birth dates).
- Run times from a fresh run. [G] About 30–40 minutes cold, estimated from file timestamps (engineering auditor).

## Suggested order of fixes (after approval)

1. Make the tests able to fail (C5, M10, M11).
2. Data corrections (M5, M6, m7, M7), then one full rebuild with before/after for every headline.
3. Season-correct repeatability, wicket target, ceiling and drift estimators (C1–C4).
4. Rewrite README, method and log once (M1–M4, m13, m19, m20).

Fixes in step 2 move every number, so the corrected values quoted above are diagnostics, not replacements.
