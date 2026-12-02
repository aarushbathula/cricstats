# PLAN_I01: season-corrected repeatability, outside the IPL

Status: exploratory. Written 2026-12-01 before corrected results exist. Inherits [PLAN_COMMON](PLAN_COMMON.md).

**Seen already.** The IPL pairs (585 batting, 549 bowling): pooled and season-demeaned correlations, and the like-for-like comparison. **No non-IPL league's repeatability has been looked at.** The non-IPL leagues are therefore the primary sample; the IPL is secondary and already seen.

**Question.** Once league-wide scoring drift is removed, is a context-adjusted rating as repeatable from one season to the next as the raw statistic it is meant to improve on?

**Mechanism.** Adjacent-season correlation = stable variance ÷ total variance. Adjustment removes stable context (role, venue) and noise-correlated drift, which can lower repeatability even when the rating is better, and it removes drift that flatters raw statistics. The comparison is only fair after demeaning within league and season and after matching what the rating contains (runs only, or runs and wickets).

**Sample.** Adjacent-season pairs of the same player in the same league, at least 120 balls (faced for batting, delivered for bowling) in both seasons, 2013–2026, non-IPL leagues pooled; both sides.

**Metrics.** Pearson *r* between sample A (season *s*) and sample B (season *s*+1), after demeaning each of A and B within league × season. Differences are paired.

**Comparisons (the four primary tests).**
1. Batting: context-adjusted runs residual per ball (`runs_residual`) minus strike rate.
2. Bowling: `runs_residual` minus economy.
3. Batting: full residual with the CP wicket value minus raw net runs (runs − c·wickets per ball, c = delivery-weighted mean V from plan I36 at the 2025 cutoff).
4. Bowling: the same.

**Baselines.** Strike rate and economy (as in the README); shrunk versions; raw net runs; Marcel (I33) as a forecast-side reference.

**Decision rule per test (pre-specified).** Compute the two-way 95% interval of the difference *D*. **Equivalent** if the interval lies inside ±0.15. **Adjusted better** if the lower bound > 0. **Adjusted worse** if the upper bound < 0. Otherwise **inconclusive**.

**Success rule.** Tests 1 and 2 are both *equivalent* or *adjusted better* after Holm adjustment. **Failure rule.** Either is *adjusted worse* or *inconclusive*. Tests 3 and 4 are reported with the same labels and do not decide the headline.

**Variants (all logged).** Thresholds 60/120/240; wicket cost c ∈ {0, 2, 4, 4.7, 6, 9} and the CP mean; specification `joint` versus `split`; role-and-season demeaning; Spearman rank correlation; excluding 2020–21; per-league results; IPL only.

**Multiplicity.** Four primary tests, Holm at 0.05. Everything else secondary.

**Controls.** (a) Planted-drift test: simulated players with no skill and a common season trend must show raw statistics' pooled *r* high and demeaned *r* ≈ 0. (b) Placebo: correlate season *s* ratings with season *s*+2 (should be lower than *s*+1). (c) Shuffled-player pairs (*r* ≈ 0).

**Prospective.** The same four tests on pairs formed by the 2027 season (all leagues) when available. Same rules.

**Code / outputs.** `src/t20skill/repeatability.py` (corrected), `results/v2/repeatability.csv`, `results/v2/repeatability_fair.csv`.
