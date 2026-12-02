# PLAN_I33: Marcel-style baseline for T20 (scaffold)

Status: exploratory scaffold. Written 2026-12-01 before corrected results exist. Inherits [PLAN_COMMON](PLAN_COMMON.md).

**Seen already.** The audit saw all current model scores (blend 0.345/0.268 on runs; drift model 0.318/0.298).

**Question.** Does anything in the project beat a three-season weighted average with regression to the mean by a useful margin?

**Mechanism.** The simplest honest forecast of next season is a recency-weighted past rate pulled toward the league mean in proportion to how little data there is (Tango's Marcel idea; web source, not peer reviewed).

**Definition (fixed now).** For target season *s*, the per-ball runs residual of seasons *s*−1, *s*−2, *s*−3 from CP, weights 5, 4, 3 times balls faced or bowled, plus *N*₀ balls at the side-season mean (zero after demeaning). *N*₀ is the only parameter; it is chosen on seasons *s*−2 and *s*−1 from {50, 100, 200, 400, 800, 1600}. No age term.

**Sample.** The forecast sample of the project (≥ 60 target-season balls, 2017–2026, both sides).

**Targets.** `y_runs`, `y_wk` (wicket component), `y_full`.

**Comparisons.** Marcel against: shrunk eight-league rate, linear blend, drift model, best of the twelve stacks.

**Success rule ("complexity justified").** For a model to be called better than Marcel it must beat it by ≥ 0.03 in *r* on `y_runs` with the paired two-way 95% interval above zero, on that side. **Failure rule.** Otherwise the README states "not distinguishable from a three-season weighted average" for that side.

**Variants.** Weights 1/1/1 and 3/2/1; two or four seasons; *N*₀ fixed rather than chosen; IPL-only history.

**Multiplicity.** Primary family: {blend, drift} × {bat, bowl} on `y_runs` (4 tests, Holm). Others secondary.

**Controls.** Marcel with shuffled player labels across the season (must score ≈ 0); Marcel using season *s* (the target) as a positive control for leakage tests (must score highly and be flagged).

**Prospective.** Same rule on the 2027 window, all leagues.

**Code / outputs.** `src/t20skill/marcel.py`; `results/v2/marcel.csv`.
