# PLAN_I36: run expectancy, win probability and a monotone wicket value (scaffold; also the fix for audit M7)

Status: exploratory scaffold. Written 2026-12-01 before corrected results exist. Inherits [PLAN_COMMON](PLAN_COMMON.md).

**Seen already.** The audit saw that the current wicket cost V is zero on 17.5% of balls, for 20% of wickets, at every nine-down state, and for 37% of chase wickets; and that forecasts moved by at most 0.008 (monotone lookup) to 0.023 (constant V).

**Question.** Can expected remaining runs be modelled as non-increasing in wickets lost, non-decreasing in balls left, zero when ten are down, and capped by the target in a chase, without losing out-of-sample accuracy?

**Mechanism.** The value of a wicket is the expected runs lost from the state: U(b, w, target) − U(b, w+1, target). A resource function (Duckworth–Lewis idea) must be monotone, and in a chase runs beyond the target are worthless.

**Definition (fixed now).** U is a gradient-boosted regressor of remaining runs on (innings, balls left, wickets lost, runs needed [chases], league), with monotone constraints (balls left +, wickets lost −, runs needed +), early stopping set explicitly off, trained with synthetic ten-down rows (U = 0). In chases the target is min(remaining, runs needed). V = U(b−1, w) − U(b−1, w+1) at the same runs needed. Win probability: a monotone logistic boosted model on the same state plus the target.

**Sample.** All fit-eligible deliveries, walk-forward as in common protocol, test seasons 2017–2026.

**Baseline.** The current unconstrained remaining-runs model.

**Success rule.** (a) V ≥ 0 and V(9 down) > 0 on every state (by construction; tested). (b) Non-inferiority: out-of-sample mean squared error of U within 1% of the baseline, on all states and on chases separately. (c) Win-probability calibration slope in [0.9, 1.1] and Brier score no worse than a logistic baseline by more than 0.001. **Failure rule.** (b) or (c) fails: keep the monotone V anyway (the audit defect is real) and report the accuracy cost.

**Variants.** Monotone constraints on or off; chase cap on or off; league as categorical or not; early stopping on or off.

**Multiplicity.** Descriptive; (b) is tested on three splits (all, first innings, chases) and reported without adjustment.

**Controls.** Reliability diagram by wickets; permutation of the wicket column in training (must destroy V).

**Downstream.** Every plan that uses the with-wickets target uses this V. Effect on forecasts is reported as before/after.

**Prospective.** Calibration on the 2027 season's balls.

**Code / outputs.** `src/t20skill/runvalue.py`; `results/v2/runvalue.csv`.
