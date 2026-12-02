# Before and after the audit fixes

Before: `docs/audit/before/results` (pre-audit, 2026-11-29). After: `results/v2` (corrected pipeline). Direction is shown only where a higher number is better.


## Data

| Number | Before | After | Change | Note |
|---|---|---|---|---|
| matches used in fitting (eight leagues) | 5,319 | 5,225 | -94 | rain ties, shortened chases and one-innings matches removed |
| chase balls with no target | 78,457 | 0 | -78,457 | derived from the first innings |
| wickets valued at 0 runs (share, 2026 cutoff) | 0.201 | 0.014 | -0.187 | monotone resource function replaces the clipped tree model |

## Noise ceiling for runs

| Number | Before | After | Change | Note |
|---|---|---|---|---|
| batting: split-half r, published estimator | 0.197 | 0.183 | -0.013 | same estimator, corrected data |
| batting: ceiling, published estimator (odd/even) | 0.573 | 0.556 | -0.017 |  |
| batting: ceiling, balanced splits (new) | n/a | 0.580 |  | recovers a planted truth within 0.03; the published one runs 0.05-0.1 low |
| batting: ceiling, match-cluster variance (new) | n/a | 0.582 |  | agrees with balanced splits within 0.01 |
| bowling: split-half r, published estimator | 0.088 | 0.074 | -0.014 | same estimator, corrected data |
| bowling: ceiling, published estimator (odd/even) | 0.401 | 0.371 | -0.030 |  |
| bowling: ceiling, balanced splits (new) | n/a | 0.478 |  | recovers a planted truth within 0.03; the published one runs 0.05-0.1 low |
| bowling: ceiling, match-cluster variance (new) | n/a | 0.486 |  | agrees with balanced splits within 0.01 |

## Repeatability (IPL, adjacent seasons)

| Number | Before | After | Change | Note |
|---|---|---|---|---|
| bat: strike rate, pooled across seasons (the flawed design) | 0.457 | 0.460 | +0.003 |  |
| bat: strike rate, season-corrected | n/a | 0.339 |  | era drift removed: the headline comparator is lower |
| bat: full rating, pooled | 0.168 | 0.104 | -0.063 | also changed by the data and wicket-value fixes |
| bat: full rating, season-corrected | n/a | 0.105 |  |  |
| bowl: economy, pooled across seasons (the flawed design) | 0.512 | 0.507 | -0.004 |  |
| bowl: economy, season-corrected | n/a | 0.383 |  | era drift removed: the headline comparator is lower |
| bowl: full rating, pooled | 0.257 | 0.218 | -0.039 | also changed by the data and wicket-value fixes |
| bowl: full rating, season-corrected | n/a | 0.218 |  |  |

## Fair repeatability test, other leagues (I01)

| Number | Before | After | Change | Note |
|---|---|---|---|---|
| bat: runs_residual minus strike_rate | n/a | 0.005 |  | EQUIVALENT: interval [-0.05, +0.05] |
| bowl: runs_residual minus economy | n/a | -0.123 |  | WORSE: interval [-0.19, -0.06] |
| bat: full_residual minus raw_net | n/a | -0.004 |  | EQUIVALENT: interval [-0.06, +0.05] |
| bowl: full_residual minus raw_net | n/a | -0.029 |  | EQUIVALENT: interval [-0.08, +0.02] |

## Forecast correlation (IPL, within season)

| Number | Before | After | Change | Note |
|---|---|---|---|---|
| batting, linear blend, runs | 0.345 | 0.325 | -0.020 (worse) |  |
| batting, linear blend, runs and wickets | 0.186 | 0.125 | -0.061 (worse) |  |
| batting, drift model, runs | 0.318 | 0.323 | +0.005 (better) |  |
| batting, best of twelve larger models, runs | 0.364 | 0.355 | -0.009 (worse) | a maximum of twelve, not an estimate |
| bowling, linear blend, runs | 0.268 | 0.252 | -0.016 (worse) |  |
| bowling, linear blend, runs and wickets | 0.195 | 0.158 | -0.037 (worse) |  |
| bowling, drift model, runs | 0.298 | 0.302 | +0.003 (better) |  |
| bowling, best of twelve larger models, runs | 0.282 | 0.266 | -0.016 (worse) | a maximum of twelve, not an estimate |
| rows scored, batting and bowling | 714 | 699 | -15 | batters now scored on balls faced |

## Shrinkage ablation

| Number | Before | After | Change | Note |
|---|---|---|---|---|
| bat: raw rates, ols | 0.235 | 0.226 | -0.010 (worse) |  |
| bat: shrunk rates, ols | 0.311 | 0.299 | -0.012 (worse) |  |
| bat: raw rates, forest | 0.316 | 0.309 | -0.007 (worse) |  |
| bowl: raw rates, ols | 0.159 | 0.137 | -0.022 (worse) |  |
| bowl: shrunk rates, ols | 0.220 | 0.206 | -0.014 (worse) |  |
| bowl: raw rates, forest | 0.232 | 0.232 | +0.000 |  |

## Skill drift (yearly variance q, 2025 cutoff)

| Number | Before | After | Change | Note |
|---|---|---|---|---|
| bat: q | 0.00100 | 0.00069 | -0.00031 | fitted noise; calibrated p = 0.002 (grid fit had no p-value) |
| bowl: q | 0.00010 | 0.00036 | +0.00026 | fitted noise; calibrated p = 0.002 (grid fit had no p-value) |
