# Common protocol for all Phase 3 plans

Written 2026-12-01, before any corrected result exists. Every plan below (`PLAN_<id>.md`) inherits this file.

## Status
**All results on 2008–2026 data are exploratory.** Every season has been looked at, by me in the audit or by the author earlier. No old season is a fresh holdout. Each plan therefore also names a prospective test (data that do not yet exist) and the rule is the same one.

## The corrected pipeline (CP)
CP is the project after the audit fixes: season-aware repeatability; shortened and rain-affected matches removed from fitting; missing chase targets derived or excluded; retirements not counted as wickets; a monotone, target-aware wicket value (plan I36); a residual cache keyed on code and library versions. Plans refer to CP outputs only.

## Evaluation
- **Nested walk-forward.** The model for target season *s* trains on seasons < *s*; any setting is chosen on seasons *s*−2 and *s*−1, each scored from earlier data only; scored seasons are 2017–2026.
- **Uncertainty.** Two-way bootstrap, resampling players and seasons together (2,000 draws, seed 0) for every correlation and every difference. Paired differences use the same draws. Player-only intervals are reported beside them, not instead.
- **Permutation tests** where a null can be built by shuffling (labels within season, order within innings, season order within player). **Placebos** and **negative controls** are named in each plan.
- **Thresholds.** Minimum-ball thresholds 60, 120 and 240 are reported for every sample-defined result; the primary uses the value in the plan.
- **Ablations.** Each plan lists what is removed; a component stays only if it earns its place by the complexity rule.

## Complexity rule
A model more complex than its simplest baseline stays only if it beats it out of sample by at least the stated useful margin (forecast *r*: 0.03; log score: 0.01 nat per observation), with the two-way 95% interval of the paired difference above zero. Otherwise the simple model is the result and the complex one is reported as "not distinguishable".

## Variant log
Every variant that is run, including failures and abandoned ones, is appended to `results/v2/variant_log.csv` (plan, variant id, description, parameters, estimate, interval, status, note). The log is written by code, not by hand. A variant not in the log was not run.

## Multiplicity
Primary tests in one plan form a family, adjusted by Holm at 0.05. Secondary results are labelled and not adjusted. The total number of results computed is reported in the research log, with the note that earlier work on the same seasons added about 430 scores that cannot be adjusted for.

## Prospective test and timestamp (shared)
1. Freeze the plan files and the code: SHA-256 of each `PLAN_*.md` and of the `src/t20skill` tree, written to `docs/audit/PLAN_MANIFEST.txt`.
2. Publish only the combined hash with a third-party timestamp **before** the new data exist. The method and the place are the author's decision; nothing is published without it.
3. New data windows: the 2027 IPL season; each other league's next season as Cricsheet publishes it. The existing frozen 2027 auction test is separate and unaffected.
4. Run each plan's code once on the new window, report every variant, and report any change after the hash as a deviation with the first run kept.

## Fixed constants (used by several plans)
Seed 0. Bootstrap draws 2,000. Useful margins as above. Eight-league window as in `config.py`. Minimum target balls 60. Equivalence margin for repeatability ±0.15 (the audit's minimum detectable difference on the IPL alone was 0.16).
