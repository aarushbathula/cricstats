# What happened to each audit finding

Status: **fixed** (code or text changed, with a test or a logged result), **partly** (improved, a limit remains), **not fixed** (and why). Each fix was written test first where a test was possible; "guard" means a test that failed on the old code. Numbers before and after are in [BEFORE_AFTER.md](BEFORE_AFTER.md).

| ID | Finding | Status | What was done |
|---|---|---|---|
| C1 | Repeatability pooled across seasons | fixed | Both samples are centred within season (and league); `repeatability.demean_pairs`; guard `tests/test_repeatability.py` (planted drift); the plan I01 fair test outside the IPL; README rewritten |
| C2 | "Wickets are not forecastable" | fixed | The wicket component is a reported target (`y_wk`); the claim is replaced by the measured result and the referee's finding that the batting forecast is the runs-for-dismissals trade-off |
| C3 | "Bowling does not drift" | partly | Continuous fit with a fitted noise model and a simulated null (I03); batting drift is supported by a model-free check, bowling drift only by the fitted noise model (partly); guards in `tests/test_persistence.py` |
| C4 | Noise ceiling depended on one split | fixed | Balanced-split and match-cluster estimators that recover a planted truth (I37); the old estimator kept as a comparison; the leverage choice and the form caveat are stated |
| C5 | Leakage tests blind to the context model | fixed | Cache off in synthetic-world tests; cache key includes code and library versions; seven guard tests plant leaks (context fitted on all seasons, shared cache, history including the target, a fill over all seasons, a learner trained on the scored season, a search scored on it, a tuning intercept from the test fold) |
| M1 | README quoted the pre-linker-fix auction run | fixed | The README states only that every primary test failed; the archive is untouched (hashed) |
| M2 | "Best simple model", "shrinkage does the work" | fixed | Marcel baseline and paired two-way intervals; the ablation is rerun |
| M3 | Selection on the scored seasons under-disclosed | fixed | Listed in the research log |
| M4 | Intervals and thresholds | partly | Two-way intervals everywhere and player-only beside them; threshold variants logged for I01, I02, I37; weighting by balls not rerun |
| M5 | 719 chases without a target | fixed | Derived from the first innings (78,457 balls); guard `tests/test_ingest.py` |
| M6 | Shortened matches and rain ties in fit data | fixed | `full_length` and a parenthesised `fit_ok`; golden tests |
| M7 | Wicket value zero for a fifth of wickets | partly | Resource-function value, positive except at ten down (0.6% of deliveries have value zero); but its first-innings fit is worse than the tree it replaced (plan I36 rule (b) failed) |
| M8 | League strength barely identified | partly | A league-offset variant from movers was built and tested; it did not change forecast correlations (see the variant log); not adopted |
| M9 | Shrinkage mean, Kalman noise, ridge penalties | partly | Noise is fitted in I03; the shrinkage target and the ridge penalties are unchanged (documented in `method.md`) |
| M10 | Tests and CI would pass on wrong code | partly | Golden ingest tests, planted-truth tests for every new estimator, guard tests, documents rendered from tables with narrative guards; mutation score and its limits in 'Mutation testing' below; stays partly fixed because the score is on a targeted mutant set |
| M11 | Stale cache | fixed | Key includes source hash and library versions; atomic write; guard |
| M12 | Personal email, licences, third-party rows | **not fixed** | Requires decisions that are yours: history rewrite, licence confirmation, moving the archive. See [RECOMMENDATION.md](RECOMMENDATION.md) |
| m1 | Saved `linear_blend` was the with-wickets blend | fixed | Columns named by target |
| m2 | `ss_sd` filled with an all-season maximum | fixed | Per side and season from the fitted parameters; `prepare` has a causality test |
| m3 | Raw histories bypassed `AsOf` | fixed | Built from the as-of frame |
| m4 | No cutoff day for a new season | fixed | An error; guard |
| m5 | Centring on players who appear next season | fixed | Histories centred as of the cutoff; predictors untouched in `prepare` |
| m6 | Tuning intercept from the test fold | fixed | Training intercept; guard |
| m7 | Retirements counted as wickets | fixed | `NOT_A_WICKET`; golden test |
| m8 | "Average" ignored run-outs | fixed | Counted by the player marked out |
| m9 | Batters scored on balls they did not face | fixed | Targets, histories and the ridge use balls faced; guard |
| m10 | Economy definitions differed | fixed | Both per legal ball |
| m11 | Venue spellings, all-run fours, penalty runs | fixed | Alias, `is_boundary`, penalty runs in the state; golden tests |
| m12 | Syed Mushtaq Ali file stale | not fixed | A data refresh; stated in the README |
| m13 | Counts and "league" wording | fixed | README states the competitions |
| m14 | Registry ids that look merged | not fixed | Three examples in the audit; no correction made |
| m15 | Nondeterminism | fixed | One thread; stable sort |
| m16 | `archive-check` without a venv | fixed | Moot: the archive and its check moved out of the repository |
| m17 | Pins and Python 3.9 | partly | `requirements-lock.txt` added; Python 3.9 remains |
| m18 | Dead columns, two projects | partly | The auction archive moved out of the repository; dead columns remain |
| m19 | Figures | fixed | Redrawn from the corrected tables |
| m20 | README sample definitions, AI statement | partly | Written; the line "what I checked myself" is for you |
| m21 | Scoring-era drift in raw histories | fixed | Histories centred by league and season |
| m22 | Run-outs charged to no one | not fixed | Documented in the method |


## Mutation testing (AI subagents; not independently reproduced)

403 hand-written mutants across 22 modules, 6 judged equivalent in round 2, 397 scored.

| Suite | Killed | Share |
|---|---|---|
| Before the audit fixes (separate set of 230 mutants) | 27 of 230 | 12% |
| After the audit fixes (round 2) | 171 of 397 | 43% |
| After adding `tests/test_mut_{core,leak,analysis}.py` | 392 of 397 | 99% |

**Read the last row with care.** The new tests were written to kill exactly these mutants, so 99% shows that the known gaps are closed, not that the suite would catch 99% of new bugs. A fresh, independently written mutant set would be needed to estimate that. The five survivors (ing39, cx07, fc11, mc02, dp10) were judged equivalent in effect by the subagents; I did not verify those judgements. Nine of the round-2 kills are timeouts, a weak form of detection. Real-data tests and `main()` drivers were not mutated. Round 3 re-ran only the earlier survivors, on the assumption that adding tests cannot revive a killed mutant; the two mutants whose text no longer matched the source were applied by hand and killed.

The round found one real bug: the residual-cache key omitted `runs_before`, `bat_won` and `fit_ok`, which feed the win-probability model, so a stale fit could have been reused after a data correction. Fixed, with a test. No reported number changes; the next real-data run refits the context models once.

Mutants, runners and results are in `docs/audit/mutation_round2/`.
