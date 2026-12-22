# Forward test: IPL 2027

Every result in this repository comes from seasons that were looked at while the models were being built. This test is on a season that had not been played when the forecasts were published.

## What is frozen

The GitHub release `forward-test-2027` fixes the items below. Its publication date is set by GitHub; a git tag or commit date alone would prove nothing, because the author can change both.

- **The forecasts:** [`forward/forecasts_2027.csv`](../forward/forecasts_2027.csv), one row per player and side, from three models and a corrected version of one of them.
- **The code** that made them and will score them: `src/t20skill/`, with the library versions in `requirements-lock.txt`.
- **This plan.**

It replaces earlier plans for future seasons. Those were listed in the README only as a hash (combined SHA-256 `b2a8497837650804bae100395ffef360b28736c682969f563cad569beffce315`), and the plans themselves were never published.

| | |
|---|---|
| Data cutoff | Deliveries before 16 December 2026, the day of the IPL auction. The last ball used is from 15 December. |
| Baseline | `marcel`: a three-season weighted average pulled towards the mean |
| Challengers | `linear_blend`, a least-squares fit on the predictors listed as `BLEND` in [`forecast.py`](../src/t20skill/forecast.py), and `drift`, the Kalman forecast in [`state_space.py`](../src/t20skill/state_space.py) |
| Correction | `drift_faced`: `drift` without wides, which a batter does not face. The original counts them, and is kept because it is the model that was evaluated on past seasons. The two are identical for bowlers. |
| Players | Everyone who batted or bowled before the cutoff in a [fitted match](method.md) in any of the eight leagues. Anyone else gets the `no_history` row. For batters, `linear_blend` gives that row +0.076, which is higher than most established batters get. It affects only the secondary comparison. |

SHA-256 of the forecast file: `a36a1d1cdf4a754dfbd1cc61469fe3bbf97081978fcaca07c58f4a3bb61308c3`

The forecasts were made from the Cricsheet downloads of 22 December 2026. Cricsheet revises old matches, so a later download may not reproduce them exactly.

| Download | SHA-256 |
|---|---|
| `bbl_male_json.zip` | `73e172582cbdb7301ca35beba9867bf54d8b5781d79a501a0a3bc27b99072230` |
| `bpl_male_json.zip` | `96af97683bffb875f25ae7fd4a9a69e32fd6ad12246f94a5957d97403948a781` |
| `cpl_male_json.zip` | `8c826be59c4ea31787fab4813f0b2d362bb7243b568ce12e3e94c6926b69a29c` |
| `ipl_male_json.zip` | `96095d5d091d155a459f99c20fcc5e641bcfe1812f81be5514e758a0ba0b5f4c` |
| `ntb_male_json.zip` | `29213b6730456d4894715b41ab89114978c18c41891bf19266c33520764d0e9f` |
| `psl_male_json.zip` | `1eedd0d3fc3cb8fad3beeb03abbe06ae1eea638a30a2bcd9ff309b8bd6892a73` |
| `sat_male_json.zip` | `34ca1c7dd6f2159ddcd8539a8dae628e6b6d519fce8ce277d54355f8d5a7ec98` |
| `sma_male_json.zip` | `a0c61542d6fa8339bb19a3f8b7ce0c80b82f4757b40e720ea0cd0ee49816bf60` |

The numbers are runs per ball better than an average player in the same situations. Higher is better for batters and bowlers. The outcome is centred within side, so only the ranking and spacing of players matter to the score, not the overall level.

## How it will be scored

- **When:** once, on the first Cricsheet download made at least 14 days after the 2027 final. The code refuses to score if:
  - the files were processed less than 14 days after the final;
  - the files have changed since they were processed;
  - fewer than 50 matches are present, or fewer than 90% of the highest match number (every past season has more matches than that number, because play-offs are not numbered);
  - the season has already been scored.

  A refusal shows no score, so downloading again after one gives no choice between results. The result records a SHA-256 of the match files, when they were processed, the date on the newest file, the number of matches and any missing match numbers. The code cannot tell when the files were downloaded, so that part of the rule rests on these records. If a few matches are missing, that download is still the one scored first.
- **Who counts:** players with at least 60 balls faced (batting) or bowled (bowling) in the season's fitted matches, as in the historical evaluation.
- **Outcome:** `y_runs`, the season mean of runs against the match-state expectation. The context model behind it is refitted through 2027 and never touches a forecast.

**Primary question: does the baseline forecast a season it has not seen?** The statistic is the mean of the batting and bowling correlations between `marcel` and the outcome. The test shuffles the forecasts among players within each side 10,000 times. It passes if the one-sided *p* is below 0.05.

**Secondary: is either challenger better?** The difference in correlation from `marcel` is reported for each side, for both versions of `drift`, with a 95% interval from resampling players. No winner will be declared from one season.

## Why the challengers get no verdict

One season can answer the primary question and cannot answer the secondary one.

- **Primary.** With about 80 players a side and the correlations of 2017–26 (0.30 batting, 0.26 bowling), the test passes 97% of the time. If the true correlations were 0.15, it would pass about 59% of the time. Run on each past season separately, the same rule passes in all ten.
- **Secondary.** The largest gain seen so far is the Kalman forecast for bowlers, +0.042. One season's standard error on that difference is about 0.06, so a true gain of that size would clear zero about 10% of the time. Reaching 80% would take about 16 seasons.

The primary figures come from simulating 78 batters and 82 bowlers with normal forecasts and outcomes. The standard error is the root mean square, over 2017–26, of the one obtained by resampling the players within each season.

## What could go wrong

- **The season is cancelled or cut short.** The scoring code waits for the final. If none is played, or the season is too short for the match count, that check is removed, the change is reported, and the season is scored if each side has at least 40 scored players. Below that, the test is void.
- **Cricsheet changes a player's id or a file format.** Changes needed to read the data are made in separate commits and listed with the result.
- **A bug in the frozen code.** The result from the frozen code is reported first, and any corrected result beside it.

Any difference between `src/` and the release will be reported with the result.

## To score it

Download the files again as described in the [README](../README.md#data-and-licence), then:

```bash
make ingest settle
```
