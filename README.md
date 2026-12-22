# How predictable is T20 cricket skill?

[![tests](https://github.com/aarushbathula/cricstats/actions/workflows/tests.yml/badge.svg)](https://github.com/aarushbathula/cricstats/actions/workflows/tests.yml)

I rate every player in eight men's T20 competitions, 2008–2026 (1,295,748 deliveries), ball by ball against what the match situation predicts, and ask how well one season forecasts the next. Each forecast uses only data from before that season began.

## Findings

1. **A season is mostly noise.** Even a perfect forecast of skill would correlate only about 0.58 with a batter's season and 0.49 with a bowler's.
2. **A simple average is as good as anything.** A three-season weighted average, pulled towards the mean, forecasts at 0.30 (batting) and 0.26 (bowling). No larger model is shown to beat it by a useful margin.
3. **Runs are forecastable; adding wickets makes forecasts worse.** Forecasts of runs reach 0.33 and 0.25; counting wickets too lowers them to 0.12 and 0.16.
4. **Adjusting for context costs batters nothing.** Outside the IPL, the adjusted rating is as repeatable as strike rate (difference +0.00, interval -0.05 to +0.05), but less repeatable than economy for bowlers (-0.12).
5. **The forecasts are overconfident.** Nominal 80% intervals contain 73% of batting and 66% of bowling outcomes.

No venue differences in the chase advantage were found (*p* = 0.46). Consecutive balls in an innings are only weakly related: +0.004 for runs (*p* = 0.002), below the 0.006 set in advance as worth reporting and absent once the bowler changes, and +0.007 for a dismissal after a dot ball.

![Forecast correlation by model, with the noise ceiling](figures/v2/forecast.png)

## Limits

- **Exploratory.** Every season has already been looked at, and 494 variants are [logged](results/v2/variant_log.csv). A [test on the 2027 IPL](docs/forward-test-2027.md) is frozen: the forecasts, code and rule were published before the season.
- **Not causal.** Teams choose who plays and where they bat. Only players with at least 60 balls in a season count.
- **The ceiling is an upper bound.** It assumes skill does not change within a season.

Details: [technical note](docs/note.md), [method](docs/method.md), and an [audit](docs/AUDIT.md) of errors in an earlier version, with what changed.

## Reproduce

```bash
make venv test    # synthetic data, about 8 minutes
make all          # needs the raw data; writes results/v2/ and figures/v2/
```

Python 3.12 via [uv](https://docs.astral.sh/uv/); versions are pinned in `requirements-lock.txt`.

## Data and licence

- **Source data:** Cricsheet JSON match data is licensed under the [Open Data Commons Attribution License (ODC-By) 1.0](https://opendatacommons.org/licenses/by/1.0/).  The data was selected, filtered, and transformed to produce the analyses and results in this repository. This identifies the source and license; it does not imply Cricsheet endorses this project. The downloaded source files are not included here.  To reproduce, put the IPL files in `data/raw/cricsheet_json/` and the `bbl bpl cpl ntb psl sat sma` archives in `data/raw/<league>_male_json.zip`.
- **Project code:** licensed under [MIT](LICENSE). MIT covers the code, not Cricsheet's source data; public use or redistribution of Cricsheet data or works produced from it must retain the applicable attribution and license notices.
