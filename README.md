# How predictable is T20 cricket skill?

[![tests](https://github.com/aarushbathula/cricstats/actions/workflows/tests.yml/badge.svg)](https://github.com/aarushbathula/cricstats/actions/workflows/tests.yml)

I rate every player in eight men's T20 competitions, 2008–2026 (1,295,748 deliveries), ball by ball against what the match situation predicts, and ask how well one season forecasts the next. Each forecast uses only data from before that season's IPL auction.

## Findings

1. **A season is mostly noise.** Even a perfect forecast of skill would correlate only about 0.58 with a batter's season and 0.49 with a bowler's.
2. **A simple average is as good as anything.** A three-season weighted average, pulled towards the mean, forecasts at 0.30 (batting) and 0.26 (bowling). No larger model is shown to beat it by a useful margin.
3. **Runs are forecastable; adding wickets makes forecasts worse.** Forecasts of runs reach 0.33 and 0.25; counting wickets too lowers them to 0.12 and 0.16.
4. **Adjusting for context costs batters nothing.** Outside the IPL, the adjusted rating is as repeatable as strike rate (difference +0.00, interval -0.05 to +0.05), but less repeatable than economy for bowlers (-0.12).
5. **The forecasts are overconfident.** Nominal 80% intervals contain 73% of batting and 66% of bowling outcomes.

No venue differences in the chase advantage were found (*p* = 0.46), and there is no evidence of a hot hand within an innings.

![Forecast correlation by model, with the noise ceiling](figures/v2/forecast.png)

## Limits

- **Exploratory.** Every season has already been looked at, and 493 variants are [logged](results/v2/variant_log.csv). Plans for a test on future seasons are hashed (combined SHA-256 `b2a8497837650804bae100395ffef360b28736c682969f563cad569beffce315`), but the files are not in this repository and the hash is not yet publicly timestamped.
- **Not causal.** Teams choose who plays and where they bat. Only players with at least 60 balls in a season count.
- **The ceiling is an upper bound.** It assumes skill does not change within a season.

Details: [technical note](docs/note.md), [method](docs/method.md), and an [audit](docs/AUDIT.md) of errors in an earlier version, with what changed.

## Reproduce

```bash
make venv test    # synthetic data, about 8 minutes
make all          # needs the raw data; writes results/v2/ and figures/v2/
```

Python 3.9; versions are pinned in `requirements-lock.txt`.

## Data, licence and AI use

- **Data:** [Cricsheet](https://cricsheet.org/) JSON under the [ODC Attribution License](https://opendatacommons.org/licenses/by/1.0/), not redistributed here. Put the IPL files in `data/raw/cricsheet_json/` and the `bbl bpl cpl ntb psl sat sma` archives in `data/raw/<league>_male_json.zip`.
- **Licence:** code is [MIT](LICENSE). It does not cover the data or tables derived from them.
- **AI use:** Claude (Anthropic) wrote the code, tests and analyses under my direction. They were reviewed by AI agents, not by people.
