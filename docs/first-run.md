# First training run

[Master plan](../README.md) · [Roadmap](roadmap.md) · [Local training](training.md)

**Result, 2026-12-21: the training works, but the model does not qualify for trading.** It ranked stocks barely better than guessing and earned less than simply holding SPY.

Run `20261221-221811` is a practice version of [roadmap phase 3](roadmap.md). Double-click `train.bat` to repeat it. It takes under a minute on the desktop CPU.

## What was trained

- **Forecast:** the return from the next opening price to the opening price five sessions later, plus a bad-case (tenth percentile) forecast.
- **Models:** ridge regression, and boosted trees with 50 and 100 rounds, using the settings in the roadmap.
- **Inputs:** past returns, returns compared with the sector, volatility, dollar volume and the opening gap. No news or fear data yet.
- **Data:** daily prices from the Options-Bot database for AAPL, AMZN, GOOGL, GS, IBM and nine S&P sector funds, 2006 to 2024.
- **Test:** for each year from 2015 to 2024, train on earlier data only, then score that year.
- **Kept unseen:** everything from 2025 onward. The program never loads it.

## Results, 2015-2024

Rank quality is 0 for guessing and 1 for perfect. Accounts start at $900 and pay 0.20% per round trip. The price error column compares with always forecasting the average return, so negative means worse.

| Strategy | Rank quality (95% range) | Price error | Profit | Worst fall |
| --- | ---: | ---: | ---: | ---: |
| Ridge (kept) | 0.020 (-0.003 to 0.042) | -0.2% | $519 | 31% |
| Trees, 50 rounds | 0.019 (-0.001 to 0.043) | -1.0% | $405 | 33% |
| Trees, 100 rounds | 0.014 (-0.008 to 0.038) | -1.5% | $505 | 29% |
| Buy all 14 names, same rules | | | $590 | 36% |
| Buy recent 60-day winners | | | $47 | 33% |
| Hold SPY | | | $2,189 | 32% |

- Every range includes zero, so the ranking could be luck.
- Ridge was kept because the trees did not rank better overall. It breaks the plan's 30% limit.
- With no trading costs at all, ridge made $1,763. That still trails buying all 14 names ($2,773) and SPY.
- Ridge's profit ranged from $198 to $812 depending on which day the five-session cycle began.
- The bad-case forecast is the most useful part. 9.7% of outcomes fell below it against a target of 10%, slightly better than a plain volatility rule. It was too optimistic in 2018 (15.7%) and 2022 (15.2%).

## Limits

- Fourteen names cannot say anything about the whole S&P 500. The five companies were picked knowing they survived.
- The prices come from an unofficial Yahoo address, and rights to train on them have not been confirmed. Cboe fear indexes were left out for the same reason.
- The account replay charges a full round trip every five sessions, even for names it keeps. It uses opening prices as fills and leaves out the plan's drawdown rules.
- Worst falls are measured every five sessions for the strategies and daily for SPY, so the strategies' true falls may be deeper.

## Files

Each run saves its prices, models, forecasts and settings in `runs/`, and every trial is logged in `runs/register.jsonl`. These stay on this PC. `train.py --check RUN` confirms a saved model still gives the same forecasts.
