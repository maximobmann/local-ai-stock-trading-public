# Overnight research · night-20261222-232611-96ecbe

**STOPPED** · 8 of 10 trials verified · 2026-12-22T23:29:12-05:00

Local practice only. No model was deployed. No account was connected.

The session stopped on request after 3 minutes and 1 second. The second neural trial was interrupted and the third never started. The eight-hour limit was unused beyond that point.

## Run notes

The GPU lock check triggered CPU fallback. The cue classifier scored highest on 2022 passages. Review the provisional labels before drawing conclusions about real filings.

## Five-session price model

Locked before 2021–24 scoring — **ridge**.

No challenger passed every development check. The original ridge model remains the reference.

Median simulated net gains in dollars on $900 across five start offsets. Worst decline uses observed opens and closes. Costs are 0.10% per side on position changes with the same sizing rules for each strategy.

| 2021–24 validation | Net | Double costs | One session late | Worst decline |
| --- | ---: | ---: | ---: | ---: |
| ridge | +209.39 | +127.39 | +175.21 | 11.8% |
| equal | +407.01 | +389.67 | +388.19 | 9.3% |

Rank correlation 0.0163 with a 95% block bootstrap interval from -0.0165 to 0.0535.
SPY held for comparison gained 624.12 dollars with 26.3% worst open-price decline.

The price model did not improve on equal starting weights.

The basket includes five stocks and nine funds. These years have been examined previously. The simulation omits intraday extremes, operating costs and live execution. No 2025 or later prices were used.

### Earlier price comparisons

| 2015–20 | Rank | Median net | Worst decline |
| --- | ---: | ---: | ---: |
| ridge | 0.0226 | +264.77 | 14.8% |
| slow | 0.0263 | +113.77 | 14.9% |
| shrunk | 0.0030 | +124.89 | 13.9% |
| fast | 0.0090 | +114.17 | 14.6% |
| tree | 0.0338 | +145.70 | 14.3% |

## Management guidance

0 of 393 passages have imported confirmations. Unconfirmed labels remain provisional.

Training uses 194 SEC passages through 2020. Stop decisions use 2021 only. Macro F1 weights each represented class equally. The separate 17 examples were deliberately selected for explicit cuts and withdrawals.

| Reader | 2021 F1 | 2022 F1 | 2022 correct | Cuts | Withdrawals |
| --- | ---: | ---: | ---: | ---: | ---: |
| words | 0.371 | 0.532 | 76/96 | 1/8 | 5/9 |
| cues | 0.868 | 0.853 | 89/96 | 8/8 | 8/9 |
| reader-1 | 0.521 | 0.353 | 65/96 | 6/8 | 9/9 |

- reader-1 used CPU, finished 8 epochs and retained epoch 8.

The 2022 data was used in previous studies. The 2023–24 filing test stays reserved. These are passage-level classification scores, not return forecasts.

