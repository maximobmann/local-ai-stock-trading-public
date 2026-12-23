# Overnight research · night-20261222-232611-96ecbe

**Complete · 10 of 10 jobs verified · December 22, 2026**

The cue-based reader classified 89 of 96 SEC passages correctly. The three DistilBERT runs classified 63 to 66 correctly. The price model earned $197.62 less than equal starting weights in the median simulation. No model was deployed and no account was connected.

The session resumed at 11:36:27 p.m. Eastern with eight jobs saved and finished at 11:39:09 p.m. The queue finished before the eight-hour limit. All three neural runs used CPU. All 45 saved files passed local checksum verification.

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
| reader-2 | 0.437 | 0.295 | 63/96 | 3/8 | 9/9 |
| reader-3 | 0.404 | 0.333 | 66/96 | 3/8 | 9/9 |

The cue classifier scored 0.853 macro F1 on the 2022 passages. The median across the three DistilBERT runs was 0.333. All three detected every withdrawal in the targeted set, but two missed five of eight cuts.

| DistilBERT run | Epochs completed | Epoch selected using 2021 |
| --- | ---: | ---: |
| reader-1 | 8 | 8 |
| reader-2 | 6 | 4 |
| reader-3 | 5 | 3 |

Previous studies used the 2022 data. The 2023–24 filing test stays reserved. The reader classifies passages. Its score does not establish whether the classifications improve trading returns.

Review the provisional labels before further training, particularly the distinction between cuts and withdrawals.
