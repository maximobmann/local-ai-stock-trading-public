# First news reader

[Master plan](../README.md) · [Local training](training.md) · [First price model](first-run.md)

**Result, 2026-12-21: the 9070 XT trained a working practice reader in 18 minutes.** It judges whether a headline is bad, neutral or good for the market. It copies the scores of the bigger local AI (Qwen) in Options-Bot, so this shows how well it imitates Qwen, not whether it can make money.

Run `reader-20261221-223708` started from DistilBERT, as proposed in [local training](training.md).

## Test on the newest 494 headlines

A score of 1 is perfect. The score averages bad, neutral and good equally, so always answering "neutral" gets 0.28.

| Reader | Score | Same answer as Qwen |
| --- | ---: | ---: |
| Always "neutral" | 0.28 | 73% |
| Word counter | 0.62 | 76% |
| DistilBERT with only a new answer layer | 0.63 | 76% |
| **DistilBERT trained on the 9070 XT**, average of three tries | **0.67** (0.65 to 0.69) | **77%** (74% to 81%) |
| Qwen answering again, as a guide to the best possible | 0.83 | 88% |

- **Probably better, not proven.** The lead over the word counter could be anywhere from -0.01 to +0.10.
- **Weakest at good news.** On average it found 55% of the headlines Qwen called good (42% to 65%), against 72% of the bad ones.
- **More examples help, more passes do not.** On the headlines used to choose settings, it scored 0.46 with 125 examples, 0.59 with 500, 0.66 with 1,000 and 0.70 with all 2,305. Two passes worked best.

## Qwen's second opinions

Qwen scored all 3,293 headlines two more times, in newly shuffled groups. Settings were fixed beforehand, with five tries of each kind.

- **Qwen disagrees with itself.** It gave the same bad, neutral or good answer all three times for 77% of headlines.
- **There is still room to improve.** The reader scores about 0.67 on the test headlines, against 0.83 for Qwen's own second try.
- **Learning from all three answers is not proven better.** It scored 0.68 instead of 0.66 on the test headlines, and the true difference could be anywhere from -0.003 to +0.029. These test headlines had already been used once, so a fair check needs new ones.

`more_examples.py test` compares all the readers on new headlines once 300 have arrived. There were 145 on the morning of 2026-12-22.

## Invented headlines did not help

Overnight, Qwen invented 3,040 headlines and scored them itself. The reader was retrained with different amounts added to the real ones, three tries each. These scores are on the headlines used to choose settings, not the final test.

| Invented headlines added | Best score |
| ---: | ---: |
| 0 | 0.705 |
| 1,000 | 0.704 |
| 2,000 | 0.691 |
| 3,059 | 0.706 |

The 3,059 include 20 from a trial run, minus one near-repeat. The differences are too small to mean anything, so the first reader stays the one to use. More real headlines should be worth more than invented ones.

## Limits

- **Keep this reader out of any test on 2025 or later.** Its headlines are from December 2026, inside the plan's unseen final period.
- The labels are an AI's opinions, not checked by a person and not based on what prices did.
- Rights to train on these news feeds have not been confirmed. Use it as practice only.
- It has never read a company filing. That is the next step: 1,320 SEC reports from 2012 to 2024 are now in `data/filings.jsonl`. `collect-reports.bat` collects them again if needed. It asks for a contact email and sends it only to the SEC.

## Setup

The graphics card software is in `%USERPROFILE%\reader-gpu`, because this folder's path is too long for some of AMD's file names. It uses PyTorch 2.15.0 with ROCm 10.2.0, installed from `https://stable.repo.amd.com/rocm/whl-next/` as `torch[device-gfx1201]`, plus `transformers`, `safetensors` and `scikit-learn`.
