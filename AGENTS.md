# Instructions for AI helpers

The owner wants this project's models trained on a Windows PC with an RX 9070 XT. Explain things to the user simply. The full plan is in [README.md](README.md) and [docs/roadmap.md](docs/roadmap.md); read those and the two result pages before starting.

## Where things stand (2026-12-22)

| Piece | Code | Result |
| --- | --- | --- |
| Price model (CPU) | `train.py` | Works, but does not qualify for trading: [first-run.md](docs/first-run.md) |
| Practice headline reader (GPU) | `train_reader.py` | Scores 0.67, word counter 0.62, lead not proven: [first-reader.md](docs/first-reader.md) |
| Invented headlines | `more_examples.py` | Did not help |
| Learning from repeated Qwen answers | `second_opinions.py` | Not proven better |
| SEC reports | `collect_filings.py` | 1,320 collected in `data/filings.jsonl`, **not used for training yet** |

## Next job: a reader for SEC reports

Follow phase 4 of the roadmap and "News reader" in [docs/training.md](docs/training.md).

1. **Learn the kind of event** from `text`, using `kind` as a rough label (it comes from the company's own item codes). Remove any leftover item headings first, or the reader can cheat. Drop the 12 empty texts, and look at the 54 that are under 200 characters.
2. **Split by date, never at random.** For example, learn from 2012-2020, choose settings on 2021-2022, and test once on 2023-2024. Also check it on companies it has not seen.
3. **Start with a word counter**, then try DistilBERT. `train_reader.py` has working GPU training code to reuse. Keep the bigger model only if it is clearly better over several seeds.
4. **Then guidance** (raised, maintained, cut, withdrawn, absent, unclear). This is the useful part and needs about 200 reports labelled with prices hidden. Ask the owner to check the labels.

The reports cover 39 of the 40 companies in the script; none were saved for XOM. The companies were hand-picked, so results do not describe the whole S&P 500.

## Rules

- **Never load, score or tune price models on anything from 2025-01-01 onward.** It is saved for one final test.
- **Never use the headline reader in a model tested on 2025 or later.** Its headlines are from December 2026.
- **No live trading, broker connections, purchases or subscriptions.** None are authorized.
- Do not tune on test results. Record every trial, including failures, in `runs/register.jsonl`.
- Do not upload prices, headlines or models trained on them. Their rights are unconfirmed. SEC reports are fine.
- Never write the user's email in code, docs or commits. `collect-reports.bat` asks for it when needed.
- Work on your own branch. Do not run two GPU jobs at once; Options-Bot also loads Qwen when the PC is idle.

## Setup

- **CPU:** create `.venv` with Python 3.13, then `.venv\Scripts\python.exe -m pip install -r requirements.txt`. Test with `.venv\Scripts\python.exe -m unittest`.
- **GPU:** already installed at `%USERPROFILE%\reader-gpu`; run scripts with `%USERPROFILE%\reader-gpu\Scripts\python.exe`. Versions are in [first-reader.md](docs/first-reader.md). `gpu_test.py` is a one-minute check.
- **GPU settings:** `TORCH_BLAS_PREFER_HIPBLASLT=0` prevents training crashes on this card. `train_reader.py` sets it before loading PyTorch; new scripts must too.
- **Only on the owner's PC:** `runs/` (trained models and logs) and `%USERPROFILE%\Options-Bot\data\market.db` (prices and headlines; read only). From a fresh download, only the SEC reports are available, so the price and headline scripts will not run there.
