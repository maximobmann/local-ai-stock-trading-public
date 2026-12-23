# AI Stock Trader · Overnight training

**Ready for a one-time local run. Nothing is scheduled.** Open `overnight.bat` inside the local stock trading repository. Opening the menu does not start training.

| Choice | What happens |
| --- | --- |
| 1 | Start a new session with automatic GPU checks. The maximum duration is eight hours. |
| 2 | Resume the latest session. Verified trials are skipped. An incomplete trial restarts from its beginning. A completed session stays closed. |
| 3 | Display the latest report. This works during a run too. |
| 4 | Stop the latest active session. Use a second copy of the menu to request this. |
| 5 | Check the local data, available disk space and GPU conflicts. |
| 6 | Start a new session using only the CPU. |
| Q | Close the menu. |

Leave the training window open. Codex can be closed. The runner requests that Windows stay awake while training, allows the display to turn off and releases that request on exit. Manual sleep, shutdown and sign-out can interrupt training. A resume starts a fresh time budget. Nothing runs on a schedule or automatically starts again after a reboot.

## What runs

The runner snapshots the reviewed labels and records the source and data hashes. It works offline with the desktop's existing Python environments and cached models. It does not contact a broker, change Options-Bot, trade, fetch new market data, publish files or promote checkpoints.

1. **Guidance baselines.** Fit a word classifier and a classifier that also considers the language around forecasts, such as negation and references to earlier guidance.
2. **Price candidates.** Compare the original ridge model, three other regularized models and a small boosted tree. Each annual fit uses outcomes that ended before that year's first decision. The primary target is the five-session return beginning at the next open.
3. **Later price comparison.** Use only 2015–20 to select a challenger. Require a better average rank correlation than ridge, wins in at least four of six years, higher positive net gain than both reference strategies and a decline below 30%. Otherwise retain the ridge reference. Score the locked choice on 2021–24 and compare it with equal starting weights, double costs and a one-session delay. The ten-year target remains seven annual wins over ridge. Prices from 2025 onward stay excluded.
4. **Neural guidance reader.** Train the last two DistilBERT blocks and the classifier head using three fixed seeds. Each seed gets up to eight epochs. Keep the best 2021 validation checkpoint, stopping after two epochs without an F1 improvement greater than 0.002. The 2022 passages and 17 selected cut and withdrawal examples are scored separately after that selection. SEC filings from 2023 onward stay excluded.
5. **Report.** The supervisor updates `morning.md` after each trial. It includes the earlier and later comparisons, difficult cases, device used, failures and links to saved local results.

The full queue contains ten jobs. Training stops when the queue finishes, even if most of the eight hours remain. Repeating the same trials on unchanged inputs offers little evidence. All comparisons are research results on previously studied data.

## Device and interruption handling

Price models use the Ryzen CPU. Neural workers use the RX 9070 XT only after checking for an active Options-Bot collector, Rocket League, loaded Ollama models, ROCm availability and free video memory. These checks cover known conflicts. They cannot detect every application. If activity is detected during the neural trial, it is retried on CPU. CPU-only mode avoids the GPU checks. The only network probe in automatic mode is a read-only request to local Ollama on this PC.

The supervisor prevents duplicate runs, checks for at least 3 GiB free before each job, keeps failed attempts separate and verifies saved model predictions. The three main scripts are `overnight.py`, `night_models.py` and `night_reader.py`. Shared input and report handling live in `night_data.py` and `night_report.py`.

Each session has a unique directory under `runs\overnight`. The file `latest.json` points to the most recent session. The plan, state, event log, checkpoints and worker logs stay there. Results are also recorded in `runs\register.jsonl`. A modified checkpoint, code file or data snapshot blocks resume. A new session uses the current code and the pinned input snapshots.

## Optional label review

The review page exports `confirmed-guidance-v2.json`. To use it in a new session, put the export in the repository's `data` folder. The runner accepts confirmed labels for known IDs only. It cannot change a passage or its train/validation split. The unconfirmed rows stay provisional. The current set contains 194 training passages, 86 for early stopping, 96 for later validation and 17 targeted checks.

## Command-line controls

In PowerShell from the project folder, these commands are alternatives to the menu. Run only the one you want.

```powershell
.\.venv\Scripts\python.exe overnight.py check
.\.venv\Scripts\python.exe overnight.py start --hours 8
.\.venv\Scripts\python.exe overnight.py start --cpu --hours 4
.\.venv\Scripts\python.exe overnight.py status
.\.venv\Scripts\python.exe overnight.py stop
.\.venv\Scripts\python.exe overnight.py resume
.\.venv\Scripts\python.exe overnight.py report
```

Use `--session NAME` with status, stop, report or resume for a particular run folder. For a limited verification, use `start --quick --cpu`. That checks two price candidates, the locked price replay, both text baselines and one neural epoch. It is a functional test only.

**Local environments** — `.venv` for price and baseline tasks, `%USERPROFILE%\reader-gpu` for DistilBERT. The local archives and both environments are required to reproduce the full run.
