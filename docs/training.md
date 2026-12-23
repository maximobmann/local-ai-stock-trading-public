# How you would train the models locally

[Master plan](../README.md) · [Roadmap](roadmap.md) · **Local training** · [Research and data](research.md) · [Validation and safety](validation.md)

**You will train the prediction models from scratch and fine-tune an existing language model on your own computers.** You will be able to save, retest and replace the weights yourself. The specific models, settings and hardware assignments below are proposals.

## One example from raw news to a training label

Imagine a company reports record revenue after Monday’s close but lowers next quarter’s sales forecast. You mark the forecast as **cut** and save the sentence that supports it. The record revenue and weaker outlook are separate facts. Hide future prices during this step.

Suppose the stock closed at $100 and the first feasible Tuesday entry is $94. Five trading sessions later the exit price is $95.88. With no dividends, that is a 2% gain from entry. The earlier 6% drop was already over before you could trade. If the benchmark gained 1% and the round trip cost 0.20% of entry value, the stock earned 1.80% net and beat the benchmark by 0.80 percentage points before any benchmark costs.

That one example gives you a lower forecast, a positive realized trade and a positive relative return. The text model should learn the first fact. The trading models should estimate the latter outcomes using only information available at decision time. All figures here are illustrative.

## Candidate models and their training targets

### 1. Market baseline • train from scratch

Fit a regularized linear regression, then compare it with gradient-boosted decision trees. Use trailing returns relative to the sector, price gaps known at decision time, trading volume, volatility and liquidity. Fit all transformations using training dates only.

Predict returns from the first feasible entry through the exit. Start with five sessions as the proposed primary test and use one and ten sessions to check how quickly the effect fades. Compare ranking quality and actual portfolio returns after costs. Keep the linear model if the trees add no consistent benefit.

### 2. News reader • fine-tune locally

Give the news reader the company name and relevant text. Train it to identify the event and whether management raised, maintained, cut or withdrew guidance. Allow separate labels for unclear and absent guidance. Store the metric and forecast period so a revenue cut is distinguishable from a profit increase.

Use filing item codes directly when available. They can also supply rough labels for text without codes. Strip headings and codes before training a classifier on those labels. Check it separately on actual headlines before relying on it outside filings.

Start by labeling a pilot of 200 distinct events with prices hidden. Review a sample twice and record disagreements. Expand underrepresented classes before training. Keep a separate, naturally distributed sample for testing. The pilot estimates labeling effort and class balance. It is not a claim that 200 examples are sufficient.

Compare precision and recall for each event type and the average F1 score across classes, which balances missed events against false alarms. Check mistakes on negation, repeated stories, multiple companies, and comparisons against old forecasts. Keep duplicates from crossing data splits.

#### Proposed first fine-tuning run

**Choose a starting model.** For English text, try [DistilBERT](https://huggingface.co/distilbert/distilbert-base-uncased) under Apache 2.0. The [original study](https://arxiv.org/abs/1910.01108) reports a model 40% smaller than BERT. If memory is tight, try [Microsoft MiniLM](https://huggingface.co/microsoft/MiniLM-L12-H384-uncased), with 33 million parameters and an MIT license. Pin the exact model and tokenizer versions. Check that those weights were public before the final test period.

**Review permissions.** [ProsusAI FinBERT](https://huggingface.co/ProsusAI/finbert) lists a noncommercial license for the weights themselves. Leave it out of the proposed trading system unless the intended use is cleared. Check training rights for each news source separately.

**Set up a comparison.** Train a simple word and phrase classifier using TF-IDF and logistic regression. Then train only a new classification layer on the fixed language model. Finally update the language model itself. Use identical event groups and dates in all three tests to measure how much the extra training buys you.

**Start small.** Use a maximum of 256 tokens per excerpt, a learning rate of 0.00002, two passes over the training set and an effective batch of 16. For instance, process four excerpts at a time and accumulate gradients across four batches before one update. These trial values adapt a [text classification example](https://huggingface.co/docs/transformers/en/tasks/sequence_classification). Measure memory and time locally. Check that shortening long filings preserves the sentence that supports the label.

**Repeat the run.** Use three fixed random seeds and report the range and median of results. [Dodge and colleagues](https://arxiv.org/abs/2002.06305) found that initialization and the order of examples can materially affect fine-tuning. Select settings on validation dates only. Compare each text model with the price-only strategy on later dates after costs. Retain the simpler approach if gains disappear.

### 3. Market fear and downside risk • calculate indicators, then train a risk model

Compare a simple trailing volatility estimate with a model predicting the lower end of the return range, such as the tenth percentile. Inputs could include the fraction of stocks falling, recent market losses, changes in expected volatility and the proportion of negative stories across unrelated companies. Compute each using data available at the cutoff.

Check whether about one in ten outcomes falls below the predicted tenth percentile on unseen dates. Check again during turbulent markets. Compare portfolio drawdowns at similar average exposure. Measure how often reducing positions also misses rebounds.

### 4. Combined return model • train from scratch

Refit the market baseline with event type, magnitude when measurable, novelty, news age, known price reaction and the market risk indicators. Generate text and risk predictions for training rows using models fitted only on older data. Otherwise the combined model could learn from answers seen during training.

Train a separate forecast for each selected holding period. Estimate what each feasible trade could earn in dollars after expected costs, including the option to hold cash. Keep uncertain forecasts and predicted downside visible. Use the same cash and loss constraints across candidates.

**Choose the trading rules by portfolio profit.** Replay all overlapping positions together with realistic fills. Keep estimates used to select trades separate from the costs charged in the simulation, so the same cost is never deducted twice. Compare the ending net value for each starting balance over identical dates. A better news classification score or a higher percentage of winning trades alone cannot win this comparison.

### 5. Trade decisions • explicit rules

**Adaptive sizing.** For each company, start from a positive forecast after expected trading costs. Estimate uncertainty from the model’s errors on earlier unseen dates. Compare the candidate’s downside, recent volatility and overlap with existing holdings. A positive headline score alone cannot justify a larger position.

**Proposed test.** Compare equal allocations, allocations scaled down for volatility, and allocations based on expected net return discounted for uncertainty and correlated holdings. Use the same eligible signals, dates and hard limits. Compare final net dollars, turnover, drawdown and how often each limit blocked an order. Keep the test set untouched while selecting the settings.

**Enforce caps outside the model.** Subtract the value of shares already owned and committed purchases from each relevant limit. Calculate the smallest remaining allowance across company, sector, portfolio and spendable cash. Apply the current drawdown reduction to the eligible order. Skip a purchase if any allowance is exhausted, data is stale or rounding would breach a limit. Do not automatically reallocate unused dollars to riskier trades.

The main strategy can buy, hold, reduce, exit or skip. Its position must stay at or above zero. Before any sale, subtract pending sales from the shares held. Recheck remaining quantities after partial fills. A negative forecast for an unowned stock leaves the main portfolio in cash for that opportunity.

The short simulator reads the same forecast but tracks borrowed shares, costs, dividends, cash and results in a separate ledger. It has no route to a live broker. Turning the simulator on or off must leave long-only orders, holdings and results identical.

**Test case.** If the account holds 0.40 shares and a sale of 0.15 shares is pending, the main strategy can sell at most 0.25 more. With no shares owned, it can sell zero. Test that repeated signals and delayed fills never push holdings below zero. Keep simulated short profits out of the long-only score.

**Proposed small-account simulation.** Replay the same forecasts at $500 and $900 with no borrowed cash. For example, a $50 allocation at $200 per share buys at most 0.25 shares before costs. A whole-share simulation leaves the $50 in cash. Never round up past the risk limit. Model fees, minimums, precision and execution timing using the chosen broker’s rules. The [SEC explains how fractional share execution varies](https://www.investor.gov/introduction-investing/general-resources/news-alerts/alerts-bulletins/investor-bulletins/fractional-share-investing-buying-slice-instead-whole-share).

**Cash availability.** Track settled cash, pending orders and unsettled sales separately. As a conservative test, use only settled cash for new entries. Apply the settlement calendar appropriate to the period and market. [FINRA describes the current US cash-account rules](https://syndication.finra.org/content/frequent-intraday-trading-understanding-basics). Record trades skipped for lack of available cash.

**Preserve risk history.** Keep the account peak and any 30% breach across training runs. Flag a strategy that reaches the cutoff and preserve its subsequent simulated results. Compare reductions at the warning and recovery stages using a limited list of settings chosen before testing. Live limits still require approval.

**Automation.** After [validation and separate authorization](validation.md), one designated computer would place routine long-only orders automatically. Training machines can finish or fail independently. Trading uses a saved, approved model. A new training run cannot replace it automatically.

## How you would train the hybrid system

Start with swing trading. Reuse the same company records, news reader and dated inputs across all four timeframes. Train separate return and downside models because a headline can predict a short bounce and a longer decline. The following training settings are proposals for testing.

| Timeframe | First target to test | What the model can learn | Main check |
| --- | --- | --- | --- |
| Swing · 1–10 trading days | Five sessions | Fresh news, price gaps, volatility and sector trends | Does news improve the price-only model after the opening move? |
| Position · 20–60 trading days | 40 sessions | Changes in guidance, earnings trends and crowded announcement days | Does the effect persist after the first ten days? |
| Long term · 3–12 months | Six months | Momentum, margins, cash flow and changes between filings | Does news add value over simple momentum and holding the index? |
| Intraday · 15 minutes–6 hours | 60 minutes | News arrival time, spread, volume and the move before entry | Does any profit remain after measured delays and execution costs? |

**Create the labels yourself.** Save the time each input first became usable. Measure total return from the first realistic fill through the intended exit, with splits and dividends handled once. Also record the worst decline during the trade. Keep raw returns and trading costs separate so the final account deducts each expense once.

**Train in time order.** Refit the linear baseline, boosted trees and downside model for each horizon using the same decision dates within each comparison. Exclude every training example whose outcome was still unknown at the next test boundary. Keep the original versions of filings, forecasts and text models for replay.

**Choose the order of work.** After swing validation, test position trades using daily data. Begin saving long-term predictions early so their outcomes have time to mature. Intraday work depends on reliable receipt times, quotes and broker checks. None of the later models needs to delay the first swing test.

### Evidence for each extension

**Position trades.** [Hirshleifer, Lim and Teoh](https://conference.nber.org/confer/2006/bef06/hirshleifer.pdf) found stronger drift after earnings news on days with many competing announcements. Compare busy and quiet days, controlling for the initial move. If historical analyst estimates are unavailable, mark the earnings surprise unknown and test disclosed guidance changes separately.

**Longer holdings.** [Jegadeesh and Titman](https://onlinelibrary.wiley.com/doi/abs/10.1111/j.1540-6261.1993.tb04702.x) found momentum over three to twelve months in portfolios that bought winners and sold losers. Test the long side alone against simple benchmarks. A year of overlapping forecasts gives little independent evidence about a twelve-month holding period.

**Intraday trades.** [Chordia, Green and Kottimukkalur](https://academic.oup.com/rfs/article-abstract/31/12/4650/4956248) observed reactions within five milliseconds in two highly traded instruments around macro announcements. That result concerns SPY and E-mini futures. Test whether company news leaves any opportunity at the slower speeds your equipment and feeds actually achieve.

**Feed choice.** [Alpaca Basic](https://docs.alpaca.markets/us/docs/about-market-data-api) lists real-time IEX data with 30 streaming symbols. Test a watchlist selected before the session from eligible S&P 500 stocks, reserving capacity to monitor existing holdings. Replay that precise selection rule in history. The broader $99 monthly feed would cost $1,188 a year. Require any version that depends on it to cover that expense.

### Adaptive capital allocation

**Give each strategy a separate record.** First simulate each one with the same starting balance and compute its daily percentage return including idle cash, open positions and trading costs. Use only predictions made with earlier information. These records describe competing strategies. The combined account starts with one balance.

**Compare three policies.** Run swing alone, equal budgets across qualified strategies and adaptive budgets. [DeMiguel, Garlappi and Uppal](https://academic.oup.com/book/16560/chapter-abstract/173272857) found no consistent advantage over equal weights for 14 allocation models across seven datasets. Their study motivates the comparison and leaves this particular mix untested.

**First adaptive rule to backtest.** At month end, use each qualified strategy’s trailing net daily returns, volatility and correlation with the others. Start at equal budgets. Reduce allocations when the strategy has recently lost money, duplicates another exposure or has performed poorly under comparable market stress. Hold any unused budget in cash. Freeze the inputs before the next session.

**Optional model you would train from scratch.** With enough completed months, fit a regularized regression to predict each strategy’s next month of net return. Use prior results, drawdown, overlap and market stress observed at the decision date. Test gradual budget changes against the simpler rule. Skip this model if too few independent months remain for a meaningful test.

**Rebuild the account trade by trade.** Use the budgets to calculate target holdings. Reprice existing shares, reserve open orders and enforce all limits together. Record shared operating costs once and charge actual simulated trades after resolving conflicting requests. Track the net result of each strategy and reconcile their combined profit and cash to the account.

**Decide whether an addition earns capital.** Compare the full system with the same system minus that horizon using identical dates and costs. Require credible extra net dollars on unseen data and in forward testing, positive combined profit and a drawdown below 30%. Check that the adaptive version improves on equal budgets and swing alone. If evidence is weak, keep the candidate in simulation with zero real allocation.

## What you would run on each computer

- **RX 9070 XT desktop, available continuously.** This PC reports Windows 11 Home, a Ryzen 7 9800X3D with eight cores, 32 GB of system RAM and about 1.5 TiB free on C at the time of planning. You reported 16 GB of GPU memory. Proposed tasks include preparing daily data, fitting the market models on the CPU, running the approved models and managing the order connection. Schedule heavy research outside trading hours.
- **Friend’s RTX 2070 SUPER desktop, optional.** The system has 32 GB of DDR4 RAM. [NVIDIA lists 8 GB of GDDR6](https://www.nvidia.com/content/nvidiaGDC/gb/en_GB/geforce/graphics-cards/rtx-2070-super.html) for the standard card. Confirm the processor, operating system, storage and driver before use. With permission, repeat an experiment on [public SEC filings](https://www.sec.gov/about/webmaster-frequently-asked-questions). Record the results separately. Daily trading and training must work without it.
- **RTX 5060 laptop, available intermittently.** The laptop has 8 GB of GPU memory and 16 GB of DDR5 system RAM. Use it for scheduled fine-tuning of the compact news reader. Confirm its operating system, CPU model, free disk space and [CUDA compatibility](https://developer.nvidia.com/cuda/gpus) before selecting a PyTorch build. Train while plugged in and test that a saved run resumes after shutdown.
- **Mac, reported 16 GB, available intermittently.** Review labels, generate reports or repeat data checks. Confirm the chip and memory configuration before assigning GPU work. [Apple’s PyTorch guide](https://developer.apple.com/metal/pytorch/) identifies the supported hardware and operating system.

**Manage system RAM separately from GPU memory.** Keep the full archive on the primary desktop. Prepare dated training and evaluation files there, then copy only the permitted inputs for the current experiment. On the laptop, use [disk-backed datasets](https://huggingface.co/docs/datasets/about_arrow) to read examples in batches. Record peak system RAM, GPU memory, free disk space and throughput separately.

**If the laptop runs out of memory.** Reduce the number of excerpts processed together from four to two, then one. For an effective batch of 16, accumulate gradients over four, eight or sixteen steps respectively, following the [Hugging Face guide](https://huggingface.co/docs/transformers/main/grad_accumulation). If needed, test MiniLM or train fewer layers. Time the CPU fallback on the Ryzen desktop before estimating the full job. No throughput or memory test has been run.

**Why the largest GPU is optional for training.** AMD lists the RX 9070 XT in its [Windows compatibility matrix](https://rocm.docs.amd.com/projects/radeon-ryzen/en/latest/docs/compatibility/compatibilityrad/windows/windows_compatibility.html). Its [ROCm 7.2 Windows limitations](https://rocm.docs.amd.com/projects/radeon-ryzen/en/latest/docs/limitations/limitationsrad.html) explicitly exclude machine learning training. Check the exact release before using a newer build. If faster training is needed, investigate a supported Linux or [WSL setup](https://rocm.docs.amd.com/projects/radeon-ryzen/en/docs-7.2/docs/compatibility/compatibilityrad/wsl/wsl_compatibility.html) separately. The initial design requires no operating system changes.

**Keep forecasting independent.** Transfer the approved weights, tokenizer, input definitions, model version and test examples together. Confirm predictions on the main desktop match the training machine within a recorded tolerance. Measure CPU time on a busy news day. Test GPU acceleration only if needed. Keep the last approved local version available. A failed training job must have no effect on daily decisions.

**Measure costs and reliability.** Compare idle and active power, elapsed time and peak memory on each machine doing useful work. Do not pool GPU memory. Keep training on hardware you control reproducible without the friend’s machine. Limit any outside experiment to public, reusable inputs and compare summary scores. Repeat promising results on your own hardware before deployment.

## Your training checklist

1. **Prepare.** Follow a machine-specific setup guide. Verify the environment with a small local training run, save and reload a checkpoint, and record peak memory, examples per second and elapsed time. Estimate the full run from those measurements.
2. **Freeze the data.** Save sources, permissions, timestamps, company and share identifiers, corporate actions and split dates. For each decision, confirm the stock was then in the S&P 500. Check a sample around membership changes. Keep stories and corrections about one event together.
3. **Make labels.** Review text examples yourself. Generate price labels from the realized entry and exit on the exchange calendar. Exclude outcomes that have yet to mature. Account for dividends, splits, halts and delistings. Omit a training row when its exit overlaps the next evaluation period.
4. **Train.** Run the baseline first. Add one candidate at a time. For each model, document the exact launch steps, settings, random seed, progress indicators, checkpoint location, resume procedure and lower-memory fallback. Keep data, weights and logs local.
5. **Compare.** Look at predictions saved before outcomes became known. Compare the new version with the previous one and the price-only baseline. Record unsuccessful runs too. Lock the final settings before opening the last test period.
6. **Reproduce and maintain.** Reload the model in a clean environment and reproduce sample predictions within a stated tolerance. Run new versions alongside the current one on paper. Retrain on a schedule only after enough new labels mature. Keep the previous version available for rollback and require your approval to replace it.

**What a complete handoff should let you do.** Starting from a clean setup, you can prepare the allowed data, label a sample, train each chosen model, resume after an interruption, explain the test results and restore an earlier version without a hosted training service.
