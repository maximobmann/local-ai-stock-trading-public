# Roadmap from your first local training run to paper trading

[Master plan](../README.md) · **Roadmap** · [Local training](training.md) · [Research and data](research.md) · [Validation and safety](validation.md)

**The first milestone is a five-session forecast you can reproduce for one S&P 500 stock.** It should show when a disclosure arrived, what the system knew, when you could first trade and what happened after costs. Repeat across historical members before judging profitability.

These are recommended defaults for the [local trading plan](../README.md). Each phase can stop with a useful result, including evidence that a model costs more than it earns. No purchase or account connection is part of this outline.

## What to build and verify in order

### 1. Prove the data is usable

**Start on the RX 9070 XT desktop.** Inventory free disk space. Sample one month of data and measure its size before estimating storage for the archive, features, checkpoints and a backup. Use a local Python environment, Parquet for historical data, DuckDB for research queries and SQLite for the single machine’s order and experiment records. Keep paper and live records separate.

**Pilot the hardest cases.** Select about 20 historical members across sectors, including a removal, a ticker change, a stock split, an after-hours filing and a corrected story. Record source, permissions, permitted retention, permanent security ID, company ID, membership dates, publication, first observed time and revision. Track missing values and processing delays. Keep original timestamps in UTC and use the exchange calendar for session boundaries.

**Pass when** you can reconstruct what was knowable at a given time, explain every missing observation and match sample returns by hand. A correction must never change a stored earlier prediction. Exclude feeds without appropriate rights. Incomplete historical membership blocks performance claims about the full index.

### 2. Build a small, honest trade simulator

**Set the clock.** For a reproducible daily pilot, freeze inputs at 8 p.m. US Eastern on the preceding trading day. Compute after that cutoff and submit no earlier than the next regular session. Weekend news after Friday’s cutoff waits for the next snapshot. Record that delay. If only daily data is licensed, treat the next open plus friction as an estimate and stress a later entry. Never use that opening gap to select an order filled at the same open.

**Define the outcome.** For the five-session test, enter at the first feasible price on session one and target an exit at the same time on session six. On a halt, keep the position and record the actual next exit. Credit dividends and apply splits once. Show both the absolute return and the difference from a matching sector or broad-market return.

**Pass when** the simulator can explain each dollar of ending equity. Hand-check cash, fractional shares, rejected orders, unfilled sales, fees, dividends, gaps and removals. Replay cash, a broad total-return index and a simple price trend rule alongside the portfolio. Measure higher costs and delayed fills before trusting daily estimates.

### 3. Train the first return and downside models yourself

**Make the first table.** Use one row per eligible stock and decision date. Start with past 1, 5, 20 and 60 session returns, sector-relative performance, trailing volatility, dollar volume and known gaps. Leave future outcomes in a separate table. Join them only for training or scoring completed decisions.

**Run two return models.** Fit a standardized ridge regression first. Try [histogram gradient boosting](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.HistGradientBoostingRegressor.html) on the CPU with 100 iterations, 15 leaves per tree, learning rate 0.05 and random early stopping disabled. Compare 50 and 100 iterations on later validation dates only. For downside, change the loss to quantile and target the tenth percentile. These settings are a small initial experiment.

**Pass when** a saved run reproduces sample forecasts, the model cannot see any outcome crossing the training boundary, and you have measured return error, daily ranking quality, downside coverage and net portfolio results. Keep a poor baseline as a comparison. It does not qualify for trading.

### 4. Train the news reader and test market fear

**Do the labeling on your own machine.** Begin with 200 distinct events and hide subsequent prices. Record event type, company, direction of guidance, forecast period, supporting sentence, and whether the answer is unclear. Keep related updates in the same evaluation group. Measure how long it takes to label the first 25 events to plan the remaining work.

**Run the [local training sequence](training.md).** Compare a simple word classifier, a frozen encoder with a trained output layer and a locally fine-tuned DistilBERT on the RTX 5060. Save tokenizer, weights, label map and evaluation report. Verify the same sample predictions on the desktop with the laptop offline.

**Isolate what adds value.** On identical dates compare market inputs alone, market plus news, market plus fear and all three. Use only earlier training periods to generate inputs from other models. Separate a missing feed from a quiet news day. Measure the effect of fear on both stock selection and size. Run a second comparison that matches average invested capital.

**Pass when** the report distinguishes better reading accuracy from extra dollars earned. If a source only helps before it was available, reject that result. If the reader learns filings but struggles on journalism, restrict it to filings until the separate news test succeeds.

### 5. Test the complete swing portfolio

**First decision rule.** Rank eligible stocks by expected return after forecast trading costs, discounted for uncertainty. Prefer cash to a nonpositive opportunity. Scale positive weights down for volatility and shared exposures. Apply the company, sector, cash and drawdown rules last. Compare with equal sizing. Log a concrete reason for every skipped order.

**First exit rule.** Use scheduled exits for a clean timing comparison. Separately test early exits when the expected benefit of holding the remaining term falls below the cost of switching. Never assume the original five-day forecast predicts the final day. Use a matching shorter forecast or keep the scheduled exit. Required risk reductions override both variants.

**Freeze the calendar before model selection.** If ten comparable years are available, reserve the last two for a single final test. Use years 1–4 for initial training, validate on year 5, then expand training one year at a time through validation year 8. Keep only outcomes completed before each boundary. If the overlap of licensed data and model availability is shorter, publish the actual calendar and collect forward data when there is too little history.

**Compare in stages.** First settle the forecast on earlier validation dates. Then compare position sizes and all three limits at $500 and $900. Test the recovery policies on distinct drawdowns. Keep a record of all variants. A final evaluation must cover data unseen by every part of the selected pipeline, including training labels, model choice and thresholds.

**Pass when** the locked candidate earns positive net dollars, stays below 30% drawdown and shows a credible benefit over a simpler feasible trading rule. Show the passive comparison even if it wins. If the candidate merely tracks the market while trailing passive investment after costs, keep it in research. Report the short simulation separately.

### 6. Run forward forecasts and then Alpaca paper trades

**First record without submitting orders.** Save inputs, timestamp, model version, intended trade, available cash, expected price and reason before any outcome. Compare the observed delay and executable quotes with historical assumptions. Recheck whether the strategy still qualifies at the observed cost.

**Then use paper trading only.** Set the same small balance locally and at the broker where possible. Reconcile fills and cash every session. [Alpaca’s paper simulator](https://docs.alpaca.markets/us/docs/paper-trading) omits some effects including latency slippage and market impact. Keep a second estimate with more conservative fills.

**Pass when** the first review covers at least 60 sessions and 30 closed long trades, all [failure drills](validation.md) pass and the adjusted results remain credible. Extend the observation period if necessary. The 30% rule rejects a backtest and triggers emergency action. A gap or outage could still cause larger losses.

### 7. Add other timeframes one at a time

**Use the swing system as the control.** Save longer-term forecasts early. Add position trading first, then whichever of long-term or intraday has sufficient evidence and usable data. Wait for completed long-term outcomes. Require observed news and quote timing for intraday tests. Keep the original trading universe for comparable tests.

**Repeat portfolio validation.** Test both conflict rules under each risk profile. Compare the allocation methods with and without each new strategy. Use fresh holdout data if the swing test has already been examined. If adaptive budgets cannot beat the simpler mix reliably, continue testing them separately. Risk limits apply to the whole account.

**Pass when** the combined strategy improves net dollars on previously unseen dates, survives realistic costs and failure drills, and confirms its behavior in paper trading. Any move to live trading requires its own decision. Never let a model increase its own risk limits.

## What you should have at the end

| Deliverable | What you can check yourself |
| --- | --- |
| Data register and dated snapshots | How each source was licensed, received, revised and joined |
| Training guide and checkpoints | How to start, pause, resume, compare or roll back every model |
| Experiment register | All trials, failed runs, seeds, dates, assumptions and final locked version |
| Portfolio report | Profit in dollars, costs, drawdown, exposure, turnover and benchmark differences |
| Order and alert journal | Every signal, rejection, fill, pause, restart and notification |
| Operating guide | How to pause trading, restore a backup and reconcile with the broker |

**Suggested maintenance.** Check stale inputs, exceptions and balances each session. Review missed events and prediction errors weekly. Check for enough mature labels monthly before retraining numeric models. Review the news reader quarterly or after clear changes in the kinds of events it sees. Run any challenger alongside the approved version before replacing it. Preserve risk history through every update.

**Time and cost estimates.** Start with one data sample, one CPU run, one GPU batch and a timed labeling session. Estimate full training and storage from those measurements. Budget separately for initial research, recurring feeds, electricity and future retraining. Paper sessions and long-term outcomes take calendar time even if training is fast.
