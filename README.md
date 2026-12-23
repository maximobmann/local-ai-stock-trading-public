# Local AI for stock trading

**Master plan** · [Roadmap](docs/roadmap.md) · [Local training](docs/training.md) · [Research and data](docs/research.md) · [Validation and safety](docs/validation.md)

[Completed training results](docs/overnight-results.md) · [Training guide](docs/overnight.md)

This research snapshot includes the training scripts and public SEC filings. Reproducing the full pipeline requires local price archives, preprocessed passages and model dependencies. Private datasets, checkpoints and Git history are excluded. No model has qualified for live trading.

Design a local stock trading system you can train yourself. The primary goal is to maximize total net profit in the long-only account using news, market fear and price trends.

**Start with one question.** Can a model reading company disclosures earn more after costs than the same strategy using prices alone? A useful answer includes deciding that the extra model or feed does not pay for itself.

[Roadmap from your first local training run to paper trading](docs/roadmap.md) gives the recommended order, training settings and checks for each phase. A [first practice training run](docs/first-run.md) is done and did not qualify for trading. A [practice news reader](docs/first-reader.md) is trained too. [Instructions for AI helpers](AGENTS.md) cover the next step. No subscriptions or trades have started.

## In scope

- Validate swing trading first, then develop a full hybrid system. Allocate capital adaptively across swing (1–10 trading days), position (20–60 trading days), long-term (3–12 months) and intraday (15 minutes–6 hours) strategies using their results and current market conditions.
- Backtest both ways to handle conflicting predictions. Compare combining the requests into one trade with blocking new purchases of that stock while allowing sales. Mandatory risk reductions override both.
- Cover only S&P 500 companies in the first version. Use the index membership in effect at each historical decision so later additions and removals cannot bias training or testing.
- Use Alpaca for paper trading and, after validation and separate authorization, live long-only trading as a US resident. Confirm live account eligibility before activation.
- Simulate a starting balance below $1,000. Use the same starting cash for the competing strategies.
- Disqualify a simulated strategy if its portfolio falls 30% or more from its previous peak, even if it later recovers. Measure the long-only and simulated short portfolios separately.
- Size each position using forecasts, recent prediction errors, volatility and exposure to stocks that tend to move together. Enforce hard limits independently of model confidence.
- Backtest the conservative, balanced and aggressive limits separately. Each configuration uses only available cash. Select any live limits separately after validation.
- Test progressive risk reduction. At a 10% portfolio decline, reduce new position sizes. At 20%, suspend purchases and keep managing existing holdings. At 30%, attempt to close all holdings and require manual reactivation.
- After the 20% pause, use a long-only shadow portfolio to test when buying can resume at reduced size. Select the waiting period, completed trade count and profit requirements through historical testing. Shadow gains never increase main account cash, reset its previous high or override the 30% shutdown.
- Keep the main portfolio long-only. A negative forecast can block a purchase or reduce or close shares already held. No sale may open a short position.
- After extensive validation and separate live authorization, automate long-only purchases, position management and exits without individual order approvals. Short selling stays simulated.
- Send alerts to a private Discord channel with email as the backup. Cover trading pauses, unresolved orders, emergency exits and outages.
- Simulate short sales separately using the same forecasts. Keep their orders, balances and results separate from the long-only strategy.
- Plan for a monthly data budget of $100–$250 across both portfolios. Track actual spending separately from the budget.
- Train your own return and risk models from scratch. Fine-tune an existing language model locally to read financial news.
- Make training repeatable by you. Include setup, data rights, labeling, training settings, memory limits, checkpoints, testing, retraining and rollback for each chosen model.
- Explain what each local model learns, how its output informs a decision and how to verify that it helps.
- The RX 9070 XT desktop can run continuously. The RTX 5060 laptop has 8 GB of GPU memory and 16 GB of DDR5 system RAM. The laptop and Mac are available intermittently. A friend’s RTX 2070 SUPER desktop with 32 GB of DDR4 system RAM may be available continuously.
- Review research for each signal, including where it fails and what evidence would justify using it.
- Outline the project from collecting data through testing trading decisions and tracking results.

## Recommended sequence

| Phase | What you do | Evidence to move on |
| --- | --- | --- |
| 1. Verify the data | Trace a filing, price and index membership at a past cutoff | You can reconstruct what the model knew |
| 2. Simulate a trade | Follow a five-session trade and all costs | Cash and positions reconcile by hand |
| 3. Train the baseline | Fit return and downside models on the desktop CPU | Reload a checkpoint and reproduce a forecast |
| 4. Test news and fear | Label events, fine-tune locally and compare four input combinations | You can measure the profit added by each input |
| 5. Validate the portfolio | Compare sizing, risk limits and recovery on earlier dates | The locked strategy passes a separate unseen test |
| 6. Paper trade | Record forecasts first, then test orders and alerts with Alpaca | Results survive realistic fills and failure drills |
| 7. Expand | Test new timeframes, both conflict rules and adaptive budgets | Each addition justifies its cost and risk |

**Model choices.** Start with ridge regression and boosted trees for returns, a tenth-percentile forecast for downside and a word classifier to benchmark the locally fine-tuned DistilBERT reader. Test news and fear separately before combining them. Keep order placement, portfolio limits and the emergency stop in explicit rules.

**First timing assumption.** For the swing pilot, use information available by 8 p.m. Eastern on the preceding trading day. Enter no earlier than the following regular session. Treat daily opening prices as estimates, test delayed fills and save actual receipt times going forward.

## Proposed first test

Compare strategies over the same dates with the same starting cash. Rank those that stay below 30% drawdown by net profit after closing positions and paying trading and operating costs. If none qualifies with positive profit, report that result.

Test five trading days as the primary forecast, with one and ten days as comparisons. Measure whether news and fear add profit over the same trading rules using market data alone. Keep the S&P 500 total return and risk measures as comparisons.

For example, a company may lower its outlook after the close and drop 6% before the next opening. The news reader should identify the cut. The forecast should estimate what happens from the first price you could trade. The 6% move is already over.

**Measure negative forecasts two ways.** In the main portfolio, compare avoided losses against missed rebounds and trading costs. Separately report simulated short returns after borrowing costs and dividends. The main strategy has to succeed on its own.

### Proposed test for a small account

Use $500 and $900 as example balances. Compare fractional shares with whole shares at the same risk limits. Track uninvested cash, minimum order sizes, fees and when proceeds become available.

Try to run the long-only strategy with no recurring data subscription. Use the $100–$250 budget selectively to test historical data, then repeat the test with only the feeds available during normal use. At $900, even $34 per month costs $408 a year, or 45.3% of starting cash.

Report the long-only result in dollars and percent. Show the result after optional research expenses separately. Exclude simulated short profits from both. No subscription has been selected.

**Proposed measurement.** Track the highest portfolio value since the test began, including starting cash, open positions and accrued costs. Use daily closes for the initial daily study and identify its limits. Count any observed breach, including intraday breaches. Check gaps before new trades and require intraday records for intraday validation. A loss can exceed 30% if prices gap or an exit fails.

### Adaptive position sizing

Estimate what a trade could earn after costs. Reduce the proposed size when uncertainty, downside risk or exposure to related stocks is high. Apply the strictest remaining limit for the company, sector, portfolio and cash available. A limit is a ceiling. The model can propose a smaller purchase or hold cash.

**Agreed limits for initial backtests**

| Configuration | Max per company | Max per sector | Max invested | Min cash |
| --- | ---: | ---: | ---: | ---: |
| Conservative | 5% | 20% | 80% | 20% |
| Balanced | 10% | 25% | 90% | 10% |
| Aggressive | 15% | 30% | 95% | 5% |

Replay the same dated forecasts and apply the same execution and cost assumptions to each configuration. Each portfolio has its own cash, peak, risk reductions and shadow recovery. The 30% disqualification applies to all three. Compare net profits, worst declines, time to recover and skipped opportunities.

**Example.** With $900 of equity, one company can account for at most $45, $90 or $135 respectively at order time. In the balanced test, if the portfolio holds $50 in a company and has a $15 buy pending, at most $25 remains before other checks. Combine all share classes of the same company.

### Progressive risk reduction

With a $900 peak, the three thresholds are $810, $720 and $630. Apply the most restrictive rule reached. If the value falls directly to $600, attempt exits and record the full 33.3% decline. A manual restart cannot turn a failed test into a pass.

**Proposed sizing test.** First calculate an adaptive purchase amount that fits the hard limits. At 10% drawdown, test half of that amount. At 20%, pause buying until the shadow recovery rule qualifies. Test restarting at a quarter of the normal eligible amount. Compare smaller and larger reductions on validation periods before locking the rule. The 30% shutdown always wins.

**How to choose a restart rule.** Compare the shadow portfolio with a copy that keeps buying paused. Test several waiting periods and profit requirements using earlier declines. Freeze the selected rule and evaluate it on later, unseen dates and in paper trading. If the evidence is too weak to support a restart, the proposed fallback is to keep buying paused and alert you.

### Proposed computer assignments

Use the RX 9070 XT desktop for daily data, forecasts, market models on the Ryzen CPU and the sole order connection. Fine-tune the news reader in scheduled sessions on the RTX 5060 laptop. Save checkpoints and keep the approved model on the desktop so daily decisions never depend on a training session.

Keep the Mac for optional reviews and checks. With the owner’s permission, the RTX 2070 SUPER could run independent experiments on public filings. Keep private data, subscription feeds, account access and monitoring on systems you control. Verify the main desktop can operate alone.

### Proposed checks before automation

**Alpaca order checks.** Use separate paper and live credentials. Check each stock’s eligibility for fractional orders. A $50 allocation at $200 a share would buy 0.25 shares before costs. Skip the trade if rounding to whole shares would exceed the allocation.

**Proposed overnight test.** Start with regular trading hours. Check each outstanding order at the close and reconcile holdings again before the next session. If an unfilled exit expires, keep the holding in the account and measure any overnight change in price.

Test the chosen strategy on unseen dates, record forecasts as news arrives, then run automatic paper trades. Make the first operational review after at least 60 trading sessions and 30 completed trades. Extend testing if the evidence is inconclusive. Time or trade count alone cannot qualify a model.

Require positive net profit after operating costs, drawdown below 30%, and successful recovery from lost responses, partial fills, restarts and stale data. Only one computer may submit orders. If an order’s status is uncertain, pause new exposure and check the broker’s records before resuming.

Live trading would require a separate decision on the account, capital limit, loss controls and emergency procedures. No live connection or order is authorized by this plan.

### Discord and email alerts

Use Discord first for routine notices. For critical events, the proposal is to notify both channels immediately so an unavailable service cannot delay the warning. An independent monitor can alert you if the main desktop stops checking in. Keep balances, holdings, credentials and detailed trading logs local.

### Four timeframes sharing one account

**Proposed sequence.** Test position trades next because they can reuse daily data. Record long-term predictions early and wait for completed outcomes. Test intraday signals using actual news arrival times, realistic spreads and a watchlist that fits the data budget.

**Proposed allocation test.** Compare swing alone, equal budgets and adaptive budgets on the same dates. Use each strategy’s daily results, risk and overlap to adjust budgets. Keep an unproven strategy in simulation. Require each addition to improve net profit after its extra costs without breaching the account’s risk limits.

**Example of a disagreement.** Suppose the $900 balanced portfolio holds $60 of one stock and has no pending orders. The swing model wants to sell $20 while the position model wants to buy $30. Both approaches below obey the $90 company limit. An emergency exit always takes priority.

| Rule to backtest | Action | Holding afterward |
| --- | --- | ---: |
| Combine ordinary requests | Buy the $10 difference | $70 |
| Block purchases on disagreement | Sell $20 and skip the $30 buy | $40 |

**Compare both rules.** For each risk profile replay the same forecasts and cost assumptions in independent accounts. Choose on earlier validation dates by net dollars among eligible candidates. Lock the winner before the final unseen test. If the advantage is fragile, continue in simulation. Apply limits to the combined account and keep short and shadow balances isolated.

### Supporting notes

[How you would train the models locally](docs/training.md) covers the labels, training settings, hardware, four timeframes and how to test adaptive allocation.

[What the research supports for 1–10 day trades](docs/research.md) covers the evidence, its limits, data options and tests for misleading results.

[Validation before automated trading](docs/validation.md) covers evidence for launch, failure tests and which decisions remain yours.

## Setup checks and decisions reserved for live trading

- Verify data rights, historical news timing and S&P 500 membership coverage before using any paid source. A complete free historical dataset with local training rights remains unverified.
- Check laptop compatibility and free disk space at setup. Keep the Mac and the friend’s RTX 2070 SUPER optional. The desktop must work on its own.
- Keep live access off. Before any live launch, separately authorize the account, capital at risk, selected limits and outage procedure. A successful paper test cannot activate live trading.
