# Validation before automated trading

[Master plan](../README.md) · [Roadmap](roadmap.md) · [Local training](training.md) · [Research and data](research.md) · **Validation and safety**

**Goal.** After extensive testing and separate authorization, the system can manage long positions automatically without approval for every routine trade. Short sales stay in a separate simulation. This plan does not authorize a live account connection or any real orders.

**What must go right.** Suppose the system sends a $25 purchase and the internet drops before the broker replies. The broker may have filled it. The system must remember the original order, block a second purchase, and establish what happened before it trades again.

## Proposed evidence required before launch

These checks are proposals for review. They cannot guarantee future profits. The decision to enable real orders stays with you.

### 1. Check the historical test

- Rebuild S&P 500 membership by date. Audit original news, publication times, first availability, corrections and corporate actions. Verify that each decision uses only what could have been known and each fill occurs after the decision.
- Run chronological comparisons with a simple price-only strategy, cash and the S&P 500 including dividends. Choose the most profitable eligible long-only version on validation periods. Keep a final period untouched until the model, costs, data sources and rules are fixed.
- Require positive net profit after trading and necessary operating costs and a drawdown below 30% on the final test. Report the result after optional research costs separately. Show uncertainty, concentration in the best few trades, delayed fills, doubled trading costs and performance in falling markets. Investigate any result that relies on one exceptional event or unrealistic pricing.
- Use feeds and account constraints that would be available in practice. Where history lacks reliable timestamps, verify the finding on fresh data. Do not claim historical proof for the missing period.

### 2. Record forecasts as new data arrives

Save each forecast, time, model version, inputs, holdings, proposed action and reason before the future price is known. Record skipped trades as well. Reproduce a decision from its saved record and verify it agrees with the original. Retain only data allowed by each license.

Keep the short simulator isolated. Run the same days with it off and on. Long-only orders and account values must match in both runs.

### 3. Run automatic paper trades

Use a separate Alpaca paper account and a local ledger that enforces the selected starting balance below $1,000. Reject orders that exceed the available cash or position limit. Check eligibility, minimum order sizes and fees before submission.

#### Alpaca paper trading and future live orders

**Check each stock before ordering.** [Alpaca’s fractional trading guide](https://docs.alpaca.markets/us/docs/fractional-trading) lists a $1 minimum on eligible US equities and specifies day orders for fractional quantities. Confirm the stock is tradable and accepts fractional orders. Keep extended hours disabled for the proposed initial test.

**Set a realistic account size.** [Alpaca paper trading](https://docs.alpaca.markets/us/docs/paper-trading) defaults to $100,000 and uses separate credentials from live trading. Create a paper account with the chosen balance when supported. Independently enforce that balance in the local simulation and verify that an oversized order is blocked. Compare the effect of data coverage on prices used to generate signals and simulated fills.

**Keep the main strategy unleveraged.** [Alpaca’s margin policy](https://alpaca.markets/support/determine-margin-account) limits equity below $2,000 to one times buying power and excludes short sales. Keep simulated shorts in the separate local ledger. Enforce the long-only rule even if the account grows or the broker changes its limits.

**Test an overnight gap.** Assume the account holds 0.25 shares and a regular-session sell order is still unfilled at the close. Under [Alpaca’s order rules](https://docs.alpaca.markets/us/docs/orders-at-alpaca), a regular day order expires after the closing auction. Confirm its final status and all partial fills. Carry any unsold shares in the ledger. Recheck the position and fresh prices before considering an exit at the next session. Count the entire overnight price move.

#### Evidence for the paper test

**Proposed review point.** Observe at least 60 trading sessions and 30 completed long-only trades, whichever comes later. Wait for outstanding evaluation labels to mature. Never increase turnover to meet the trade count. These figures set an initial operational review date. Correlated trades and a single market environment can leave the statistical evidence weak.

Compare actual paper fills with expected fills and log every discrepancy. Adjust separately for costs omitted by the simulator. For example, [Alpaca’s paper simulator](https://docs.alpaca.markets/us/docs/paper-trading) omits latency slippage, regulatory fees and dividends. A paper gain that disappears after these adjustments does not qualify.

Require positive adjusted net profit and drawdown below 30%. Show the range of plausible results from resampling consecutive blocks of trading days. Continue paper testing if the evidence for profitability remains inconclusive or an important input changes. Keep model versions separate in the results.

#### Verify hard limits before sending a buy

Use current account equity and count existing positions and pending purchases, including orders submitted from another client. Reserve each order once. [Alpaca’s buying power rules](https://docs.alpaca.markets/us/docs/orders-at-alpaca) already account for open buys, so compare your own remaining cash calculation with Alpaca’s available buying power and take the lower figure. Do not subtract the same order twice.

Test simultaneous buy signals, partial fills, canceled orders and a price jump that pushes a holding over its cap. Reserve capacity before processing the next order. Block additional exposure after a breach, flag it and reconcile holdings before further action. Price movements can change weights after entry. Record the actual exposure even if it exceeds the target.

**Test the limits independently.** With $900 in cash and no open orders, a proposed $150 purchase can use at most $45 in the conservative test, $90 in the balanced test and $135 in the aggressive test. Verify that a tighter sector limit, reserved cash or a drawdown rule can reduce those amounts further. Compare hypothetical trades in separate ledgers. Never submit all three portfolios’ orders to one account.

### 4. Prove recovery from failures

Before considering live use, repeat each failure scenario in a test environment. A passing run produces no duplicate orders, unintended shorts, overspending or unexplained differences between the broker and local positions. Confirm alerts reach the operator.

- **Lost response.** Save a unique identifier before sending each order. If the response is lost, pause new exposure. Check [order status by client ID](https://docs.alpaca.markets/us/reference/getorderbyclientorderid) and reconcile fills. Follow [Alpaca’s timeout instructions](https://docs.alpaca.markets/us/docs/working-with-orders) and contact support for confirmation. Never resend an uncertain order or assume it was canceled.
- **Partial fill or pending cancellation.** Reserve remaining cash or shares until the broker confirms the final state. Process repeated execution messages once. Recompute holdings after fills that arrive during cancellation.
- **Outage or restart.** Stop new entries. Check broker-held orders and positions before resuming. Do not replay yesterday’s instructions. An offline computer cannot manage an open position. Verify available broker-side protections and establish a manual fallback before launch.
- **Missing data or expired credentials.** Block new exposure if required inputs, eligibility or holdings are uncertain. Alert the user. Keep checking existing positions when the broker remains reachable. Test an independent alert if the trading computer stops reporting.
- **Manual pause.** Block new entries, request cancellation of outstanding buy orders and show the current positions. Check the final order status. Keep this operator control separate from the 30% emergency exit.
- **Automatic loss response.** Test each threshold, a gap that crosses several thresholds, an order that fills during cancellation, and a restart while the system is halted. Test both a partial rebound and an account with no remaining positions.

#### Progressive risk reduction in the long-only account

**At 10% below the peak, reduce new position sizes.** The proposed first test uses half size for purchases. Round down to a valid order size and skip amounts below the broker minimum. Review pending purchases against the smaller limit. A change in model confidence cannot override the limit.

**At 20%, stop buying and start shadow trading.** Block new positions and additions in the main account. Request cancellation of pending buys and check the actual fills. Continue monitoring holdings and processing valid exits. Preserve the pause across restarts. The long-only shadow portfolio runs locally and cannot place orders.

**At 30%, attempt to exit and require manual reactivation.** Immediately block new buys, persist the halt and alert the operator. Check Alpaca’s state before sending orders. Account for existing sell orders and any purchases that filled during cancellation. Attempt to sell only the remaining available shares. Reconcile actual fills and alert on any unresolved positions or orders.

**Test the worst case.** If the account falls from $900 to $600 between checks, go straight to the 30% response. Keep full losses in the record. Do not assume a fill at the threshold. If the broker is unreachable or the stock is halted, show outstanding exposure and require confirmation of the final state. [Alpaca’s order lifecycle](https://docs.alpaca.markets/us/docs/orders-at-alpaca) distinguishes pending cancellations and partial fills from completed orders.

**Restart test.** A reboot, a new model or a price recovery must never release the 30% halt. Verify that the operator must explicitly reactivate after reviewing positions, pending orders and the cause. Preserve the original test result. The selected response is for testing and requires separate approval before live use.

#### How to test the shadow recovery rule

**Create two comparable records.** Once pending purchases are resolved, copy the main portfolio’s cash, holdings and outstanding exit instructions into two simulated accounts. One can take new long-only trades at reduced size while the other continues managing existing positions without buying. Keep the separate short-sale simulation out of both.

**Use only new decisions.** Record each signal as it arrives. Both copies use the same approved model, available prices, cost assumptions and exit rules. Attribute any recovery from the original holdings to both. Measure the additional contribution of new trades. Stop evaluation on stale data or uncertain holdings. Do not erase losses by starting the comparison over after a weak week.

**Select the recovery requirements through backtesting.** Test a limited set of waiting periods, completed trade counts and profit requirements. Apply each candidate using only the evidence available at the time. Keep the selected version fixed throughout forward testing. Any later change needs new validation.

**Proposed comparisons.** Pair 5 trading sessions with at least 5 new completed trades, 20 sessions with 10 trades, and 40 sessions with 20 trades. Wait until both conditions hold. Count each complete position once, including partially filled orders. Never generate trades to meet a quota.

For each pair, test two profit requirements. The first requires positive net profit and a better result than remaining paused. The second also requires both criteria to hold after removing the best new trade. Include open losses, fees and estimated exit costs. These six candidates are experiments. Evaluate the first day each rule would have passed, including the losses following a premature restart.

**Test case.** Both copies start at $720 after a $900 peak. If both reach $750 after a rebound in existing holdings, new trades added nothing. If the paused copy ends at $710 and the shadow ends at $715, the shadow still lost money. Neither case qualifies under the proposal.

**Limited restart.** Verify current prices, cash, positions and risk controls before any new purchase. Test a quarter of the normal amount as an initial proposal. Do not replay old shadow trades. Track the original peak. Test a return to the pause if account value falls below the value at restart, requiring new evidence from that point before another attempt. A recovery trade is an exception to the 20% buy pause only.

**Emergency priority.** Any 30% breach in the main portfolio overrides all recovery signals. Preserve the halt, attempt exits and require manual reactivation. Neither the shadow portfolio nor a new model can lift this halt. Never count a shadow profit as money earned.

#### Test the four strategies together

**One portfolio.** Replay simultaneous requests from different timeframes on a single clock. Track the shares attributed to each strategy separately. Reconcile their sum with the broker’s position after every fill, rejection or cancellation. Explicitly record changes in attribution at the same reference price for both strategies so internal transfers cannot create profit.

**Backtest both conflict rules.** At each decision, compare active requests for the same stock that were available together. Combine ordinary buys and sells into one net order in the first test. In the second, skip the buys for that stock and process eligible sales. Never delay an order to see a later forecast. An expired signal, a hold or a simulated short cannot veto a buy.

**Test the boundaries.** Equal and opposite $20 requests produce no external order under the first rule and a $20 sale under the second, assuming sufficient shares. Requests on different stocks should behave identically under both rules if the other limits allow. Reconcile pending orders before acting. Limit a sale to available shares.

**Give safety rules priority.** A required exit or exposure reduction overrides both policies. At a buying pause, block the $30 buy even if it would absorb a $20 sale internally. At shutdown, attempt to exit the entire holding. Verify that neither policy can reopen the position, spend reserved cash or reclassify a losing intraday trade as a longer holding.

**Compare complete accounts.** For each budget method, replay both rules under each of the three risk configurations at $500 and $900. Use identical dated forecasts, calendars, costs and starting positions. Track cash, pending orders, actual simulated fills, peak value, pauses and recovery separately for every run. A difference in holdings today can change tomorrow’s decisions.

**Report the result.** For each pair, report the number of disagreements, dollar difference in profit after costs, turnover, worst drawdown, annual results and how often a blocked buy missed a gain or avoided a loss. Compare against swing alone. Estimate uncertainty by resampling the same blocks of dates together for each pair.

**Choose on earlier dates.** Rank qualifying configurations by net dollars on validation data. If the result depends on one episode or reverses with plausible execution costs, keep both candidates in simulation. Freeze the selection before the last test and collect new evidence if it fails. A winning backtest alone cannot enable trading.

**Intraday failure.** Verify account permissions, available buying power, quote coverage, market hours and how long an exit could take. Skip entries too late to exit as intended. If an exit fails, alert immediately, keep the shares on the ledger, measure overnight risk and block new exposure until the order is reconciled.

**Time to evaluate.** A 60-session review checks operations. Keep collecting evidence until there are multiple completed holding periods across different conditions for each strategy. Measure intraday drawdowns as well as closing values when testing intraday trades. If data cannot show whether a limit was breached, flag the test as incomplete.

### 5. Authorize a limited live launch separately

Verify Alpaca’s residency requirements, automated trading terms, data rights, order capabilities and [fee schedule](https://files.alpaca.markets/disclosures/BrokFeeSched.pdf). [Alpaca’s eligibility criteria](https://alpaca.markets/support/requirements-alpaca-brokerage-account) require more than US residency. Confirm the active account, approved model version, exposure limits, drawdown response and successful Discord and email tests before enabling any live order route.

**Proposed computer roles.** Only the RX 9070 XT desktop holds the live connection after authorization. Keep broker credentials out of training jobs, paper accounts, logs and shared files. Keep approved models on the desktop. No account data, order handling or monitoring depends on the friend’s machine. The laptop and Mac can be offline. News text cannot change account limits or instruct the broker.

**Outage test.** Disconnect all other computers and confirm the primary can operate alone. Next, interrupt the primary during a simulated order. An independent alert should reach the operator, and no other computer may submit a replacement order. Reconcile orders, fills, cash and holdings before resuming. Include a test where the primary loses internet access or power.

Begin within a separately approved small exposure limit. Compare actual fills and costs with paper assumptions. Pause for unexplained discrepancies. Require a further review before increasing exposure or promoting a new model. A return to the previous model must preserve real positions, pending orders and account history.

### Discord alerts with email backup

Use a private Discord channel for notifications and email as the backup. A monitor independent of the trading desktop can [detect missing status updates](https://healthchecks.io/docs/monitoring_cron_jobs/). [Healthchecks.io](https://healthchecks.io/) supports both channels. This is a candidate provider. Use generic check names and empty signals. The service would see timing and network metadata. Keep financial data and broker credentials local.

**Proposed delivery rules.** Send routine notices to Discord and use email if delivery fails. Send critical notices through both channels without waiting for the first to fail. Cover a missed status check, an unresolved order, a 20% pause and a 30% shutdown. Label every message PAPER or LIVE, include the time and action needed, and avoid sensitive account details.

**Proposed acceptance test.** Interrupt Discord delivery and verify email still arrives. Then stop the trading PC’s status signal and verify the external monitor reports the outage while the PC is offline. Test a duplicate alert, a restoration message and the difference between an offline computer and an unconfirmed order. No message or reply can place an order, authorize trading or clear a halt.

## Before any live authorization

**Proposed outage procedure.** If market data or order status becomes unreliable, block new exposure, cancel open buys when reachable and alert through both channels. Keep confirmed protective orders in place. Use the broker directly to check positions if automation is offline. Once access returns, reconcile fills and handle required risk exits before resuming. Never submit a blind replacement order.

**Separate launch decision.** Before any live use, confirm which account and capital may be exposed, who can intervene during an outage and how to handle an unconfirmed exit. Keep live trading disabled until specifically authorized.
