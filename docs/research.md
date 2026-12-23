# What the research supports for 1–10 day trades

[Master plan](../README.md) · [Roadmap](roadmap.md) · [Local training](training.md) · **Research and data** · [Validation and safety](validation.md)

**The key test is what happens after you can trade.** A model can read a headline correctly and still lose money if the price moved before your order. The studies below justify experiments. None estimates the return you should expect from this system.

## What to test

### 1. Look for new information behind a price move

[Boudoukh and colleagues](https://www.nber.org/papers/w18725) found that extreme moves with identifiable news tended to continue while those without news tended to reverse. Their [S&P 500 sample](https://www.nber.org/digest/jun13/which-news-moves-stock-prices) covered 2000–2009. Of more than 1.9 million stories, only about half described events the researchers classified as relevant. Train the reader to recognize whether a story actually concerns the company before scoring its tone. Recheck the result on recent data.

Compare stocks with similar price moves, volume, sector and recent risk. Separate first reports, repeated coverage and days without news. Treat a missing feed as an unknown, so an outage cannot masquerade as a quiet day.

### 2. Separate a correct reading from a profitable forecast

[Lopez-Lira and Tang](https://arxiv.org/abs/2304.07619) report roughly 90% accuracy on the direction of the initial reaction at the portfolio-day level. They explicitly describe that reaction as untradable. They also find later drift, especially after negative news and for smaller companies, and report declining strategy returns over time.

Measure the move before entry separately from returns after entry. Compare news direction, sector, liquidity and calendar periods within the S&P 500. Smaller firms contributed strongly to the published findings, so the effect could be weaker in this large-company sample. The paper tested GPT models. It does not establish the accuracy of the local news reader.

#### Does waiting longer help?

[DellaVigna and Pollet](https://www.nber.org/papers/w11683) found a stronger delayed reaction to Friday earnings announcements in earlier data. [Martineau’s 2022 study](https://ideas.repec.org/a/now/jnlcfr/104.00000122.html) found no persistent post-earnings drift for large stocks in his sample from 2006 onward. For this S&P 500 project, separate earnings surprises from changes in guidance and other events. A longer holding period must earn its place on recent data.

For an intraday comparison, measure the time from receiving a headline to a feasible fill. [Chordia and colleagues](https://academic.oup.com/rfs/article-abstract/31/12/4650/4956248) observed reactions within milliseconds in highly liquid index products around macroeconomic announcements. That finding concerns those markets and announcements. It illustrates why a local study should exclude any earlier price movement from its simulated profit.

### 3. Measure the price of trading

In the [published study by Chordia and colleagues](https://rpc.cfainstitute.org/research/financial-analysts-journal/2009/liquidity-and-the-post-earnings-announcement-drift), the authors estimate that trading costs consumed 70% to 100% of the paper profits of their long-short earnings strategy. These figures apply to their strategy and sample. The biggest price moves can appear in stocks where trading is expensive.

[Novy-Marx and Velikov](https://doi.org/10.1093/rfs/hhv063) found that requiring a stronger signal to buy than to keep holding helped control costs. Compare this rule to rebalancing every day. Include both sides of the trade, spreads, slippage, fees, market impact and borrowing costs where relevant. Repeat with delayed entries and double the estimated costs.

#### How negative news could affect a trade

**Avoid or exit.** Keep a record of the purchase that the original strategy would have made, or the shares it would have kept. Compare those outcomes with what the revised strategy did instead, including cash returns, missed rebounds and any costs of selling and buying again. Count the difference in portfolio results. Skipping a loss produces no trading profit on its own.

**Simulate short sales separately.** Apply the same decision times and comparable risk limits. Keep a separate record of short positions and returns. The [SEC guide to short sales](https://www.investor.gov/introduction-investing/general-resources/news-alerts/alerts-bulletins/investor-bulletins-51) explains margin, dividends owed and potentially unlimited losses when the stock rises.

[Borrowing costs and availability](https://www.interactivebrokers.com/support/faq/content/determine-whether-there-cost-borrow-104941049) vary by stock and time. Check availability before entry, charge borrowing fees over the full holding period and account for forced exits. If historical records are missing, report a hypothetical comparison separately and collect current quotes prospectively. Do not assume every historical short could have been filled for free.

### 4. Test fear as a risk signal

[Cboe explains](https://www.cboe.com/insights/posts/what-the-vix-and-vix-1-d-indices-attempt-to-measure-and-how-they-differ) that VIX measures expected S&P 500 volatility over 30 days. It does not give a direction for tomorrow. A high level can occur during a rebound as well as a selloff.

For a US study, compare three versions of the same strategy. First omit fear. Then let recent VIX changes, market declines, the share of falling stocks and broad news pessimism affect only position size. Finally allow them to affect return forecasts. Compare losses, returns and time invested at similar risk. A single VIX reading shared across 500 stocks still represents one market day.

### 5. Give simpler models a fair chance

[Gu, Kelly and Xiu](https://www.nber.org/papers/w25398) highlight momentum, liquidity and volatility in their work on stock returns. Their longer-horizon results suggest useful inputs. They do not prove those inputs work over five days. [Araci’s FinBERT study](https://arxiv.org/abs/1908.10063) shows that fine-tuning can improve financial sentiment classification with limited examples. Its test measured language accuracy.

Compare the same stocks and dates with market data alone, market data plus news, market data plus fear, then all three. Apply the same starting cash, trading rules and loss limits. Show an equal-weight portfolio and the [S&P 500 total return index](https://www.spglobal.com/spdji/en/documents/methodologies/methodology-index-math.pdf), which includes reinvested dividends. Use these to judge the alternatives. Rank the eligible long-only strategies by net dollars earned.

### 6. Check whether adaptive sizing improves profit

[Moreira and Muir](https://www.nber.org/papers/w22208) found benefits to reducing exposure when volatility was high in several factor portfolios. That makes volatility worth testing. Their results do not establish that it increases total dollar profit for a small account trading individual stocks over one to ten days.

[DeMiguel, Garlappi and Uppal](https://academic.oup.com/book/16560/chapter-abstract/173272857) found that optimized portfolios often struggled to beat equal weights on unseen data because estimates were noisy. Compare sizing methods using the same trade signals and cost assumptions. Report the cost of extra turnover and whether apparent gains depend on a handful of trades.

[FINRA explains](https://www.finra.org/investors/insights/concentration-risk) how related holdings can move together. Test a sector-wide price decline, several share classes of one issuer and orders still pending when a second signal arrives. Compare hard limits at the time of each order with actual exposures after fills and price changes.

**Keep the comparison fair.** Test the three chosen risk configurations against the same sequence of forecasts and market prices. Allow holdings and balances to differ after the first trade. Use the same cost model, with actual costs driven by each portfolio’s orders. Report the effect of changing the limits as a group. The comparison cannot tell which single limit caused a difference.

**Protect the final test.** Select a candidate using earlier periods only. Count every combination of limits and recovery rules tried. [Bailey and colleagues](https://scholarworks.wmich.edu/math_pubs/40/) explain how repeatedly searching for the best historical result can reward chance. Freeze the candidate before the final evaluation. If it fails, keep the failed result and collect new evidence. Do not promote a runner-up using that same final period.

## How to avoid a misleading result

- **Reconstruct the S&P 500 on each date.** Track announcement times separately from effective dates, as in this [S&P index notice](https://press.spglobal.com/2026-12-01-Rocket-Companies-Set-to-Join-S-P-500). Verify additions and removals before and after the change. Keep earlier observations for former members. Link ticker changes and share classes to the correct company to avoid double counting news or exposure.
- **Handle removals during a trade.** Stop new entries once membership ends. The proposed simulation exits at the first feasible price after removal or uses the actual proceeds of a merger or delisting. Preserve losses and delays if trading is halted. Never drop an open position from the record because its ticker disappeared.
- **Check what the language model could know.** [Glasserman and Lin](https://arxiv.org/abs/2309.17322) examine bias when historical stories overlap with language model training. Use a fixed model version that predates the final test. Try hiding names and tickers as a check. Flag uncertain training dates and validate on new observations.
- **Keep time in order.** Train on earlier dates, tune on later dates, then move forward and repeat. Remove training examples whose outcomes extend into the next period. Reserve a final untouched period before comparing models. A decision changed after seeing it needs fresh data.
- **Count independent evidence.** Record every variant tried. Estimate uncertainty by resampling whole blocks of consecutive portfolio days, keeping stocks together. Overlapping ten-day trades share price moves. Report uncertainty, worst losses from a previous peak, turnover, exposure and performance by year as well as average return.
- **Define failure in advance.** A strategy with zero or negative net profit fails the profit test. Reaching a 30% decline from a prior portfolio peak disqualifies the strategy, regardless of recovery. Report whether the model improved on simpler alternatives and whether any advantage survives higher costs.

### Choosing the most profitable strategy

**Use the same money and dates.** For each starting balance, carry cash and positions forward through consecutive evaluation periods. Include dividends, fees, spreads and the cost of closing the remaining holdings. Subtract required operating expenses once, including those paid outside the account. Compare net final wealth less starting capital before personal taxes. Show the effect of optional research expenses separately.

**Separate selection from verification.** Choose among a limited set of strategies using earlier validation periods. Record every attempt. Lock the rules and test the selected version once on untouched later dates. [Bailey and colleagues](https://scholarworks.wmich.edu/math_pubs/42/) explain why trying many strategies can produce a misleading winner. If the final result disappoints, report it and require fresh evidence before trying again.

**Measure the worst decline.** At each close, divide the drop from the highest account value so far by that high. Include open positions and accrued costs. Track the largest decline and how many sessions it takes to recover. [CFA Institute](https://rpc.cfainstitute.org/blogs/enterprising-investor/2013/sculpting-investment-portfolios-maximum-drawdown-and-optimal-portfolio-strategy) explains how the measurement interval affects reported losses. Daily closes can miss larger intraday declines.

**Apply the 30% cutoff.** Keep the peak across retraining dates and changes of calendar year. Use full precision when checking the limit. A rise from $500 to $600 moves the threshold from $350 to $420. A close at $420 fails the test even if the balance later exceeds $600. A 30% loss takes a 42.9% gain to recover.

**Keep the actual loss visible.** Record the first breach, deepest decline and any recovery in the full simulation. A portfolio threshold cannot guarantee an execution price. [FINRA explains why](https://www.finra.org/sites/default/files/notice_other_file_ref/Regulatory-Notice-16-19.pdf) orders can execute at a worse price after a stop is triggered.

**Check whether resuming purchases helps.** [Kaminski and Lo](https://www.sciencedirect.com/science/article/abs/pii/S138641811300030X) show that the value of stop-loss rules can depend on whether returns persist. Their study uses index futures and does not validate this particular stock strategy. Compare the shadow recovery rule against continuing the pause on the same dates. Report net dollars added, missed rebounds, repeated pauses, time to recovery and subsequent 30% breaches.

**Count distinct declines.** Treat re-entry attempts from one selloff as related. A high count of simultaneous stock trades cannot establish performance across different market conditions. Report separate declines, failed restarts, unresolved pauses, trading costs and losses from premature re-entry. Keep periods where no restart occurs in the results.

**Select on earlier periods only.** Use [chronological validation](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.TimeSeriesSplit.html) by trading date. Keep all stocks for a date together, exclude unfinished outcomes and avoid splitting the same recovery episode between selection and verification. Test the selected rule on the next unseen period. Repeat forward in time. Keep the final period untouched until a single rule is chosen.

**Proposed acceptance test.** Compare total net dollars with the same strategy that stays paused after a breach, including the rest of the trading path after every restart. Reject a strategy that reaches the 30% shutdown. Report whether removing any one major decline reverses the result. If the conclusion relies on a single event or no relevant declines occur, collect more paper evidence. Synthetic gaps can test the controls but cannot establish profitability.

**Alpaca paper test.** Save each forecast before the next price is known. Compare intended orders with fills, reconcile holdings and keep an independent record of costs. [Alpaca documents](https://docs.alpaca.markets/us/docs/paper-trading) that its simulation omits market impact, slippage from latency, regulatory fees and dividends. Include these in the adjusted results.

## Data options for the S&P 500

**Company news.** [SEC EDGAR](https://www.sec.gov/search-filings/edgar-application-programming-interfaces) offers filing histories and [permits free reuse of public filing content](https://www.sec.gov/about/webmaster-frequently-asked-questions). Use [Form 8-K, Item 2.02](https://www.sec.gov/files/form8-k.pdf) and attached earnings releases for local training. A company may have released the news earlier. The SEC gives no timestamp for first availability on its site. Record actual receipt going forward and test conservative delays on historical filings.

**Prices and historical membership.** [Sharadar Prices](https://sharadar.com/prices) lists daily prices for active and delisted stocks, corporate actions, index changes and quarterly membership snapshots. [Monthly prices](https://sharadar.com/subscribe) are $9 for five years, $19 for ten years and $39 for full history. Ten years gives more room for separate training and evaluation periods than five. Longer price history only helps the combined test where news records also exist.

**Local training and retention.** [Sharadar’s personal terms, sections 4 and 10](https://sharadar.com/terms) allow qualifying models on machines you control and prohibit giving others access to the service or data. Keep the feed, backups, access keys and private training data off the friend’s computer. Track all permitted copies. After cancellation, deletion generally applies within 30 days unless the annual or twelve-month retention exception applies.

**Broad news and fear.** The [GDELT Project](https://www.gdeltproject.org/) makes [its datasets available without a fee and requires attribution and a link](https://gdeltproject.org/about.html). Test daily counts of news, themes and tone from its [Global Knowledge Graph](https://blog.gdeltproject.org/announcing-our-first-api-gkg-geojson/). Compare changes against a trailing baseline to account for shifts in coverage. Check repeated stories and ambiguous company names. This uses published metadata. The linked publishers’ article texts require their own permissions.

**Headlines and snippets.** [MarketNewsAPI Pro](https://marketnewsapi.com/pricing) lists $15 per month. Its [personal and internal use terms](https://marketnewsapi.com/legal/terms) permit internal training and backtests with reasonable caching. Regular Pro excludes commercial use. Verify long-term storage rights and intended live use before relying on either. Test coverage for each year and on stocks that later left the index.

**Timestamp check.** The [article documentation](https://marketnewsapi.com/docs/article-object) warns that older records can lack a first receipt time or use the publication time instead. Later content may appear under the same identifier. Test archived headlines with delayed entry assumptions and exclude unverified revisions. Record local receipt times in UTC and permitted version information going forward. Check predictions recorded before the next price move.

**Independent news articles.** [Benzinga](https://www.benzinga.com/apis/datasets-for-training-llms-and-ai-applications) offers full-text archives for AI training. No public price was verified. Check original versions, publication and update times, coverage, rights to store local copies and permitted use of trained weights. Test the news reader on actual newswire stories before relying on it outside corporate disclosures.

**Simulated borrowing.** [ChartExchange Tier 1](https://chartexchange.com/products/api/) lists $30 per month for internal research, including Interactive Brokers borrowing fees and available shares with history beginning in 2016. Use these observations for simulation costs and availability checks only. Check date coverage, ticker changes, data retention terms and the time of each observation before committing. A single broker’s inventory cannot prove a fill at another broker.

## Data costs with less than $1,000 in simulated cash

**Keep the $100–$250 monthly allowance available for research.** Start with the lowest recurring cost. Do not assume the account can support the entire research budget. The proposed test balances of $500 and $900 illustrate the effect of fixed costs. They are not deposit targets.

**First test a low-cost daily workflow.** Combine SEC disclosures and GDELT with data that can be collected reliably after the close. The [free headline tier](https://marketnewsapi.com/legal/terms) offers one year of history, 50 requests per day and a 15-minute delay. Check how many stories are missed at peak times. Model the delay when setting the next available entry.

[Alpaca Basic](https://docs.alpaca.markets/us/docs/about-market-data-api) is a candidate for forward price checks. Its real-time stock data covers IEX. Its [FAQ](https://docs.alpaca.markets/us/docs/market-data-faq) describes access to delayed consolidated prices. Confirm the [applicable terms](https://files.alpaca.markets/disclosures/alpaca_terms_and_conditions.pdf) for automated processing, storage and training. A complete no-fee solution for all historical prices, index changes and training rights remains unverified.

**Use paid data selectively.** The ten-year price history and headline plan together cost $34 per month. Adding the short simulation feed brings that to $64. Replacing the $19 price plan with the [$49 historical financial bundle](https://sharadar.com/subscribe) raises it to $94. Test one change at a time. Verify storage and cancellation terms before using a limited subscription. Account for the cost of future retraining.

**Check whether research results transfer.** Train and test a version with only the inputs you can obtain during normal use. For instance, a model that needs paid full news coverage every morning cannot be declared free to run. Compare data delays, missed stories, eligible stocks, forecasts and after-cost returns on the same dates.

### Measure whether a subscription pays for itself

At $900, $34 per month costs $408 per year, or 45.3% of the starting balance. The $94 version costs $1,128 per year, or 125.3%. At $500 the same expenses equal 81.6% and 225.6%. These ratios compare annual bills with starting cash. They are not compounded returns or profit estimates.

Report returns in dollars and percentages. Show the long-only result after trading costs, then subtract operating costs including required data, retraining and added electricity use. Also show the total after optional research spending. Charge each bill once, including fees paid from outside the account. Exclude simulated short profits. If bills come out of simulated cash, model the actual deductions and stop if funds run out.

**Illustration.** At $900 an 8% gain after trading costs is $72. Paying $34 for one month of research leaves $38 before other costs. Keeping the subscription for a year leaves a $336 loss. The 8% is hypothetical. Compare with a passive investment over the same dates, including reinvested dividends, and show the largest peak-to-trough decline for both.
