"""Offline checks that training can't see the future. Run: .venv\\Scripts\\python.exe -m unittest"""
import unittest

import numpy as np
import pandas as pd

import train


def fake_prices(days=200):
    dates = pd.bdate_range("2010-01-01", periods=days).strftime("%Y-%m-%d")
    random, parts = np.random.default_rng(1), []
    for name in [*train.SECTOR, train.BENCHMARK]:
        close = 100 * np.exp(np.cumsum(random.normal(0, 0.01, days)))
        parts.append(pd.DataFrame({"symbol": name, "date": dates, "open": close * 1.001, "close": close,
                                   "adj_close": close, "volume": 1_000_000}))
    return pd.concat(parts, ignore_index=True)


class Checks(unittest.TestCase):
    def test_future_prices_never_change_inputs(self):
        prices = fake_prices()
        cutoff = sorted(prices["date"].unique())[120]
        changed = prices.copy()
        changed.loc[changed["date"] > cutoff, ["open", "close", "adj_close", "volume"]] *= 3
        before, after = (train.build_table(p)[0] for p in (prices, changed))
        before, after = before[before["date"] <= cutoff], after[after["date"] <= cutoff]
        pd.testing.assert_frame_equal(before[train.FEATURES], after[train.FEATURES])
        self.assertFalse(np.allclose(before["target"], after["target"]))

    def test_outcome_is_next_open_to_open_five_sessions_later(self):
        prices = fake_prices()
        days = sorted(prices["date"].unique())
        row = train.build_table(prices)[0].query("symbol == 'IBM' and date == @days[100]").iloc[0]
        opens = prices[prices["symbol"] == "IBM"].set_index("date")["open"]
        self.assertAlmostEqual(row["target"], opens[days[106]] / opens[days[101]] - 1)
        self.assertEqual(row["exit_date"], days[106])

    def test_split_and_dividend_count_once(self):
        prices = fake_prices()
        days = sorted(prices["date"].unique())
        original = train.build_table(prices)[0]
        # A 2% dividend on day 103: raw prices drop 2% from then on, and earlier adjusted closes are 2% lower
        paid = prices.copy()
        later = (paid["symbol"] == "IBM") & (paid["date"] >= days[103])
        paid.loc[later, ["open", "close"]] *= 0.98
        paid.loc[paid["symbol"] == "IBM", "adj_close"] *= 0.98
        pd.testing.assert_series_equal(original["target"], train.build_table(paid)[0]["target"])

    def test_training_stops_before_the_test_period(self):
        table = train.build_table(fake_prices())[0]
        boundary = sorted(table["date"].unique())[60]
        self.assertLess(training := train.training_rows(table, boundary)["exit_date"].max(), boundary)
        self.assertGreater(training, sorted(table["date"].unique())[50])

    def test_account_matches_hand_calculation(self):
        scored = pd.DataFrame({"date": "2015-01-02", "symbol": ["AAPL", "GOOGL", "IBM", "GS", "XLE"],
                               "f": [0.05, 0.04, 0.03, 0.02, 0.001], "target": [0.01, 0.02, 0.03, -0.01, 0.5]})
        # 10% AAPL, 10% GOOGL, 5% IBM (25% sector limit), 10% GS. XLE is skipped: forecast below cost.
        gain = 0.1 * 0.008 + 0.1 * 0.018 + 0.05 * 0.028 + 0.1 * -0.012
        result = train.replay(scored, "f")
        self.assertAlmostEqual(result["profit_high"], 900 * gain)

    def test_rank_quality(self):
        frame = pd.DataFrame({"date": ["a"] * 4 + ["b"] * 4, "f": [1, 2, 3, 4] * 2, "target": [1, 2, 3, 4, 4, 3, 2, 1]})
        self.assertEqual(train.daily_rank_quality(frame, "f").round(9).tolist(), [1, -1])


if __name__ == "__main__":
    unittest.main()
