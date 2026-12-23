"""First training run from docs/roadmap.md, phase 3: five-session return and downside forecasts.

    train.py               train, score 2015-2024 year by year, save a checkpoint in runs/
    train.py --check RUN   reload a saved run and confirm it gives the same forecasts

Everything runs on the CPU. Prices from HOLDOUT onward are never read, so they stay unseen for the
single final test.
"""
import argparse
import hashlib
import json
import platform
import sqlite3
import sys
import time
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent
DATABASE = Path.home() / "Options-Bot" / "data" / "market.db"
START, HOLDOUT = "2006-06-01", "2025-01-01"
VALIDATION_YEARS = range(2015, 2025)
HORIZON = 5
ROUND_TRIP_COST = 0.002
SEED = 7

# Each name's sector, and what its return is compared with. Funds stand in for their whole sector.
SECTOR = {"AAPL": "XLK", "GOOGL": "XLK", "IBM": "XLK", "AMZN": "XLY", "GS": "XLF",
          **{fund: fund for fund in ("XLB", "XLE", "XLF", "XLI", "XLK", "XLP", "XLU", "XLV", "XLY")}}
BENCHMARK = "SPY"
FEATURES = ["ret1", "ret5", "ret20", "ret60", "rel1", "rel5", "rel20", "rel60",
            "vol20", "vol60", "log_dollar_volume", "gap"]

# "Balanced" limits from README.md
MAX_COMPANY, MAX_SECTOR, MAX_INVESTED = 0.10, 0.25, 0.90


def load_prices(path=DATABASE):
    db = sqlite3.connect(f"file:{path.as_posix()}?mode=ro", uri=True)
    names = [*SECTOR, BENCHMARK]
    rows = pd.read_sql_query(
        f"SELECT symbol, date, open, close, adj_close, volume FROM prices WHERE date >= ? AND date < ? "
        f"AND symbol IN ({','.join('?' * len(names))}) ORDER BY symbol, date",
        db, params=[START, HOLDOUT, *names])
    db.close()
    return rows


def build_table(prices):
    """One row per name and decision date: inputs known after that day's close, and the later outcome."""
    wide = {c: prices.pivot(index="date", columns="symbol", values=c) for c in ("open", "close", "adj_close", "volume")}
    close = wide["adj_close"]
    if close.isna().any().any():
        raise ValueError("Missing prices: every name must have every trading day")
    open_ = wide["open"] * close / wide["close"]  # splits and dividends applied once, to both prices
    daily = close.pct_change()
    names = list(SECTOR)
    reference = [SECTOR[n] if SECTOR[n] != n else BENCHMARK for n in names]

    parts = {}
    for days in (1, 5, 20, 60):
        change = close.pct_change(days)
        parts[f"ret{days}"] = change[names]
        parts[f"rel{days}"] = change[names] - change[reference].to_numpy()
    parts["vol20"] = daily.rolling(20).std()[names]
    parts["vol60"] = daily.rolling(60).std()[names]
    parts["log_dollar_volume"] = np.log((wide["close"] * wide["volume"]).rolling(20).mean())[names]
    parts["gap"] = (open_ / close.shift(1) - 1)[names]
    # Buy at the next open, sell at the open five sessions after that
    parts["target"] = (open_.shift(-1 - HORIZON) / open_.shift(-1) - 1)[names]

    table = pd.concat({k: v.stack(future_stack=True) for k, v in parts.items()}, axis=1).reset_index()
    dates = pd.Series(close.index, index=close.index)
    table["exit_date"] = table["date"].map(dates.shift(-1 - HORIZON))
    return table.dropna().sort_values(["date", "symbol"]).reset_index(drop=True), open_


def trees(iterations, **extra):
    return HistGradientBoostingRegressor(max_iter=iterations, max_leaf_nodes=15, learning_rate=0.05,
                                         early_stopping=False, random_state=SEED, **extra)


RETURN_MODELS = {
    "ridge": lambda: make_pipeline(StandardScaler(), Ridge(alpha=100.0)),
    "trees_50": lambda: trees(50),
    "trees_100": lambda: trees(100),
}


def downside_model():
    return trees(100, loss="quantile", quantile=0.1)


def training_rows(table, before):
    """Only rows whose sale had already happened before the first decision being tested."""
    return table[table["exit_date"] < before]


def walk_forward(table):
    folds = []
    for year in VALIDATION_YEARS:
        test = table[table["date"].str[:4] == str(year)].copy()
        train = training_rows(table, test["date"].min())
        test["average"] = train["target"].mean()
        for name, make in RETURN_MODELS.items():
            test[name] = make().fit(train[FEATURES], train["target"]).predict(test[FEATURES])
        test["downside"] = downside_model().fit(train[FEATURES], train["target"]).predict(test[FEATURES])
        test["downside_rule"] = test["average"] - 1.2816 * test["vol20"] * HORIZON ** 0.5
        folds.append(test)
        print(f"  {year}: trained on {len(train):,} rows up to {train['exit_date'].max()}, scored {len(test):,}")
    return pd.concat(folds, ignore_index=True)


def daily_rank_quality(scored, column):
    """Each day's rank correlation between forecast and outcome. 0 is guessing, 1 is perfect."""
    ranks = scored.groupby("date")[[column, "target"]].rank()
    ranks["date"] = scored["date"]
    centred = ranks[[column, "target"]] - ranks.groupby("date")[[column, "target"]].transform("mean")
    by_day = lambda x: x.groupby(ranks["date"]).sum()
    return by_day(centred[column] * centred["target"]) / np.sqrt(
        by_day(centred[column] ** 2) * by_day(centred["target"] ** 2))


def block_range(daily, block=20, draws=2000):
    """95% range from resampling whole 20-session blocks, because neighbouring days share price moves."""
    values = daily.to_numpy()
    starts = np.random.default_rng(SEED).integers(0, len(values) - block + 1, (draws, len(values) // block))
    means = values[starts[..., None] + np.arange(block)].mean(axis=(1, 2))
    return [float(x) for x in np.percentile(means, [2.5, 97.5])]


def replay(scored, column, cash=900.0):
    """Rough account replay: re-buy every five sessions under the balanced limits, paying costs each time.

    Uses fractional shares and opening prices. It leaves out the plan's drawdown rules and order handling.
    Five start days are run because the answer shifts with which weekday you begin on.
    """
    by_date = {d: g.sort_values(column, ascending=False) for d, g in scored.groupby("date")}
    dates, ends, falls = sorted(by_date), [], []
    for offset in range(HORIZON):
        equity = peak = cash
        worst = 0.0
        for day in dates[offset::HORIZON]:
            sectors, invested, gain = {}, 0.0, 0.0
            for name, forecast, actual in by_date[day][["symbol", column, "target"]].itertuples(index=False):
                if forecast <= ROUND_TRIP_COST:
                    break
                sector = SECTOR[name]
                size = min(MAX_COMPANY, MAX_SECTOR - sectors.get(sector, 0.0), MAX_INVESTED - invested)
                if size <= 1e-9:
                    continue
                sectors[sector] = sectors.get(sector, 0.0) + size
                invested += size
                gain += size * (actual - ROUND_TRIP_COST)
            equity *= 1 + gain
            peak = max(peak, equity)
            worst = max(worst, 1 - equity / peak)
        ends.append(equity)
        falls.append(worst)
    return {"profit_median": float(np.median(ends) - cash), "profit_low": min(ends) - cash,
            "profit_high": max(ends) - cash, "worst_fall": max(falls)}


def hold_benchmark(open_, scored, cash=900.0):
    path = open_[BENCHMARK]
    first = path.index[path.index.get_loc(scored["date"].min()) + 1]
    path = path[first:scored["exit_date"].max()]
    value = cash * path / path.iloc[0] * (1 - ROUND_TRIP_COST)
    return {"profit_median": float(value.iloc[-1] - cash), "worst_fall": float((1 - value / value.cummax()).max())}


def score(scored, open_):
    error = lambda c: float(((scored["target"] - scored[c]) ** 2).mean())
    base, returns = error("average"), {}
    for name in RETURN_MODELS:
        daily = daily_rank_quality(scored, name)
        returns[name] = {"error_cut_vs_average": 1 - error(name) / base, "rank_quality": float(daily.mean()),
                         "rank_quality_range": block_range(daily),
                         "rank_quality_by_year": daily.groupby(daily.index.str[:4]).mean().to_dict(),
                         "account": replay(scored, name)}
    downside = {}
    for name in ("downside", "downside_rule"):
        miss = scored["target"] - scored[name]
        below = miss < 0
        downside[name] = {"share_below": float(below.mean()),
                          "share_below_by_year": below.groupby(scored["date"].str[:4]).mean().to_dict(),
                          "pinball_loss": float(np.maximum(0.1 * miss, -0.9 * miss).mean())}
    simple = {"buy_everything": replay(scored.assign(all=1.0), "all"),
              "own_60_day_winners": replay(scored, "ret60"), "hold_SPY": hold_benchmark(open_, scored)}
    return {"returns": returns, "downside": downside, "simple_rules": simple}


def choose(returns):
    """Rule fixed before the run: trees must rank better overall and in at least 7 of 10 years."""
    best = max(("trees_50", "trees_100"), key=lambda n: returns[n]["rank_quality"])
    ridge, tree = returns["ridge"]["rank_quality_by_year"], returns[best]["rank_quality_by_year"]
    wins = sum(tree[y] > ridge[y] for y in ridge)
    better = returns[best]["rank_quality"] > returns["ridge"]["rank_quality"] and wins >= 7
    return best if better else "ridge"


def show(report):
    print("\nReturn models, 2015-2024   rank quality (95% range)      error vs average   $900 account   worst fall")
    for name, r in report["returns"].items():
        low, high = r["rank_quality_range"]
        a = r["account"]
        print(f"  {name:<22} {r['rank_quality']:+.4f} ({low:+.4f} to {high:+.4f})   {r['error_cut_vs_average']:+.3%}"
              f"          ${a['profit_median']:+8,.0f}     {a['worst_fall']:.0%}")
    for name, a in report["simple_rules"].items():
        print(f"  {name:<67} ${a['profit_median']:+8,.0f}     {a['worst_fall']:.0%}")
    print("\nDownside, target 10% of outcomes below the line")
    for name, r in report["downside"].items():
        print(f"  {name:<22} {r['share_below']:.1%} below   pinball loss {r['pinball_loss']:.6f}")


def train():
    began = time.time()
    print("Loading prices (nothing from 2025 onward)...")
    prices = load_prices()
    table, open_ = build_table(prices)
    print(f"  {len(table):,} rows, {table['symbol'].nunique()} names, {table['date'].min()} to {table['date'].max()}")
    print("Training year by year...")
    scored = walk_forward(table)
    report = score(scored, open_)
    show(report)
    chosen = choose(report["returns"])

    print(f"\nKeeping: {chosen}. Training the saved version on every row before {HOLDOUT}...")
    rows = training_rows(table, HOLDOUT)
    models = {"return": RETURN_MODELS[chosen]().fit(rows[FEATURES], rows["target"]),
              "downside": downside_model().fit(rows[FEATURES], rows["target"])}
    run = ROOT / "runs" / datetime.now().strftime("%Y%m%d-%H%M%S")
    run.mkdir(parents=True)
    joblib.dump(models, run / "models.joblib")
    prices.to_parquet(run / "prices.parquet")
    scored.to_parquet(run / "forecasts.parquet")
    sample = rows.groupby("symbol").tail(3)
    sample.assign(**{k: m.predict(sample[FEATURES]) for k, m in models.items()}).to_parquet(run / "sample.parquet")
    details = {
        "run": run.name, "chosen": chosen, "seed": SEED, "features": FEATURES, "horizon_sessions": HORIZON,
        "round_trip_cost": ROUND_TRIP_COST, "names": list(SECTOR), "holdout_starts": HOLDOUT,
        "trained_rows": len(rows), "last_exit_seen": rows["exit_date"].max(),
        "prices_sha256": hashlib.sha256((run / "prices.parquet").read_bytes()).hexdigest(),
        "code_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "python": platform.python_version(), "sklearn": sklearn.__version__,
        "seconds": round(time.time() - began, 1), "results": report}
    (run / "run.json").write_text(json.dumps(details, indent=2), encoding="utf-8")
    with open(ROOT / "runs" / "register.jsonl", "a", encoding="utf-8") as log:  # every trial, good or bad
        log.write(json.dumps(details) + "\n")
    print(f"Saved runs/{run.name} in {details['seconds']} seconds")


def check(name):
    run = ROOT / "runs" / name
    models, sample = joblib.load(run / "models.joblib"), pd.read_parquet(run / "sample.parquet")
    table, _ = build_table(pd.read_parquet(run / "prices.parquet"))
    rebuilt = sample[["date", "symbol"]].merge(table, on=["date", "symbol"])
    gap = max(float(np.abs(m.predict(rebuilt[FEATURES]) - sample[k]).max()) for k, m in models.items())
    print(f"{len(sample)} saved forecasts, largest difference {gap:.2e}")
    if gap > 1e-9:
        sys.exit("The reloaded model does NOT match")
    print("The reloaded model matches")


if __name__ == "__main__":
    options = argparse.ArgumentParser()
    options.add_argument("--check", metavar="RUN")
    chosen_run = options.parse_args().check
    check(chosen_run) if chosen_run else train()
